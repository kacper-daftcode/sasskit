"""RD11 BB-B300-3/9 (S103-018): B300 ``BRA`` Stall ``>= S04`` Enforcement Pass (``b300-bra-s04``).

On NVIDIA Blackwell B300 (``sm_103a``), any taken-capable ``BRA`` / ``@P BRA`` / ``BRA.U``
instruction carrying ``stall < 4`` (``S01..S03``) triggers 4-cycle wrong-path speculative
fetch into the fallthrough line, causing:
- diagonal ``+3.00c`` cliff across ``PC % 128 == 0x40 (S01) / 0x50 (S02) / 0x60 (S03)``,
- ``-16 B`` premature L0 I$ spill,
- ``-14.3%`` branch issue throughput (Gwop/s), and
- ``+141.3%`` branch dynamic energy (``24.0 -> 57.9 pJ_dyn``).

This pass enforces ``stall >= 4`` (configurable ``target_stall`` in ``4..15``, default ``4``)
in-place on ``BRA`` control words with **zero offset shift** (no instruction insertions or
deletions), while failing closed on frozen/pinned or barrier-constrained edges:
- Skips unfrozen ``BRA`` instructions (``ins.ctrl is None`` — never synthesizes unknown
  scoreboard masks).
- Skips explicitly pinned/frozen instruction indices (``pinned_indices``).
- Skips dead ``@!PT BRA`` instructions.
- Skips barrier-arming ``BRA`` instructions carrying ``read_bar`` or ``write_bar``.
- Skips ``BRA`` instructions inside a 16-instruction same-block window preceding an opaque
  ``__raw__`` instruction or targeting an opaque ``__raw__`` instruction.
- Skips ``BRA`` edges immediately preceded in the same basic block by an under-stalled
  ``BAR.SYNC.DEFER_BLOCKING`` (``stall < 8``) or under-stalled ``DEPBAR`` (``stall < 4``).
- Preserves ``wait_mask``, predicates, labels, and ``Y=0`` OPEX discipline (``S >= 12``).
"""

from __future__ import annotations

from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import KernelIR, SassInsn
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    locate_insn_lines,
    replace_insn_ctrl,
    rewrite_insn_lines,
)

_MIN_B300_BRA_STALL = 4


def _pre_raw_and_raw_indices(kernel: KernelIR) -> tuple[set[int], set[int]]:
    """Return ``(pre_raw_guarded_indices, raw_insn_indices)``."""
    raw_idxs: set[int] = set()
    guarded: set[int] = set()
    for ins in kernel.insns:
        if ins.base_op.lower().startswith("__raw__") or "__raw__0x" in ins.raw_line.lower():
            raw_idxs.add(ins.idx)
            r_blk = kernel.block_of(ins.idx)
            lo = max(0, ins.idx - 16)
            if r_blk is not None:
                lo = max(lo, r_blk.start)
            guarded.update(range(lo, ins.idx))
    return guarded, raw_idxs


def _resolve_bra_target_idx(kernel: KernelIR, ins: SassInsn) -> int | None:
    """Resolve symbolic label target of ``BRA`` to instruction index, or ``None``."""
    if not ins.operands:
        return None
    tgt = ins.operands[-1].strip()
    return kernel.labels.get(tgt)


def _has_barrier_constrained_pred(kernel: KernelIR, idx: int) -> bool:
    """True if ``idx`` is immediately preceded in its basic block by a fragile barrier edge."""
    blk = kernel.block_of(idx)
    if blk is None or idx <= blk.start:
        return False
    prev = kernel.insns[idx - 1]
    if prev.ctrl is None:
        return False
    p_op = prev.base_op.upper()
    if p_op == "BAR" and prev.has_modifier("DEFER_BLOCKING") and prev.ctrl.stall < 8:
        return True
    if p_op == "DEPBAR" and prev.ctrl.stall < 4:
        return True
    return False


class B300BraS04Pass:
    """Enforce B300 ``BRA`` ``stall >= 4`` in-place (zero offset shift, fail-closed on constrained edges)."""

    name: str = "b300-bra-s04"
    supported_archs: frozenset[str] = frozenset({"sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        min_stall: int = _MIN_B300_BRA_STALL,
        target_stall: int | None = None,
        pinned_indices: set[int] | None = None,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.min_stall = max(_MIN_B300_BRA_STALL, min(15, int(min_stall)))
        eff_target = self.min_stall if target_stall is None else int(target_stall)
        self.target_stall = max(self.min_stall, min(15, eff_target))
        self.pinned_indices: frozenset[int] = frozenset(pinned_indices or ())
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []

        canon = canonical_arch(kernel.arch)
        if canon not in ("auto", "unknown") and canon not in self.supported_archs:
            return []

        pre_raw_guarded, raw_idxs = _pre_raw_and_raw_indices(kernel)
        active_end = kernel.tail if kernel.tail > 0 else len(kernel.insns)
        sites: list[Site] = []

        for ins in kernel.insns[:active_end]:
            if ins.base_op.upper() != "BRA":
                continue
            if ins.guard == "@!PT":
                continue
            # Fail-closed: unfrozen BRA has no control word to raise safely
            if ins.ctrl is None:
                continue
            if ins.ctrl.stall >= self.min_stall:
                continue
            # Fail-closed: explicitly frozen/pinned instruction index
            if ins.idx in self.pinned_indices:
                continue
            # Fail-closed: barrier-arming BRA control word (read_bar / write_bar set)
            if ins.ctrl.read_bar is not None or ins.ctrl.write_bar is not None:
                continue
            # Fail-closed: opaque __raw__ pre-window or direct __raw__ branch target
            if ins.idx in pre_raw_guarded:
                continue
            tgt_idx = _resolve_bra_target_idx(kernel, ins)
            if tgt_idx is not None and tgt_idx in raw_idxs:
                continue
            # Fail-closed: immediately follows fragile BAR.SYNC.DEFER_BLOCKING (<S08) or DEPBAR (<S04)
            if _has_barrier_constrained_pred(kernel, ins.idx):
                continue

            new_yield = False if self.target_stall >= 12 else ins.ctrl.yield_flag
            sites.append(
                Site(
                    insn_idx=ins.idx,
                    end_idx=ins.idx + 1,
                    detail=(
                        f"Raise {ins.opcode_full} insn[{ins.idx}] stall "
                        f"S{ins.ctrl.stall:02d} -> S{self.target_stall:02d} "
                        f"(PC%128={ins.addr % 128:#x}, eliminates B300 wrong-path fetch cliff & +141% pJ_dyn)."
                    ),
                    metadata={
                        "old_stall": ins.ctrl.stall,
                        "new_stall": self.target_stall,
                        "old_yield": ins.ctrl.yield_flag,
                        "new_yield": new_yield,
                        "pc_mod_128": ins.addr % 128,
                        "opcode": ins.opcode_full,
                    },
                )
            )

        return sites

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail=f"No B300 BRA instructions with stall < S{self.min_stall:02d} eligible for update.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}

        for s in sites:
            ins = kernel.insns[s.insn_idx]
            if ins.ctrl is None:
                continue
            new_stall = int(s.metadata["new_stall"])
            new_yield = bool(s.metadata["new_yield"])
            new_ctrl = replace(ins.ctrl, stall=new_stall, yield_flag=new_yield)
            replacements[s.insn_idx] = [replace_insn_ctrl(lines[insn_lines[s.insn_idx]], new_ctrl)]

        if not replacements:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No frozen BRA control words updated.",
            )

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(replacements),
            sass_text=new_sass,
            detail=(
                f"b300-bra-s04 enforced stall >= S{self.target_stall:02d} on "
                f"{len(replacements)} BRA instruction(s) (0 offset shift)."
            ),
        )
