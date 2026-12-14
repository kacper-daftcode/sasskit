"""Zero-trampoline register pressure rescue (``reg-rescue``).

Two-step strategy (zero trampolines, zero added spills past COM-002 cliff):

- **Step A (`cubit.ra_full`):** Runs full from-zero register allocation via
  ``cubit.ra_full`` and accepts the reallocated SASS ONLY when the allocated register
  watermark drops ``regcount`` by at least 1 full 8-register hardware granule
  (``new_granule <= orig_granule - 8`` and ``new_granule < orig_regcount``) with zero
  added ``LDL``/``STL`` spills.
- **Step B (Clean IR Rematerialization + re-RA):** When ``peak_live_r`` (or
  ``ra_full`` watermark) is 1–3 registers above a granule boundary so Step A alone
  cannot drop a granule, identifies loop-invariant / long-lived cheap scalar constant
  definitions (``MOV Rx, imm`` or ``MOV Rx, RZ``) with a single use and sinks them
  right next to their use (preserving predecessor stall spacing & OPEX safety) before
  re-running ``cubit.ra_full``.
- **Honest refusal:** Returns ``applied=False`` if the kernel already fits its minimum
  granule or cannot drop a full 8-register granule without spilling.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import (
    ControlWord,
    KernelIR,
    SassInsn,
    compute_gpr_liveness,
    parse_frozen_sass,
)
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    update_regcount_directive,
)

_IMM_OR_RZ_RE = re.compile(r"^(?:RZ|0x[0-9a-fA-F]+|-?\d+)$", re.IGNORECASE)
_GRANULE = 8
_SHADOW_REGS = 2  # SM120 BUG-040: declared EIATTR_REGCOUNT N exposes R0..R(N-3)


def _granule_of(regcount: int, granule: int = _GRANULE) -> int:
    val = max(1, regcount)
    return ((val + granule - 1) // granule) * granule


def _needed_regcount_for_watermark(watermark: int, arch: str, granule: int = _GRANULE) -> int:
    """Compute legal EIATTR_REGCOUNT granule for ``watermark`` live GPRs (R0..R{watermark-1})."""
    shadow = _SHADOW_REGS if arch in ("sm_120", "sm_121a", "sm120", "sm121a") else _SHADOW_REGS
    return _granule_of(max(1, watermark) + shadow, granule)


def _update_reg_range_directive(sass_text: str, watermark: int) -> str:
    """Keep `.reg R0-R<max>` consistent with a tightened allocation."""
    max_r = max(0, watermark - 1)
    return re.sub(
        r"^(\s*\.reg\s+R0-R)\d+\b",
        rf"\g<1>{max_r}",
        sass_text,
        count=1,
        flags=re.MULTILINE,
    )


def _count_spills(sass_text: str, arch: str) -> int:
    kernels = parse_frozen_sass(sass_text, arch=arch)
    return sum(
        1
        for k in kernels
        for ins in k.insns
        if ins.base_op.upper() in ("LDL", "STL")
    )


def _find_remat_candidates(
    kernel: KernelIR,
    target_granule: int,
) -> list[dict[str, Any]]:
    """Find cheap single-def, single-use ``MOV Rx, imm|RZ`` ops live across high-pressure spans."""
    live_in, _live_out, peak_live = compute_gpr_liveness(kernel)
    if peak_live <= target_granule:
        return []

    # Count all defs and uses per GPR across the kernel
    defs_by_reg: dict[int, list[int]] = {}
    uses_by_reg: dict[int, list[int]] = {}
    for ins in kernel.insns:
        for d in ins.dst_gprs():
            defs_by_reg.setdefault(d, []).append(ins.idx)
        for u in ins.src_gprs():
            uses_by_reg.setdefault(u, []).append(ins.idx)

    # Identify instruction indices where live GPR count exceeds target_granule
    hot_indices = {i for i, li in enumerate(live_in) if len(li) > target_granule}
    if not hot_indices:
        return []

    candidates: list[dict[str, Any]] = []
    for ins in kernel.insns:
        if ins.base_op.upper() != "MOV" or ins.guard is not None or ins.modifiers:
            continue
        if len(ins.operands) != 2:
            continue
        dsts = ins.dst_gprs()
        if len(dsts) != 1 or ins.src_gprs() or ins.src_ugprs():
            continue
        if not _IMM_OR_RZ_RE.match(ins.operands[1].strip()):
            continue
        # Do not delete an instruction that carries scoreboard waits or barriers
        if ins.ctrl is not None and (
            ins.ctrl.wait_mask != 0
            or ins.ctrl.read_bar is not None
            or ins.ctrl.write_bar is not None
        ):
            continue

        rx = dsts[0]
        if defs_by_reg.get(rx) != [ins.idx]:
            continue
        uses = uses_by_reg.get(rx, [])
        if len(uses) != 1:
            continue
        use_idx = uses[0]
        if use_idx <= ins.idx + 1:
            continue

        # Must actually be live at one or more high-pressure instructions strictly between def and use
        hot_covered = [h for h in hot_indices if ins.idx < h <= use_idx and rx in live_in[h]]
        if not hot_covered:
            continue

        # Must not be immediately preceded by the same single use in a tight loop where def is inside
        # a deeper loop than use
        def_lp = kernel.loop_of(ins.idx)
        use_lp = kernel.loop_of(use_idx)
        if def_lp is not None and (use_lp is None or def_lp.depth > use_lp.depth):
            continue

        candidates.append({
            "reg": rx,
            "def_idx": ins.idx,
            "use_idx": use_idx,
            "imm": ins.operands[1].strip(),
            "hot_covered": len(hot_covered),
        })

    # Prefer candidates covering the most high-pressure points
    candidates.sort(key=lambda c: (-int(c["hot_covered"]), int(c["def_idx"])))
    return candidates


def _apply_remat_sinking(
    kernel: KernelIR,
    candidates: list[dict[str, Any]],
) -> str:
    """Sink selected ``MOV Rx, imm`` definitions next to their single uses safely."""
    lines = kernel.raw_text.splitlines()
    insn_lines = locate_insn_lines(kernel.raw_text)
    is_frozen = any(ins.is_frozen for ins in kernel.insns)

    replacements: dict[int, list[str]] = {}
    insertions_after_label: dict[int, list[str]] = {}
    # Accumulate extra stall cycles to preserve spacing when deleting def_idx
    stall_adds: dict[int, int] = {}

    deleted_idxs = {int(c["def_idx"]) for c in candidates}

    for cand in candidates:
        def_idx = int(cand["def_idx"])
        use_idx = int(cand["use_idx"])
        rx = int(cand["reg"])
        imm = str(cand["imm"])

        def_ins = kernel.insns[def_idx]
        replacements[def_idx] = []

        # Preserve predecessor stall distance when removing def_idx from a frozen block
        if is_frozen and def_ins.ctrl is not None and def_idx > 0:
            def_blk = kernel.block_of(def_idx)
            # Walk back to nearest non-deleted instruction in the same basic block
            prev_i = def_idx - 1
            while prev_i >= 0 and prev_i in deleted_idxs:
                prev_i -= 1
            if prev_i >= 0 and (def_blk is None or prev_i >= def_blk.start):
                stall_adds[prev_i] = stall_adds.get(prev_i, 0) + def_ins.ctrl.stall

        use_indent, _, _ = split_inline_label(lines[insn_lines[use_idx]])
        if not use_indent:
            use_indent = "    "

        if is_frozen:
            # S06 satisfies both SM120 (data default 6) and SM103a (data default 5) with 0 OPEX
            c_mov = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=True, stall=6)
            sunk_line = format_insn_line(c_mov, None, "MOV", (f"R{rx}", imm), indent=use_indent)
        else:
            sunk_line = format_insn_line(None, None, "MOV", (f"R{rx}", imm), indent=use_indent)

        insertions_after_label.setdefault(use_idx, []).append(sunk_line)

    for prev_i, add_s in stall_adds.items():
        if prev_i in replacements:
            continue
        p_ins = kernel.insns[prev_i]
        if p_ins.ctrl is None:
            continue
        new_stall = min(15, p_ins.ctrl.stall + add_s)
        new_yield = p_ins.ctrl.yield_flag and new_stall < 12
        p_indent, p_lbl, _ = split_inline_label(lines[insn_lines[prev_i]])
        replacements[prev_i] = [
            format_insn_line(
                replace(p_ins.ctrl, stall=new_stall, yield_flag=new_yield),
                p_ins.guard,
                p_ins.opcode_full,
                p_ins.operands,
                indent=p_indent,
                inline_label=p_lbl,
            )
        ]

    return rewrite_insn_lines(
        kernel.raw_text,
        replacements,
        insertions_after_label=insertions_after_label,
    )


class RegRescuePass:
    """Zero-trampoline register granule rescue via ``cubit.ra_full`` + clean IR rematerialization."""

    name: str = "reg-rescue"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def _run_ra(self, sass_text: str, kernel_name: str, arch: str) -> tuple[str, int, int | None] | None:
        if self.bridge is None or not self.bridge.has_func("ra_full"):
            return None
        ra_target = "sm120" if arch in ("sm_120", "sm_121a") else None
        try:
            out_text, reports = self.bridge.ra_full(
                sass_text,
                arch=arch,
                target=ra_target,
                allow_uninit_entry=(ra_target is not None),
            )
        except Exception:
            if ra_target is not None:
                try:
                    out_text, reports = self.bridge.ra_full(sass_text, arch=arch)
                except Exception:
                    return None
            else:
                return None
        for rep in reports:
            if rep.get("name") == kernel_name or len(reports) == 1:
                full = rep.get("full")
                if isinstance(full, dict) and full.get("r_watermark") is not None:
                    rc = int(rep["regcount"]) if rep.get("regcount") is not None else None
                    return out_text, int(full["r_watermark"]), rc
        return None

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if kernel.regcount is None or not kernel.insns:
            return []
        # Fail closed when opaque __raw__ words exist: RA cannot rename registers inside raw words
        if "__raw__" in kernel.raw_text:
            return []

        orig_rc = kernel.regcount
        orig_granule = _granule_of(orig_rc, _GRANULE)
        if orig_granule <= _GRANULE:
            return []

        # Step A probe: try direct cubit.ra_full
        ra_res = self._run_ra(kernel.raw_text, kernel.name, kernel.arch)
        if ra_res is not None:
            _out_text, watermark, _ra_rc = ra_res
            new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
            if new_granule <= orig_granule - _GRANULE and new_granule < orig_rc:
                return [
                    Site(
                        insn_idx=0,
                        end_idx=len(kernel.insns),
                        detail=(
                            f"Step A (cubit.ra_full): watermark={watermark} drops regcount "
                            f"{orig_rc} (granule {orig_granule}) -> {new_granule} "
                            f"(saves {(orig_granule - new_granule) // _GRANULE} granule(s))."
                        ),
                        metadata={
                            "step": "A",
                            "orig_regcount": orig_rc,
                            "orig_granule": orig_granule,
                            "watermark": watermark,
                            "target_granule": new_granule,
                        },
                    )
                ]
            effective_peak = watermark
        else:
            _li, _lo, effective_peak = compute_gpr_liveness(kernel)

        # Step B probe: when peak + shadow is 1..3 regs above a lower granule boundary, try rematerialization
        eff_with_shadow = effective_peak + _SHADOW_REGS
        excess = eff_with_shadow % _GRANULE
        if 1 <= excess <= 3:
            target_granule = eff_with_shadow - excess
            target_live = target_granule - _SHADOW_REGS
            if target_granule >= _GRANULE and target_granule <= orig_granule - _GRANULE and target_granule < orig_rc:
                cands = _find_remat_candidates(kernel, target_live)
                if cands:
                    return [
                        Site(
                            insn_idx=int(cands[0]["def_idx"]),
                            end_idx=int(cands[0]["use_idx"]) + 1,
                            detail=(
                                f"Step B (remat + ra_full): peak={effective_peak} (+2 shadow) is {excess} reg(s) "
                                f"above granule {target_granule}; {len(cands)} MOV-imm sink candidate(s)."
                            ),
                            metadata={
                                "step": "B",
                                "orig_regcount": orig_rc,
                                "orig_granule": orig_granule,
                                "effective_peak": effective_peak,
                                "excess": excess,
                                "target_granule": target_granule,
                                "candidates": cands,
                            },
                        )
                    ]

        return []

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites or kernel.regcount is None:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="Kernel already fits its minimum granule; no reg-rescue applied.",
            )

        orig_rc = kernel.regcount
        orig_granule = _granule_of(orig_rc, _GRANULE)
        orig_spills = _count_spills(kernel.raw_text, kernel.arch)
        site = sites[0]
        step = str(site.metadata.get("step", "A"))

        if step == "A":
            ra_res = self._run_ra(kernel.raw_text, kernel.name, kernel.arch)
            if ra_res is None:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="cubit.ra_full unavailable or declined allocation.",
                )
            ra_sass, watermark, _ra_rc = ra_res
            new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
            if new_granule > orig_granule - _GRANULE or new_granule >= orig_rc:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail=f"Step A did not drop a full 8-reg granule (watermark={watermark}, needed={new_granule}, orig={orig_rc}).",
                )
            if _count_spills(ra_sass, kernel.arch) > orig_spills:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="Refused: reallocation increased LDL/STL spills (COM-002 guard).",
                )
            final_sass = update_regcount_directive(_update_reg_range_directive(ra_sass, watermark), new_granule)
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=len(sites),
                sites_applied=1,
                sass_text=final_sass,
                detail=(
                    f"reg-rescue Step A: {orig_rc} -> {new_granule} regs "
                    f"(watermark={watermark}, saved {(orig_granule - new_granule) // _GRANULE} granule(s), 0 spills)."
                ),
            )

        # Step B: Sink MOV-imm candidates incrementally until ra_full drops a full 8-reg granule
        cands: list[dict[str, Any]] = list(site.metadata.get("candidates", []))
        target_granule = int(site.metadata["target_granule"])
        excess = int(site.metadata.get("excess", 1))

        # Try sinking k = excess .. len(cands) candidates (minimum needed to drop a granule)
        for k_sink in range(min(excess, len(cands)), len(cands) + 1):
            chosen = cands[:k_sink]
            remat_sass = _apply_remat_sinking(kernel, chosen)
            if _count_spills(remat_sass, kernel.arch) > orig_spills:
                continue

            ra_res = self._run_ra(remat_sass, kernel.name, kernel.arch)
            if ra_res is not None:
                ra_sass, watermark, _ra_rc = ra_res
                new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
                if (
                    new_granule <= target_granule
                    and new_granule <= orig_granule - _GRANULE
                    and new_granule < orig_rc
                    and _count_spills(ra_sass, kernel.arch) <= orig_spills
                ):
                    final_sass = update_regcount_directive(
                        _update_reg_range_directive(ra_sass, watermark), new_granule
                    )
                    return RewriteResult(
                        pass_name=self.name,
                        applied=True,
                        sites_found=len(cands),
                        sites_applied=k_sink,
                        sass_text=final_sass,
                        detail=(
                            f"reg-rescue Step B: rematerialized {k_sink} MOV-imm op(s) + cubit.ra_full "
                            f"dropped regcount {orig_rc} -> {new_granule} (watermark={watermark}, 0 spills)."
                        ),
                    )
            else:
                # Offline fallback check via Python liveness
                remat_kernels = parse_frozen_sass(remat_sass, arch=kernel.arch)
                if remat_kernels:
                    _li, _lo, new_peak = compute_gpr_liveness(remat_kernels[0])
                    new_granule = _needed_regcount_for_watermark(new_peak, kernel.arch)
                    if new_granule <= orig_granule - _GRANULE and new_granule < orig_rc:
                        final_sass = update_regcount_directive(
                            _update_reg_range_directive(remat_sass, new_peak), new_granule
                        )
                        return RewriteResult(
                            pass_name=self.name,
                            applied=True,
                            sites_found=len(cands),
                            sites_applied=k_sink,
                            sass_text=final_sass,
                            detail=(
                                f"reg-rescue Step B (offline): rematerialized {k_sink} MOV-imm op(s), "
                                f"peak {new_peak} -> {new_granule}."
                            ),
                        )

        return RewriteResult(
            pass_name=self.name,
            applied=False,
            sites_found=len(cands),
            sites_applied=0,
            sass_text=kernel.raw_text,
            detail="Refused: could not drop a full 8-reg granule cleanly without spilling.",
        )
