"""SM120 L2 cache-policy rewrites: ``fix-enl2`` (Note #014) and ``evict-first`` (Note #004).

Modes:
- ``fix-enl2``: Fixes the ``ptxas 13.3`` silent bug on ``LDG.E.EF.{64,128,U64,256}``
  lacking ``.ENL2`` (or using ``.EFL2``), which evicts lines from GB202's 2.5x
  compressed L2 under ``COMP_GENERIC=1``. Dynamically verifies the canonical encoding
  against ``cubit.encode``: emits ``.ENL2`` whenever supported by the active ISA table
  (e.g. ``LDG.E.EF.ENL2.256`` or extended 64/128 tables), and falls back cleanly to
  normal L2 cache-allocate (dropping ``.EF`` -> ``LDG.E.{64,128}``) when 64/128-bit
  ``.ENL2`` is absent from the ISA table.
- ``evict-first``: Identifies streaming ``LDG``/``LDGSTS`` loads using ``desc[URn]``
  in hot loops, allocates a completely unused even-aligned uniform pair ``URk:URk+1``,
  emits ``UMOV URk, 0x12f00000 ; UMOV URk+1, URZ ;`` in the kernel prologue (with
  silicon-safe uniform stall distance >= 13 and ``Y=0`` on ``S13`` for 0 OPEX), and
  retargets ``desc[URn]`` -> ``desc[URk]``.
"""

from __future__ import annotations

import re

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import ControlWord, KernelIR, SassInsn
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    find_free_ur_pair,
    format_insn_body,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    try_encode,
)

_DESC_UR_RE = re.compile(r"desc\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_IMM_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")
_ENL2_TARGET_WIDTHS = frozenset({"64", "128", "U64", "256"})
_EVICT_FIRST_DESC = 0x12F00000


def _parse_imm(tok: str) -> int | None:
    s = tok.strip()
    if not _IMM_RE.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def _known_evict_first_urs(kernel: KernelIR, desc_val: int = _EVICT_FIRST_DESC) -> set[int]:
    urs: set[int] = set()
    for ins in kernel.insns:
        if ins.base_op.upper() in ("UMOV", "ULOP3", "UIADD3") and len(ins.operands) >= 2:
            dsts = ins.dst_ugprs()
            if dsts and any(_parse_imm(op) == desc_val for op in ins.operands[1:]):
                urs.update(dsts)
    return urs


def _choose_fix_enl2_opcode(
    ins: SassInsn,
    arch: str,
    bridge: CubitBridge | None,
) -> tuple[str, str] | None:
    """Return ``(new_opcode_full, strategy)`` verified against ``cubit.encode``."""
    mods = list(ins.modifiers)
    mods_up = [m.upper() for m in mods]

    candidates: list[tuple[str, str]] = []

    # 1. If .EFL2 is present (e.g. LDG.E.EF.EFL2.256), replace EFL2 -> ENL2
    if "EFL2" in mods_up:
        new_mods = ["ENL2" if m.upper() == "EFL2" else m for m in mods]
        candidates.append((f"{ins.base_op}.{'.'.join(new_mods)}", "replace_efl2_with_enl2"))

    # 2. Insert .ENL2 directly after .EF (canonical order: E < L1-hint < L2-hint < size)
    if "ENL2" not in mods_up and "EF" in mods_up:
        ef_pos = mods_up.index("EF")
        new_mods = mods[: ef_pos + 1] + ["ENL2"] + mods[ef_pos + 1 :]
        candidates.append((f"{ins.base_op}.{'.'.join(new_mods)}", "insert_enl2"))
        # Alternate ordering: ENL2 at end
        candidates.append((f"{ins.base_op}.{'.'.join(mods + ['ENL2'])}", "append_enl2"))

    # 3. Fallback when 64/128-bit .ENL2 has no row in sm120 table: restore normal L2 (.CA)
    #    by removing .EF (DESIGN_V2.md §5.2: "przywraca .ENL2 (lub .CA) na LDG.E.EF.{64,128}")
    if "EF" in mods_up:
        ca_mods = [m for m in mods if m.upper() not in ("EF", "EFL2")]
        if ca_mods:
            candidates.append((f"{ins.base_op}.{'.'.join(ca_mods)}", "fallback_normal_l2_ca"))

    for cand_opcode, strategy in candidates:
        cand_body = format_insn_body(ins.guard, cand_opcode, ins.operands)
        if try_encode(bridge, cand_body, arch):
            return cand_opcode, strategy

    return None


class L2PolicyPass:
    """SM120 L2 policy pass supporting ``fix-enl2`` and ``evict-first`` modes."""

    name: str = "l2-policy"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a"})

    def __init__(
        self,
        *,
        mode: str = "evict-first",
        evict_first_desc: int = _EVICT_FIRST_DESC,
        bridge: CubitBridge | None = None,
    ) -> None:
        norm_mode = mode.strip().lower().replace("_", "-")
        if norm_mode not in ("fix-enl2", "evict-first"):
            raise ValueError(f"Unsupported l2-policy mode `{mode}`; expected 'fix-enl2' or 'evict-first'.")
        self.mode = norm_mode
        self.evict_first_desc = evict_first_desc
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if self.mode == "fix-enl2":
            return self._analyze_fix_enl2(kernel)
        return self._analyze_evict_first(kernel)

    def _analyze_fix_enl2(self, kernel: KernelIR) -> list[Site]:
        sites: list[Site] = []
        for ins in kernel.insns:
            if ins.base_op.upper() != "LDG":
                continue
            if not (ins.has_modifier("E") and ins.has_modifier("EF")):
                continue
            if ins.has_modifier("ENL2"):
                continue
            if not any(ins.has_modifier(w) for w in _ENL2_TARGET_WIDTHS):
                continue

            chosen = _choose_fix_enl2_opcode(ins, kernel.arch, self.bridge)
            if chosen is None:
                continue
            new_opcode, strategy = chosen
            sites.append(
                Site(
                    insn_idx=ins.idx,
                    end_idx=ins.idx + 1,
                    detail=f"Rewrite {ins.opcode_full} -> {new_opcode} ({strategy}).",
                    metadata={
                        "mode": "fix-enl2",
                        "old_opcode": ins.opcode_full,
                        "new_opcode": new_opcode,
                        "strategy": strategy,
                    },
                )
            )
        return sites

    def _analyze_evict_first(self, kernel: KernelIR) -> list[Site]:
        if not kernel.insns:
            return []

        ef_urs = _known_evict_first_urs(kernel, self.evict_first_desc)

        # Target streaming LDG/LDGSTS inside hot loops (fallback to whole kernel if no loops)
        if kernel.loops:
            candidate_idxs = sorted({i for lp in kernel.loops for i in lp.body_insns})
        else:
            candidate_idxs = list(range(kernel.tail))

        targets: list[tuple[int, int]] = []
        for i in candidate_idxs:
            ins = kernel.insns[i]
            if ins.base_op.upper() not in ("LDG", "LDGSTS"):
                continue
            if ins.has_modifier("EF") or ins.has_modifier("CS") or ins.has_modifier("LU"):
                continue
            desc_ur: int | None = None
            for op in ins.operands:
                m = _DESC_UR_RE.search(op)
                if m:
                    desc_ur = int(m.group(1))
                    break
            if desc_ur is None or desc_ur in ef_urs:
                continue
            targets.append((i, desc_ur))

        if not targets:
            return []

        free_ur = find_free_ur_pair(kernel, self.bridge, min_ur=4, max_ur=60)
        if free_ur is None:
            return []

        # Verify prologue UMOV pair encodes cleanly
        if not (
            try_encode(self.bridge, f"UMOV UR{free_ur}, 0x{self.evict_first_desc:x}", kernel.arch)
            and try_encode(self.bridge, f"UMOV UR{free_ur + 1}, URZ", kernel.arch)
        ):
            return []

        sites: list[Site] = []
        for idx, old_ur in targets:
            ins = kernel.insns[idx]
            new_ops = tuple(
                _DESC_UR_RE.sub(f"desc[UR{free_ur}]", op) for op in ins.operands
            )
            if not try_encode(
                self.bridge,
                format_insn_body(ins.guard, ins.opcode_full, new_ops),
                kernel.arch,
            ):
                continue
            sites.append(
                Site(
                    insn_idx=idx,
                    end_idx=idx + 1,
                    detail=(
                        f"Retarget streaming {ins.opcode_full} insn[{idx}] "
                        f"desc[UR{old_ur}] -> desc[UR{free_ur}] (L2::evict_first 0x{self.evict_first_desc:08x})."
                    ),
                    metadata={
                        "mode": "evict-first",
                        "old_ur": old_ur,
                        "new_ur": free_ur,
                        "desc_val": self.evict_first_desc,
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
                detail=f"No l2-policy ({self.mode}) sites found.",
            )

        if self.mode == "fix-enl2":
            return self._apply_fix_enl2(kernel, sites)
        return self._apply_evict_first(kernel, sites)

    def _apply_fix_enl2(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}

        for s in sites:
            ins = kernel.insns[s.insn_idx]
            new_opcode = str(s.metadata["new_opcode"])
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            replacements[s.insn_idx] = [
                format_insn_line(
                    ins.ctrl,
                    ins.guard,
                    new_opcode,
                    ins.operands,
                    indent=indent,
                    inline_label=inline_lbl,
                )
            ]

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        strategies = sorted({str(s.metadata.get("strategy", "")) for s in sites})
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(replacements),
            sass_text=new_sass,
            detail=f"l2-policy:fix-enl2 rewrote {len(replacements)} LDG site(s) ({', '.join(strategies)}).",
        )

    def _apply_evict_first(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        free_ur = int(sites[0].metadata["new_ur"])
        desc_val = int(sites[0].metadata.get("desc_val", self.evict_first_desc))

        is_frozen = any(ins.is_frozen for ins in kernel.insns)
        first_indent, _, _ = split_inline_label(lines[insn_lines[0]])
        if not first_indent:
            first_indent = "    "

        if is_frozen:
            # S01 + S13 (Y=0 on S13 -> 0 OPEX) ensures >= 13-cycle uniform latency floor
            # before any LDG/LDGSTS consumer in dep_latency_sm120.json!
            c0 = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=True, stall=1)
            c1 = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=False, stall=13)
            prologue_insns = [
                format_insn_line(c0, None, "UMOV", (f"UR{free_ur}", f"0x{desc_val:x}"), indent=first_indent),
                format_insn_line(c1, None, "UMOV", (f"UR{free_ur + 1}", "URZ"), indent=first_indent),
            ]
        else:
            prologue_insns = [
                format_insn_line(None, None, "UMOV", (f"UR{free_ur}", f"0x{desc_val:x}"), indent=first_indent),
                format_insn_line(None, None, "UMOV", (f"UR{free_ur + 1}", "URZ"), indent=first_indent),
            ]

        replacements: dict[int, list[str]] = {}
        for s in sites:
            ins = kernel.insns[s.insn_idx]
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            new_ops = tuple(_DESC_UR_RE.sub(f"desc[UR{free_ur}]", op) for op in ins.operands)
            replacements[s.insn_idx] = [
                format_insn_line(
                    ins.ctrl,
                    ins.guard,
                    ins.opcode_full,
                    new_ops,
                    indent=indent,
                    inline_label=inline_lbl,
                )
            ]

        new_sass = rewrite_insn_lines(
            kernel.raw_text,
            replacements,
            insertions_before_label={0: prologue_insns},
        )
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(replacements),
            sass_text=new_sass,
            detail=(
                f"l2-policy:evict-first allocated UR{free_ur}:UR{free_ur + 1} "
                f"(0x{desc_val:08x}) and retargeted {len(replacements)} streaming load(s)."
            ),
        )
