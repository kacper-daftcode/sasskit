"""Blackwell L2 cache-policy rewrites: ``fix-enl2`` (#014) and ``desc[UR]`` policies (#004, #008, #021).

Modes:
- ``fix-enl2``: Fixes the ``ptxas 13.3`` silent bug on ``LDG.E.EF.{64,128,U64,256}``
  lacking ``.ENL2`` (or using ``.EFL2``), which evicts lines from GB202's 2.5x
  compressed L2 under ``COMP_GENERIC=1``. Dynamically verifies the canonical encoding
  against ``cubit.encode``: emits ``.ENL2`` whenever supported by the active ISA table
  (e.g. ``LDG.E.EF.ENL2.256`` or extended 64/128 tables), and falls back cleanly to
  normal L2 cache-allocate (dropping ``.EF`` -> ``LDG.E.{64,128}``) when 64/128-bit
  ``.ENL2`` is absent from the ISA table.
- ``evict-first`` (``0x12f00000``), ``evict-last`` (``0x14f00000``),
  ``evict-normal`` (``0x16f00000``), ``evict-unchanged`` (``0x10f00000``):
  Identifies ``LDG``/``LDGSTS`` loads using ``desc[URn]`` in hot loops (or kernel body),
  allocates a completely unused even-aligned uniform pair ``URk:URk+1``, and emits the
  verified 64-bit little-endian Blackwell descriptor prologue (Notes #008, #021):

      UMOV UR{k},   URZ ;          // bits[31:0]  = 0x00000000 (low 32-bit word)
      UMOV UR{k+1}, 0x12f00000 ;   // bits[63:32] = policy hi word (bits[63:52] = 0x12f/0x14f/0x16f/0x10f)

  with uniform stall distance >= 13 and ``Y=0`` on ``S13`` (0 OPEX) for compatibility with
  installed ``cubit`` ``dep_latency_sm120.json`` (where ``UMOV -> LDG`` still defaults to ``13``
  until R0 lands ``ts-cr20``; RD8 Front U C11 certified the true silicon floor for
  ``UMOV -> LDG desc[UR]`` is ``S02:Y`` / ``S01:-``, a ``-11..12c`` prologue cut once
  ``ts-cr20`` updates the dep table), then retargets ``desc[URn]`` -> ``desc[URk]``.
"""

from __future__ import annotations

import re

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import (
    DESC_POLICY_BY_MODE,
    DESC_POLICY_EVICT_FIRST,
    ControlWord,
    KernelIR,
    SassInsn,
    analyze_desc_ur_policies,
)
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
_SMEM_OPERAND_RE = re.compile(
    r"\[\s*([^\]+\-]+?)\s*(?:\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\]"
)
_ENL2_TARGET_WIDTHS = frozenset({"64", "128", "U64", "256"})
_WIDE_LOAD_WIDTHS = frozenset({"64", "128", "U64", "256"})
_EVICT_FIRST_DESC = DESC_POLICY_EVICT_FIRST
_SELECTIVE_STREAM_MODES = frozenset({"selective-stream", "selective-stream0", "selective-stream1"})
_LTC_MODES = frozenset({"ltc64b", "ltc128b"})
_VALID_MODES = frozenset(
    {"fix-enl2", "evict-first-wide", *_LTC_MODES, *_SELECTIVE_STREAM_MODES, *DESC_POLICY_BY_MODE.keys()}
)


def _parse_smem_dest(operand: str) -> tuple[str, int]:
    """Extract canonical ``(base_expr, byte_offset)`` from an LDGSTS shared-memory destination."""
    m = _SMEM_OPERAND_RE.search(operand)
    if not m:
        return ("?", 0)
    base = re.sub(r"\s+", "", m.group(1)).upper()
    off_s = m.group(2)
    off = int(off_s, 0) if off_s else 0
    return (base, off)


def partition_ldgsts_streams(
    kernel: KernelIR,
    *,
    already_matching_urs: set[int] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Deterministically partition Tensor-Core ``LDGSTS`` loads into two operand streams (A vs B).

    Strategy:
    1. Split on compiler-allocated SMEM half-space boundary:
       - If distinct SMEM base registers exist with ``min_off == 0`` and ``min_off > 0``
         (e.g. ``[R19+0..0x3000]`` vs ``[R21+0x4000..0x7000]``, including asymmetric tiles),
         the minimum positive ``min_off`` is the exact A/B buffer split.
       - Otherwise (single SMEM base such as FP8 ``[R108+0..0x3000]``), split at the largest
         inter-cluster offset gap (when ``> 1.5 * min_step``) or the half-span midpoint.
    2. Fallback when all offsets are equal (offset baked into SMEM base registers):
       partition distinct ``(smem_base, desc_ur)`` groups in order of first appearance.

    Returns ``(stream0_targets, stream1_targets)`` as lists of ``(insn_idx, desc_ur)``.
    Returns ``([], [])`` if fewer than two non-empty streams exist.
    """
    skip_urs = already_matching_urs or set()
    items: list[tuple[int, int, str, int]] = []  # (idx, desc_ur, smem_base, smem_off)
    for ins in kernel.insns[: kernel.tail]:
        if ins.base_op.upper() != "LDGSTS":
            continue
        if (
            ins.has_modifier("EF")
            or ins.has_modifier("EL")
            or ins.has_modifier("CS")
            or ins.has_modifier("LU")
        ):
            continue
        desc_ur: int | None = None
        for op in ins.operands:
            m = _DESC_UR_RE.search(op)
            if m:
                desc_ur = int(m.group(1))
                break
        if desc_ur is None or desc_ur in skip_urs:
            continue
        smem_base, smem_off = _parse_smem_dest(ins.operands[0] if ins.operands else "")
        items.append((ins.idx, desc_ur, smem_base, smem_off))

    if len(items) < 2:
        return ([], [])

    # 1. SMEM offset boundary partition
    base_min_off: dict[str, int] = {}
    for _idx, _ur, sb, off in items:
        if sb not in base_min_off or off < base_min_off[sb]:
            base_min_off[sb] = off

    zero_bases = [b for b, mo in base_min_off.items() if mo == 0]
    pos_bases = [b for b, mo in base_min_off.items() if mo > 0]
    uniq_offs = sorted({off for _, _, _, off in items})

    split: int | None = None
    if zero_bases and pos_bases:
        split = min(base_min_off[b] for b in pos_bases)
    elif len(uniq_offs) >= 2:
        gaps = [(b - a, b) for a, b in zip(uniq_offs, uniq_offs[1:]) if b > a]
        min_step = min(g for g, _ in gaps)
        max_gap, gap_hi = max(gaps, key=lambda x: (x[0], -x[1]))
        if max_gap * 2 > min_step * 3:
            split = gap_hi
        else:
            span = uniq_offs[-1] + min_step
            split = span // 2

    if split is not None:
        s0 = [(idx, ur) for idx, ur, _, off in items if off < split]
        s1 = [(idx, ur) for idx, ur, _, off in items if off >= split]
        if s0 and s1:
            return (s0, s1)

    # 2. Fallback: partition by distinct (smem_base, desc_ur) groups ordered by first appearance
    groups: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for idx, ur, sb, _off in items:
        groups.setdefault((sb, ur), []).append((idx, ur))
    ordered = sorted(groups.values(), key=lambda g: g[0][0])
    if len(ordered) >= 2:
        half = len(ordered) // 2
        s0 = [pair for grp in ordered[:half] for pair in grp]
        s1 = [pair for grp in ordered[half:] for pair in grp]
        if s0 and s1:
            return (s0, s1)

    return ([], [])


def _known_policy_urs(kernel: KernelIR, desc_val: int, mode: str) -> set[int]:
    """Return even base ``UR{k}`` indices whose ODD high word ``UR{k+1}`` holds ``desc_val``/``mode``."""
    valid_policies, _swapped = analyze_desc_ur_policies(kernel)
    return {
        k_even
        for k_even, (pname, hi_word, _idx) in valid_policies.items()
        if hi_word == desc_val or pname == mode
    }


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


_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})


class L2PolicyPass:
    """Blackwell L2 policy pass supporting ``fix-enl2``, ``evict-first``, ``evict-normal``, ``evict-last``, and ``evict-unchanged``."""

    name: str = "l2-policy"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        mode: str = "evict-first",
        evict_first_desc: int | None = None,
        bridge: CubitBridge | None = None,
    ) -> None:
        norm_mode = mode.strip().lower().replace("_", "-")
        if norm_mode not in _VALID_MODES:
            valid_list = ", ".join(sorted(_VALID_MODES))
            raise ValueError(f"Unsupported l2-policy mode `{mode}`; expected one of: {valid_list}.")
        self.mode = norm_mode
        if norm_mode == "fix-enl2":
            self.supported_archs = frozenset({"sm_120", "sm_121a"})
            self.desc_val = _EVICT_FIRST_DESC if evict_first_desc is None else int(evict_first_desc)
            self.wide_only = False
            self.selective_stream: int | None = None
        elif norm_mode in _LTC_MODES:
            self.supported_archs = (
                frozenset({"sm_103a", "sm_100a"})
                if norm_mode == "ltc64b"
                else frozenset({"sm_120", "sm_121a"})
            )
            self.desc_val = DESC_POLICY_EVICT_FIRST if evict_first_desc is None else int(evict_first_desc)
            self.wide_only = False
            self.selective_stream = None
        elif norm_mode == "evict-first-wide":
            self.supported_archs = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})
            self.desc_val = DESC_POLICY_EVICT_FIRST if evict_first_desc is None else int(evict_first_desc)
            self.wide_only = True
            self.selective_stream = None
        elif norm_mode in _SELECTIVE_STREAM_MODES:
            self.supported_archs = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})
            self.desc_val = DESC_POLICY_EVICT_FIRST if evict_first_desc is None else int(evict_first_desc)
            self.wide_only = False
            self.selective_stream = 0 if norm_mode == "selective-stream0" else 1
        else:
            self.supported_archs = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})
            default_desc = DESC_POLICY_BY_MODE[norm_mode]
            self.desc_val = default_desc if evict_first_desc is None else int(evict_first_desc)
            self.wide_only = False
            self.selective_stream = None
        # Preserve backwards-compatible attribute name
        self.evict_first_desc = self.desc_val
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if self.mode == "fix-enl2":
            return self._analyze_fix_enl2(kernel)
        if self.mode in _LTC_MODES:
            return self._analyze_ltc_modifier(kernel)
        return self._analyze_policy_desc(kernel)

    def _analyze_ltc_modifier(self, kernel: KernelIR) -> list[Site]:
        """RD11 L2 promotion modifier rewrite: ``ltc64b`` (B300 shrink) & ``ltc128b`` (SM120 regular-stride promote)."""
        target_mod = "LTC64B" if self.mode == "ltc64b" else "LTC128B"
        sites: list[Site] = []
        for ins in kernel.insns:
            if ins.guard == "@!PT" or ins.base_op.upper() != "LDG" or not ins.has_modifier("E"):
                continue
            if ins.has_modifier(target_mod):
                continue
            mods = [m for m in ins.modifiers if m.upper() not in ("LTC64B", "LTC128B", "LTC256B")]
            # Place LTC64B / LTC128B directly before width modifier (or at end of modifier list)
            width_pos = next(
                (idx for idx, m in enumerate(mods) if m.upper() in ("U8", "S8", "U16", "S16", "32", "64", "U64", "128", "256")),
                len(mods),
            )
            new_mods = mods[:width_pos] + [target_mod] + mods[width_pos:]
            new_opcode = f"{ins.base_op}.{'.'.join(new_mods)}"
            cand_body = format_insn_body(ins.guard, new_opcode, ins.operands)
            if not try_encode(self.bridge, cand_body, kernel.arch):
                continue
            sites.append(
                Site(
                    insn_idx=ins.idx,
                    end_idx=ins.idx + 1,
                    detail=f"Rewrite {ins.opcode_full} -> {new_opcode} ({self.mode}).",
                    metadata={
                        "mode": self.mode,
                        "old_opcode": ins.opcode_full,
                        "new_opcode": new_opcode,
                        "strategy": f"set_{self.mode}",
                    },
                )
            )
        return sites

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

    def _analyze_policy_desc(self, kernel: KernelIR) -> list[Site]:
        if not kernel.insns:
            return []

        already_matching_urs = _known_policy_urs(kernel, self.desc_val, self.mode)
        # Fail closed: inserting prologue UMOV instructions shifts all subsequent byte offsets,
        # which breaks hardcoded return-PC immediates (`MOV Rn, 0x... ; CALL.REL.NOINC ; ... RET`),
        # indirect jump tables (`BRX`/`BRXU`/`JMX`/`JMXU`), and `LEPC` PC-relative math -> infinite GPU loop!
        has_pc_sensitive = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in kernel.insns)
        if has_pc_sensitive and not already_matching_urs:
            return []

        has_tc = any(ins.base_op.upper() in ("HMMA", "QMMA", "OMMA", "IMMA", "DMMA") for ins in kernel.insns[:kernel.tail])
        targets: list[tuple[int, int]] = []
        if self.selective_stream is not None:
            if not has_tc:
                return []
            s0, s1 = partition_ldgsts_streams(kernel, already_matching_urs=already_matching_urs)
            targets = s0 if self.selective_stream == 0 else s1
        else:
            # Target streaming LDG/LDGSTS inside hot loops (fallback to whole kernel if no loops)
            if kernel.loops:
                candidate_idxs = sorted({i for lp in kernel.loops for i in lp.body_insns})
            else:
                candidate_idxs = list(range(kernel.tail))

            for i in candidate_idxs:
                ins = kernel.insns[i]
                bop = ins.base_op.upper()
                if bop not in ("LDG", "LDGSTS"):
                    continue
                if self.mode in ("evict-first", "evict-first-wide"):
                    # Never overwrite explicit cache policies (.EF, .EL evict-last, .CS, .LU),
                    # and never apply evict-first to TC-tiled LDGSTS (destroys inter-CTA L2 tile reuse!).
                    if (
                        ins.has_modifier("EF")
                        or ins.has_modifier("EL")
                        or ins.has_modifier("CS")
                        or ins.has_modifier("LU")
                        or (has_tc and bop == "LDGSTS")
                    ):
                        continue
                    if self.wide_only and not any(ins.has_modifier(w) for w in _WIDE_LOAD_WIDTHS):
                        continue
                desc_ur: int | None = None
                for op in ins.operands:
                    m = _DESC_UR_RE.search(op)
                    if m:
                        desc_ur = int(m.group(1))
                        break
                if desc_ur is None or desc_ur in already_matching_urs:
                    continue
                targets.append((i, desc_ur))

        if not targets:
            return []

        free_ur = find_free_ur_pair(kernel, self.bridge, min_ur=4, max_ur=60)
        if free_ur is None:
            return []

        # Verify little-endian 64-bit desc[UR] prologue UMOV pair encodes cleanly:
        #   UR{free_ur}   (even, bits[31:0])  = URZ (0x00000000)
        #   UR{free_ur+1} (odd,  bits[63:32]) = 0x12f00000 / 0x14f00000 / 0x16f00000 / 0x10f00000
        if not (
            try_encode(self.bridge, f"UMOV UR{free_ur}, URZ", kernel.arch)
            and try_encode(self.bridge, f"UMOV UR{free_ur + 1}, 0x{self.desc_val:x}", kernel.arch)
        ):
            return []

        policy_label = self.mode.replace("-", "_")
        sites: list[Site] = []
        # Cache cubit.encode verification by normalized instruction shape (guard, opcode, operand kinds)
        # so 350+ structurally identical LDGs in 25k-insn kernels don't re-verify the same encoding row.
        shape_enc_cache: dict[tuple[bool, str, tuple[str, ...]], bool] = {}
        for idx, old_ur in targets:
            ins = kernel.insns[idx]
            new_ops = tuple(
                _DESC_UR_RE.sub(f"desc[UR{free_ur}]", op) for op in ins.operands
            )
            shape_key = (
                ins.guard is not None,
                ins.opcode_full,
                tuple(
                    "desc_imm" if ("desc[" in op and "+" in op) else ("desc" if "desc[" in op else ("R" if op.startswith("R") else op))
                    for op in new_ops
                ),
            )
            ok_enc = shape_enc_cache.get(shape_key)
            if ok_enc is None:
                ok_enc = try_encode(
                    self.bridge,
                    format_insn_body(ins.guard, ins.opcode_full, new_ops),
                    kernel.arch,
                )
                shape_enc_cache[shape_key] = ok_enc
            if not ok_enc:
                continue
            sites.append(
                Site(
                    insn_idx=idx,
                    end_idx=idx + 1,
                    detail=(
                        f"Retarget {ins.opcode_full} insn[{idx}] "
                        f"desc[UR{old_ur}] -> desc[UR{free_ur}] "
                        f"(L2::{policy_label} UR{free_ur}=URZ, UR{free_ur + 1}=0x{self.desc_val:08x})."
                    ),
                    metadata={
                        "mode": self.mode,
                        "old_ur": old_ur,
                        "new_ur": free_ur,
                        "desc_val": self.desc_val,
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

        if self.mode == "fix-enl2" or self.mode in _LTC_MODES:
            return self._apply_fix_enl2(kernel, sites)
        return self._apply_policy_desc(kernel, sites)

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

    def _apply_policy_desc(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        free_ur = int(sites[0].metadata["new_ur"])
        desc_val = int(sites[0].metadata.get("desc_val", self.desc_val))

        is_frozen = any(ins.is_frozen for ins in kernel.insns)
        first_indent, _, _ = split_inline_label(lines[insn_lines[0]])
        if not first_indent:
            first_indent = "    "

        # 64-bit little-endian Blackwell desc[URk] layout (Notes #008, #021):
        #   UR{free_ur}   (even, bits[31:0])  = URZ (0x00000000)
        #   UR{free_ur+1} (odd,  bits[63:32]) = 0x12f00000 / 0x14f00000 / 0x16f00000 / 0x10f00000
        if is_frozen:
            # S01 + S13 (Y=0 on S13 -> 0 OPEX) kept compatible with installed cubit
            # dep_latency_sm120.json where UMOV -> LDG still defaults to 13 until R0 lands
            # ts-cr20. RD8 Front U C11 certified the true Blackwell silicon floor for
            # UMOV UR{k+1}, imm -> LDG desc[UR{k}] is S02:Y (2c, Y=1) / S01:- (1c, Y=0)
            # (-11..12c prologue cut once cubit ts-cr20 lands; note S01:Y fails!).
            c0 = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=True, stall=1)
            c1 = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=False, stall=13)
            prologue_insns = [
                format_insn_line(c0, None, "UMOV", (f"UR{free_ur}", "URZ"), indent=first_indent),
                format_insn_line(c1, None, "UMOV", (f"UR{free_ur + 1}", f"0x{desc_val:x}"), indent=first_indent),
            ]
        else:
            prologue_insns = [
                format_insn_line(None, None, "UMOV", (f"UR{free_ur}", "URZ"), indent=first_indent),
                format_insn_line(None, None, "UMOV", (f"UR{free_ur + 1}", f"0x{desc_val:x}"), indent=first_indent),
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

        # P0b: In-place NOP slot scavenging in prologue OR preheader before first target load (0 offset shift!)
        label_idxs = set(kernel.labels.values())
        scavenged_slots: list[int] = []
        # 1. Scan leading prologue NOPs
        for idx in range(0, min(len(kernel.insns), 8)):
            ins = kernel.insns[idx]
            if idx in replacements:
                break
            if idx > 0 and idx in label_idxs:
                break
            if (
                ins.base_op.upper() == "NOP"
                and ins.guard is None
                and (
                    ins.ctrl is None
                    or (ins.ctrl.wait_mask == 0 and ins.ctrl.read_bar is None and ins.ctrl.write_bar is None)
                )
            ):
                scavenged_slots.append(idx)
                if len(scavenged_slots) == len(prologue_insns):
                    break
            else:
                break

        # 2. If prologue has no NOPs, scan contiguous preheader NOPs immediately preceding first target load/loop header
        if len(scavenged_slots) < len(prologue_insns):
            first_target = min(s.insn_idx for s in sites)
            # Also check loop header containing first_target
            anchor_idx = first_target
            for lp in kernel.loops:
                if lp.start <= first_target < lp.end:
                    anchor_idx = min(anchor_idx, lp.start)
            pre_slots: list[int] = []
            for idx in range(anchor_idx - 1, -1, -1):
                ins = kernel.insns[idx]
                if idx in replacements or idx in label_idxs or ins.label_before:
                    break
                if (
                    ins.base_op.upper() == "NOP"
                    and ins.guard is None
                    and (
                        ins.ctrl is None
                        or (ins.ctrl.wait_mask == 0 and ins.ctrl.read_bar is None and ins.ctrl.write_bar is None)
                    )
                ):
                    pre_slots.append(idx)
                    if len(pre_slots) == len(prologue_insns):
                        break
                else:
                    break
            if len(pre_slots) == len(prologue_insns):
                pre_slots.reverse()
                scavenged_slots = pre_slots

        if len(scavenged_slots) == len(prologue_insns):
            for slot_idx, pline in zip(scavenged_slots, prologue_insns):
                s_indent, s_lbl, _ = split_inline_label(lines[insn_lines[slot_idx]])
                replacements[slot_idx] = [f"{s_indent}{s_lbl}{pline.lstrip()}" if s_lbl else pline]
            new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
            scav_note = " via in-place NOP scavenging (0 offset shift)"
        else:
            new_sass = rewrite_insn_lines(
                kernel.raw_text,
                replacements,
                insertions_before_label={0: prologue_insns},
            )
            scav_note = ""
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(sites),
            sass_text=new_sass,
            detail=(
                f"l2-policy:{self.mode} allocated UR{free_ur}:UR{free_ur + 1} "
                f"(UR{free_ur}=URZ, UR{free_ur + 1}=0x{desc_val:08x}) "
                f"and retargeted {len(sites)} load(s){scav_note}."
            ),
        )
