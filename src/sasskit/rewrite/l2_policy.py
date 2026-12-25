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

import math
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
    classify_desc_policy_hi_word,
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
_IMM_INT_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")
_ENL2_TARGET_WIDTHS = frozenset({"64", "128", "U64", "256"})
_WIDE_LOAD_WIDTHS = frozenset({"64", "128", "U64", "256"})
_TMA_POLICY_OPS = frozenset({"UTMALDG", "UTMASTG", "UTMAREDG"})
_L2_POLICY_OPS = frozenset({"LDG", "LDGSTS", "UTMALDG", "UTMASTG", "UTMAREDG"})
_EVICT_FIRST_DESC = DESC_POLICY_EVICT_FIRST
_SELECTIVE_STREAM_MODES = frozenset({"selective-stream", "selective-stream0", "selective-stream1"})
_LTC_MODES = frozenset({"ltc64b", "ltc128b"})
_VALID_MODES = frozenset(
    {"fix-enl2", "evict-first-wide", *_LTC_MODES, *_SELECTIVE_STREAM_MODES, *DESC_POLICY_BY_MODE.keys()}
)


def encode_fractional_policy_desc(base_desc: int, frac_spec: str | float | int) -> tuple[int, int]:
    """Encode a 4-bit PTX ``createpolicy.fractional`` nibble (``1..15``) into bits[23:20].

    Matches silicon-probed Blackwell PTX ``createpolicy.fractional`` encodings
    (``blackwell-isa/docs/DESC_UR_AND_E0M3_SILICON_2026-12-07.md``):
    - Integer/nibble form (``frac=13`` / ``frac=0xd`` / ``int`` in ``1..15``): exact 4-bit nibble.
    - Float fraction ``f`` in ``(0.0, 1.0]``: ``clamp(floor(16 * f) - 1, 1, 15)``
      (``0.125 -> 0x1``, ``0.25 -> 0x3``, ``0.50 -> 0x7``, ``0.75 -> 0xb``, ``1.0 -> 0xf``).
    """
    nibble: int
    if isinstance(frac_spec, int) and not isinstance(frac_spec, bool):
        nibble = frac_spec
    elif isinstance(frac_spec, float):
        if not (0.0 < frac_spec <= 1.0):
            raise ValueError(f"Fractional L2 policy must be in (0.0, 1.0], got {frac_spec!r}.")
        nibble = max(1, min(15, math.floor(16.0 * frac_spec) - 1))
    else:
        raw = str(frac_spec).strip().lower()
        if raw.startswith("frac="):
            raw_num = raw[len("frac=") :].strip()
            try:
                nibble = int(raw_num, 0)
            except ValueError as exc:
                raise ValueError(f"Invalid fractional nibble `{frac_spec}`.") from exc
        else:
            try:
                fval = float(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid fractional L2 policy `{frac_spec}`.") from exc
            if not (0.0 < fval <= 1.0):
                raise ValueError(f"Fractional L2 policy must be in (0.0, 1.0], got `{frac_spec}`.")
            nibble = max(1, min(15, math.floor(16.0 * fval) - 1))

    if not (1 <= nibble <= 15):
        raise ValueError(f"Fractional L2 policy nibble must be in 1..15, got {nibble}.")
    desc_val = (base_desc & 0xFF0FFFFF) | ((nibble & 0xF) << 20)
    return desc_val, nibble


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


def _known_policy_urs(kernel: KernelIR, desc_val: int, mode: str, *, exact_val_only: bool = False) -> set[int]:
    """Return even base ``UR{k}`` indices whose ODD high word ``UR{k+1}`` holds ``desc_val``/``mode``."""
    valid_policies, _swapped = analyze_desc_ur_policies(kernel)
    return {
        k_even
        for k_even, (pname, hi_word, _idx) in valid_policies.items()
        if hi_word == desc_val or (not exact_val_only and pname == mode and (hi_word & 0x00F00000) == (desc_val & 0x00F00000))
    }


def _pre_raw_guarded_indices(kernel: KernelIR) -> set[int]:
    """Indices inside the 16-insn pre-``__raw__`` window (same basic block)."""
    guarded: set[int] = set()
    for ins in kernel.insns:
        if ins.base_op.lower().startswith("__raw__") or "__raw__0x" in ins.raw_line.lower():
            r_blk = kernel.block_of(ins.idx)
            lo = max(0, ins.idx - 16)
            if r_blk is not None:
                lo = max(lo, r_blk.start)
            guarded.update(range(lo, ins.idx))
    return guarded


def _find_scavengeable_nops(
    kernel: KernelIR,
    first_target_idx: int,
    *,
    needed: int = 2,
    blocked_idxs: set[int] | None = None,
) -> list[int]:
    """Find ``needed`` safe contiguous NOPs in prologue or preheader before ``first_target_idx``."""
    blocked = blocked_idxs or set()
    label_idxs = set(kernel.labels.values())
    scavenged: list[int] = []

    # 1. Leading prologue NOPs
    for idx in range(0, min(len(kernel.insns), 8)):
        ins = kernel.insns[idx]
        if idx in blocked:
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
            scavenged.append(idx)
            if len(scavenged) == needed:
                return scavenged
        else:
            break

    # 2. Contiguous preheader NOPs immediately preceding first target load or enclosing loop header
    anchor_idx = first_target_idx
    for lp in kernel.loops:
        if lp.start <= first_target_idx < lp.end:
            anchor_idx = min(anchor_idx, lp.start)

    pre_slots: list[int] = []
    for idx in range(anchor_idx - 1, -1, -1):
        ins = kernel.insns[idx]
        if idx in blocked or idx in label_idxs or ins.label_before:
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
            if len(pre_slots) == needed:
                pre_slots.reverse()
                return pre_slots
        else:
            break
    return []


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
_ABS_HEX_TARGET_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_INSN_BYTES = 16


def _is_warpsync_collective(ins: SassInsn) -> bool:
    return ins.base_op.upper() == "WARPSYNC" and ins.has_modifier("COLLECTIVE")


def _scan_warpsync_targets(kernel: KernelIR) -> tuple[bool, list[tuple[int, int]]]:
    """Inspect ``WARPSYNC.COLLECTIVE`` targets for prologue offset-shift safety.

    Returns ``(all_adjustable, [(insn_idx, abs_hex_addr), ...])``:
    - Symbolic labels defined in ``kernel.labels`` auto-relocate via cubit.
    - Absolute 16B-aligned hex targets (``0xXXXX``) are returned for ``+delta_bytes`` relocation.
    - Missing, misaligned, signed/decimal, or unresolved labels fail closed ``(False, [])``.
    """
    numeric: list[tuple[int, int]] = []
    for ins in kernel.insns:
        if not _is_warpsync_collective(ins):
            continue
        if not ins.operands:
            return (False, [])
        tgt = ins.operands[-1].strip()
        if tgt in kernel.labels:
            continue
        if _ABS_HEX_TARGET_RE.match(tgt):
            addr = int(tgt, 16)
            if addr % _INSN_BYTES != 0:
                return (False, [])
            numeric.append((ins.idx, addr))
            continue
        return (False, [])
    return (True, numeric)


class L2PolicyPass:
    """Blackwell L2 policy pass supporting ``fix-enl2``, ``evict-first``, ``evict-normal``, ``evict-last``, ``evict-unchanged``, fractional hints, and TMA ops."""

    name: str = "l2-policy"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        mode: str = "evict-first",
        evict_first_desc: int | None = None,
        fraction: str | float | int | None = None,
        bridge: CubitBridge | None = None,
    ) -> None:
        raw_mode = mode.strip().lower().replace("_", "-")
        frac_token: str | float | int | None = fraction
        if ":" in raw_mode:
            base_mode, suffix = raw_mode.split(":", 1)
            base_mode = base_mode.strip()
            suffix = suffix.strip()
            if suffix and frac_token is None:
                frac_token = suffix
        else:
            base_mode = raw_mode

        if base_mode not in _VALID_MODES:
            valid_list = ", ".join(sorted(_VALID_MODES))
            raise ValueError(f"Unsupported l2-policy mode `{mode}`; expected one of: {valid_list}.")
        if (base_mode == "fix-enl2" or base_mode in _LTC_MODES) and frac_token is not None:
            raise ValueError(f"Fractional L2 policy is not applicable to `{base_mode}` mode.")

        self.mode = base_mode
        self.frac_nibble: int = 0xF
        if base_mode == "fix-enl2":
            self.supported_archs = frozenset({"sm_120", "sm_121a"})
            base_desc = _EVICT_FIRST_DESC
            self.wide_only = False
            self.selective_stream: int | None = None
        elif base_mode in _LTC_MODES:
            self.supported_archs = (
                frozenset({"sm_103a", "sm_100a"})
                if base_mode == "ltc64b"
                else frozenset({"sm_120", "sm_121a"})
            )
            base_desc = DESC_POLICY_EVICT_FIRST
            self.wide_only = False
            self.selective_stream = None
        elif base_mode == "evict-first-wide":
            self.supported_archs = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})
            base_desc = DESC_POLICY_EVICT_FIRST
            self.wide_only = True
            self.selective_stream = None
        elif base_mode in _SELECTIVE_STREAM_MODES:
            self.supported_archs = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})
            base_desc = DESC_POLICY_EVICT_FIRST
            self.wide_only = False
            self.selective_stream = 0 if base_mode == "selective-stream0" else 1
        else:
            self.supported_archs = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})
            base_desc = DESC_POLICY_BY_MODE[base_mode]
            self.wide_only = False
            self.selective_stream = None

        if evict_first_desc is not None:
            self.desc_val = int(evict_first_desc)
            self.frac_nibble = (self.desc_val >> 20) & 0xF
        elif frac_token is not None:
            self.desc_val, self.frac_nibble = encode_fractional_policy_desc(base_desc, frac_token)
        else:
            self.desc_val = base_desc
            self.frac_nibble = (self.desc_val >> 20) & 0xF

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

    def _is_eligible_policy_op(self, ins: SassInsn, *, has_tc: bool) -> bool:
        bop = ins.base_op.upper()
        if bop not in _L2_POLICY_OPS:
            return False
        if self.mode in ("evict-first", "evict-first-wide"):
            if bop in ("LDG", "LDGSTS"):
                if (
                    ins.has_modifier("EF")
                    or ins.has_modifier("EL")
                    or ins.has_modifier("CS")
                    or ins.has_modifier("LU")
                    or (has_tc and bop == "LDGSTS")
                ):
                    return False
                if self.wide_only and not any(ins.has_modifier(w) for w in _WIDE_LOAD_WIDTHS):
                    return False
        return True

    def _find_inplace_umov_policy_sites(
        self,
        kernel: KernelIR,
        *,
        has_tc: bool,
        pre_raw_guarded: set[int],
    ) -> tuple[list[Site], set[int]]:
        """Detect existing ``UMOV UR{k+1}, old_policy_imm`` feeding ``desc[UR{k}]`` for zero-shift in-place update."""
        if self.selective_stream is not None:
            return [], set()

        sites: list[Site] = []
        handled_consumers: set[int] = set()
        policy_label = self.mode.replace("-", "_")
        tail = kernel.tail

        for idx in range(tail):
            if idx in pre_raw_guarded:
                continue
            ins = kernel.insns[idx]
            if ins.base_op.upper() != "UMOV" or ins.guard is not None or len(ins.operands) != 2:
                continue
            dsts = ins.dst_ugprs()
            if len(dsts) != 1:
                continue
            hi_ur = dsts[0]
            if hi_ur % 2 != 1 or hi_ur < 1:
                continue
            k_even = hi_ur - 1

            imm_tok = ins.operands[1].strip()
            if not _IMM_INT_RE.match(imm_tok):
                continue
            try:
                old_val = int(imm_tok, 0)
            except ValueError:
                continue
            if classify_desc_policy_hi_word(old_val) is None:
                continue
            if old_val == self.desc_val:
                continue

            # Trace forward in the local def-use region until UR{k+1} or UR{k} is redefined:
            # ensure UR{k+1} is ONLY consumed as a desc[UR{k}] policy word by eligible ops!
            consumers: list[int] = []
            unsafe_use = False
            for j in range(idx + 1, tail):
                j_ins = kernel.insns[j]
                j_bop = j_ins.base_op.upper()
                desc_match = False
                for op in j_ins.operands:
                    m = _DESC_UR_RE.search(op)
                    if m and int(m.group(1)) == k_even:
                        desc_match = True
                        break
                if desc_match:
                    if not self._is_eligible_policy_op(j_ins, has_tc=has_tc):
                        unsafe_use = True
                        break
                    consumers.append(j)
                else:
                    # Direct non-desc read of UR{k+1} means it is used for non-policy computation
                    if hi_ur in j_ins.src_ugprs():
                        unsafe_use = True
                        break

                j_dst_u = j_ins.dst_ugprs()
                if hi_ur in j_dst_u or k_even in j_dst_u:
                    # Unconditional redefinition terminates this policy value's live span
                    if j_ins.guard is None:
                        break
                    # Predicated overwrite of hi_ur/k_even could merge values -> abort safely
                    unsafe_use = True
                    break

                if j_bop in ("EXIT", "RET", "TRAP"):
                    if j_ins.guard is None:
                        break

            if unsafe_use or not consumers:
                continue

            if not try_encode(self.bridge, f"UMOV UR{hi_ur}, 0x{self.desc_val:x}", kernel.arch):
                continue

            handled_consumers.update(consumers)
            sites.append(
                Site(
                    insn_idx=idx,
                    end_idx=idx + 1,
                    detail=(
                        f"Update in-place UMOV UR{hi_ur}, 0x{old_val:08x} -> 0x{self.desc_val:08x} "
                        f"(L2::{policy_label}, 0 offset shift, {len(consumers)} desc[UR{k_even}] consumer(s))."
                    ),
                    metadata={
                        "mode": self.mode,
                        "action": "update_umov_policy",
                        "umov_idx": idx,
                        "desc_ur": k_even,
                        "hi_ur": hi_ur,
                        "old_desc_val": old_val,
                        "desc_val": self.desc_val,
                        "consumer_idxs": consumers,
                    },
                )
            )

        return sites, handled_consumers

    def _analyze_policy_desc(self, kernel: KernelIR) -> list[Site]:
        if not kernel.insns:
            return []

        pre_raw_guarded = _pre_raw_guarded_indices(kernel)
        has_opaque_raw = "__raw__" in kernel.raw_text.lower()
        has_pc_sensitive = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in kernel.insns)
        has_tc = any(
            ins.base_op.upper() in ("HMMA", "QMMA", "OMMA", "IMMA", "DMMA")
            for ins in kernel.insns[: kernel.tail]
        )

        # Path 1: Zero-shift in-place update of existing UMOV UR{k+1}, policy_imm feeding desc[UR{k}]
        inplace_sites, handled_consumers = self._find_inplace_umov_policy_sites(
            kernel,
            has_tc=has_tc,
            pre_raw_guarded=pre_raw_guarded,
        )

        already_matching_urs = _known_policy_urs(
            kernel,
            self.desc_val,
            self.mode,
            exact_val_only=(self.frac_nibble != 0xF),
        )

        # Path 2: Allocate free UR pair + retarget existing desc[URn] or attach desc[URk] to TMA ops
        targets: list[tuple[int, int | None, str]] = []  # (idx, old_ur_or_none, action)
        if self.selective_stream is not None:
            if not has_tc:
                return inplace_sites
            s0, s1 = partition_ldgsts_streams(kernel, already_matching_urs=already_matching_urs)
            chosen_stream = s0 if self.selective_stream == 0 else s1
            targets = [(i, ur, "retarget_desc") for i, ur in chosen_stream if i not in handled_consumers]
        else:
            if kernel.loops:
                loop_idxs = {i for lp in kernel.loops for i in lp.body_insns}
                # Always include TMA ops (UTMALDG/UTMASTG/UTMAREDG) across the full kernel body too
                tma_idxs = {
                    i
                    for i in range(kernel.tail)
                    if kernel.insns[i].base_op.upper() in _TMA_POLICY_OPS
                }
                candidate_idxs = sorted(loop_idxs | tma_idxs)
            else:
                candidate_idxs = list(range(kernel.tail))

            for i in candidate_idxs:
                if i in handled_consumers or i in pre_raw_guarded:
                    continue
                ins = kernel.insns[i]
                if not self._is_eligible_policy_op(ins, has_tc=has_tc):
                    continue
                bop = ins.base_op.upper()
                desc_ur: int | None = None
                for op in ins.operands:
                    m = _DESC_UR_RE.search(op)
                    if m:
                        desc_ur = int(m.group(1))
                        break
                if desc_ur is not None:
                    if desc_ur in already_matching_urs:
                        continue
                    targets.append((i, desc_ur, "retarget_desc"))
                elif bop in _TMA_POLICY_OPS:
                    targets.append((i, None, "attach_desc"))

        if not targets:
            return inplace_sites

        free_ur = find_free_ur_pair(kernel, self.bridge, min_ur=4, max_ur=60)
        if free_ur is None:
            return inplace_sites

        # Verify little-endian 64-bit desc[UR] prologue UMOV pair encodes cleanly:
        #   UR{free_ur}   (even, bits[31:0])  = URZ (0x00000000)
        #   UR{free_ur+1} (odd,  bits[63:32]) = 0x12f00000 / 0x14f00000 / 0x16f00000 / 0x10f00000 (or fractional)
        if not (
            try_encode(self.bridge, f"UMOV UR{free_ur}, URZ", kernel.arch)
            and try_encode(self.bridge, f"UMOV UR{free_ur + 1}, 0x{self.desc_val:x}", kernel.arch)
        ):
            return inplace_sites

        policy_label = self.mode.replace("-", "_")
        path2_sites: list[Site] = []
        # Cache cubit.encode verification by normalized instruction shape
        shape_enc_cache: dict[tuple[bool, str, tuple[str, ...]], bool] = {}
        for idx, old_ur, action in targets:
            ins = kernel.insns[idx]
            if action == "attach_desc":
                new_ops = (*ins.operands, f"desc[UR{free_ur}]")
            else:
                new_ops = tuple(_DESC_UR_RE.sub(f"desc[UR{free_ur}]", op) for op in ins.operands)
            shape_key = (
                ins.guard is not None,
                ins.opcode_full,
                tuple(
                    "desc_imm"
                    if ("desc[" in op and "+" in op)
                    else ("desc" if "desc[" in op else ("R" if op.startswith("R") else op))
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
            detail = (
                f"Attach desc[UR{free_ur}] to {ins.opcode_full} insn[{idx}] "
                f"(L2::{policy_label} UR{free_ur}=URZ, UR{free_ur + 1}=0x{self.desc_val:08x})."
                if action == "attach_desc"
                else (
                    f"Retarget {ins.opcode_full} insn[{idx}] "
                    f"desc[UR{old_ur}] -> desc[UR{free_ur}] "
                    f"(L2::{policy_label} UR{free_ur}=URZ, UR{free_ur + 1}=0x{self.desc_val:08x})."
                )
            )
            path2_sites.append(
                Site(
                    insn_idx=idx,
                    end_idx=idx + 1,
                    detail=detail,
                    metadata={
                        "mode": self.mode,
                        "action": action,
                        "old_ur": old_ur,
                        "new_ur": free_ur,
                        "desc_val": self.desc_val,
                    },
                )
            )

        if not path2_sites:
            return inplace_sites

        # Check NOP scavenging BEFORE rejecting for has_pc_sensitive (or opaque __raw__ /
        # unresolvable WARPSYNC.COLLECTIVE targets): if 2 safe NOP slots can be scavenged,
        # offset shift == 0 and CALL/RET/BRX/WARPSYNC/__raw__ never move!
        ws_adjustable, _ws_numeric = _scan_warpsync_targets(kernel)
        blocked = {s.insn_idx for s in inplace_sites} | {s.insn_idx for s in path2_sites} | pre_raw_guarded
        first_target = min(s.insn_idx for s in path2_sites)
        scav_slots = _find_scavengeable_nops(kernel, first_target, needed=2, blocked_idxs=blocked)
        if (has_pc_sensitive or has_opaque_raw or not ws_adjustable) and len(scav_slots) < 2:
            return inplace_sites

        return [*inplace_sites, *path2_sites]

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
            detail=f"l2-policy:{self.mode} rewrote {len(replacements)} LDG site(s) ({', '.join(strategies)}).",
        )

    def _apply_policy_desc(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        desc_val = int(sites[0].metadata.get("desc_val", self.desc_val))

        inplace_sites = [s for s in sites if s.metadata.get("action") == "update_umov_policy"]
        desc_sites = [s for s in sites if s.metadata.get("action") != "update_umov_policy"]

        replacements: dict[int, list[str]] = {}

        # 1. Apply zero-shift in-place UMOV policy high-word updates
        for s in inplace_sites:
            ins = kernel.insns[s.insn_idx]
            hi_ur = int(s.metadata["hi_ur"])
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            replacements[s.insn_idx] = [
                format_insn_line(
                    ins.ctrl,
                    ins.guard,
                    ins.opcode_full,
                    (f"UR{hi_ur}", f"0x{desc_val:x}"),
                    indent=indent,
                    inline_label=inline_lbl,
                )
            ]

        if not desc_sites:
            new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=len(sites),
                sites_applied=len(inplace_sites),
                sass_text=new_sass,
                detail=(
                    f"l2-policy:{self.mode} updated {len(inplace_sites)} UMOV policy hi-word(s) "
                    f"in-place to 0x{desc_val:08x} (0 offset shift)."
                ),
            )

        free_ur = int(desc_sites[0].metadata["new_ur"])
        is_frozen = any(ins.is_frozen for ins in kernel.insns)
        first_indent, _, _ = split_inline_label(lines[insn_lines[0]])
        if not first_indent:
            first_indent = "    "

        # 64-bit little-endian Blackwell desc[URk] layout (Notes #008, #021):
        #   UR{free_ur}   (even, bits[31:0])  = URZ (0x00000000)
        #   UR{free_ur+1} (odd,  bits[63:32]) = 0x12f00000 / 0x14f00000 / 0x16f00000 / 0x10f00000 (or fractional)
        if is_frozen:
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

        for s in desc_sites:
            ins = kernel.insns[s.insn_idx]
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            if s.metadata.get("action") == "attach_desc":
                new_ops = (*ins.operands, f"desc[UR{free_ur}]")
            else:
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
        pre_raw_guarded = _pre_raw_guarded_indices(kernel)
        blocked = set(replacements.keys()) | pre_raw_guarded
        first_target = min(s.insn_idx for s in desc_sites)
        scavenged_slots = _find_scavengeable_nops(
            kernel,
            first_target,
            needed=len(prologue_insns),
            blocked_idxs=blocked,
        )

        ws_reloc_note = ""
        if len(scavenged_slots) == len(prologue_insns):
            for slot_idx, pline in zip(scavenged_slots, prologue_insns):
                s_indent, s_lbl, _ = split_inline_label(lines[insn_lines[slot_idx]])
                replacements[slot_idx] = [f"{s_indent}{s_lbl}: {pline.lstrip()}" if s_lbl else pline]
            new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
            scav_note = " via in-place NOP scavenging (0 offset shift)"
        else:
            ws_adjustable, ws_numeric = _scan_warpsync_targets(kernel)
            if not ws_adjustable:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="l2-policy fail-closed: unresolvable WARPSYNC.COLLECTIVE target prevents prologue insertion.",
                )
            delta_bytes = len(prologue_insns) * _INSN_BYTES
            for ws_idx, old_addr in ws_numeric:
                ws_ins = kernel.insns[ws_idx]
                w_indent, w_lbl, _ = split_inline_label(lines[insn_lines[ws_idx]])
                new_ops = (*ws_ins.operands[:-1], f"0x{old_addr + delta_bytes:x}")
                replacements[ws_idx] = [
                    format_insn_line(
                        ws_ins.ctrl,
                        ws_ins.guard,
                        ws_ins.opcode_full,
                        new_ops,
                        indent=w_indent,
                        inline_label=w_lbl,
                    )
                ]
            if ws_numeric:
                ws_reloc_note = (
                    f" and relocated {len(ws_numeric)} numeric WARPSYNC.COLLECTIVE target(s) (+0x{delta_bytes:x})"
                )
            new_sass = rewrite_insn_lines(
                kernel.raw_text,
                replacements,
                insertions_before_label={0: prologue_insns},
            )
            scav_note = ""

        inplace_note = (
            f" and updated {len(inplace_sites)} UMOV policy hi-word(s) in-place"
            if inplace_sites
            else ""
        )
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(sites),
            sass_text=new_sass,
            detail=(
                f"l2-policy:{self.mode} allocated UR{free_ur}:UR{free_ur + 1} "
                f"(UR{free_ur}=URZ, UR{free_ur + 1}=0x{desc_val:08x}) "
                f"and retargeted {len(desc_sites)} load(s){inplace_note}{ws_reloc_note}{scav_note}."
            ),
        )
