"""Deterministic SASS->SASS rewrite pipeline with Gate 0 + Gate 1 atomic rollback.

Every rewrite pass implements :class:`RewritePass`. :class:`RewritePipeline` runs passes
sequentially and after EVERY pass that mutates SASS enforces:

1. **Gate 0 (Assemble & Silicon Guards):** re-parse and re-assemble via ``cubit``
   (``asm_template`` when ``template_bytes`` is supplied, else ``asm_standalone``),
   strictly keeping ``allow_stale_metadata=False`` fail-closed and enabling
   ``allow_regcount_change=True`` ONLY for ``reg-rescue``.
2. **Gate 1 (Formal Legality Oracle):** ``cubit.legality_report(flow=True)`` and
   ``cubit.legality_diff(seed_report, cand_report)`` + OPEX / reuse-flag checks.

If either gate fails, the pipeline **atomically rolls back** to the exact pre-pass SASS,
records ``rolled_back=True`` with a concrete ``rollback_reason``, and continues cleanly.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import (
    ControlWord,
    KernelIR,
    SassInsn,
    _CTRL_RE,
    _INLINE_LABEL_RE,
    _LABEL_ONLY_RE,
    _strip_comment,
    parse_frozen_sass,
)

_UR_ANY_RE = re.compile(r"\bUR(\d+)\b")
_DESC_UR_ANY_RE = re.compile(r"desc\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_REGCOUNT_LINE_RE = re.compile(r"^(\s*\.regcount\s+)(?:0x[0-9a-fA-F]+|\d+)(.*)$")
_ENTRY_LINE_RE = re.compile(r"^\s*\.(?:entry|func)\s+")


# ---------------------------------------------------------------------------
# Core Rewrite Data Types & Protocol
# ---------------------------------------------------------------------------


@dataclass
class Site:
    """Candidate rewrite site identified by ``RewritePass.analyze``."""

    insn_idx: int
    end_idx: int
    detail: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RewriteResult:
    """Outcome of applying a single :class:`RewritePass`."""

    pass_name: str
    applied: bool
    sites_found: int
    sites_applied: int
    sass_text: str
    rolled_back: bool = False
    rollback_reason: str = ""
    detail: str = ""


@dataclass
class PipelineResult:
    """Aggregate result of running a sequence of passes through :class:`RewritePipeline`."""

    original_sass: str
    final_sass: str
    final_cubin: bytes | None
    pass_results: list[RewriteResult]
    arch: str
    kernel_name: str


@runtime_checkable
class RewritePass(Protocol):
    """Protocol implemented by all deterministic SASS->SASS rewrite passes."""

    name: str
    supported_archs: frozenset[str]

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        ...

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        ...


# ---------------------------------------------------------------------------
# Shared Surgical SASS Line & Register Helpers
# ---------------------------------------------------------------------------


def locate_insn_lines(raw_text: str) -> list[int]:
    """Return a list mapping ``SassInsn.idx`` -> 0-based line index in ``raw_text``."""
    lines = raw_text.splitlines()
    insn_lines: list[int] = []
    in_kernel = False

    for lineno, raw_line in enumerate(lines):
        stripped_raw = raw_line.strip()
        if stripped_raw.startswith(";; era="):
            continue
        clean = _strip_comment(raw_line).strip()
        if not clean:
            continue
        if clean.startswith((".target ", ".version ", ".address_size ")):
            continue
        if clean.startswith((".entry ", ".func ")):
            in_kernel = True
            continue
        if clean in (".endentry", ".endfunc") or clean.startswith((".endentry ", ".endfunc ")):
            in_kernel = False
            continue
        if not in_kernel:
            if _CTRL_RE.match(clean) or _LABEL_ONLY_RE.match(clean) or clean.endswith(";"):
                in_kernel = True
            else:
                continue

        if _LABEL_ONLY_RE.match(clean):
            continue

        body = clean
        if not clean.startswith("["):
            m_inline = _INLINE_LABEL_RE.match(clean)
            if m_inline:
                body = m_inline.group(2).strip()
                if not body:
                    continue

        if body.startswith("."):
            continue

        insn_lines.append(lineno)

    return insn_lines


def split_inline_label(raw_line: str) -> tuple[str, str | None, str]:
    """Split ``raw_line`` into ``(leading_indent, inline_label_or_none, body)``."""
    indent_len = len(raw_line) - len(raw_line.lstrip(" \t"))
    indent = raw_line[:indent_len]
    rest = raw_line[indent_len:]
    if not rest.startswith("["):
        m = _INLINE_LABEL_RE.match(rest)
        if m:
            return indent, m.group(1), m.group(2).strip()
    return indent, None, rest.strip()


def format_insn_body(
    guard: str | None,
    opcode_full: str,
    operands: Sequence[str],
    *,
    with_semicolon: bool = False,
) -> str:
    """Format an instruction body without control word (suitable for ``cubit.encode``)."""
    parts: list[str] = []
    if guard:
        parts.append(guard)
    parts.append(opcode_full)
    if operands:
        body = f"{' '.join(parts)} {', '.join(operands)}"
    else:
        body = " ".join(parts)
    return f"{body} ;" if with_semicolon else body


def format_insn_line(
    ctrl: ControlWord | None,
    guard: str | None,
    opcode_full: str,
    operands: Sequence[str],
    *,
    indent: str = "    ",
    inline_label: str | None = None,
) -> str:
    """Format a full SASS instruction line (preserving frozen control word & optional label)."""
    body = format_insn_body(guard, opcode_full, operands, with_semicolon=True)
    prefix = f"{inline_label}: " if inline_label else ""
    if ctrl is not None:
        return f"{indent}{prefix}{ctrl.format()} {body}"
    return f"{indent}{prefix}{body}"


def replace_insn_ctrl(raw_line: str, new_ctrl: ControlWord) -> str:
    """Replace the ``[B......:R.:W.:.:S..]`` control word in ``raw_line`` in place."""
    indent, lbl, body = split_inline_label(raw_line)
    m = _CTRL_RE.match(body)
    prefix = f"{lbl}: " if lbl else ""
    if m:
        return f"{indent}{prefix}{new_ctrl.format()} {m.group(6)}"
    return f"{indent}{prefix}{new_ctrl.format()} {body}"


def rewrite_insn_lines(
    raw_text: str,
    replacements: dict[int, list[str]] | None = None,
    *,
    insertions_before_label: dict[int, list[str]] | None = None,
    insertions_after_label: dict[int, list[str]] | None = None,
) -> str:
    """Surgically apply per-instruction replacements and pre/post-label insertions.

    - ``replacements[idx]`` replaces instruction ``idx``'s line with 0, 1, or N lines.
      If ``replacements[idx] == []`` (delete) and the original line carried an inline
      label, that label is preserved on its own line so branch targets stay valid.
    - ``insertions_before_label[idx]`` inserts lines BEFORE any labels attached to
      instruction ``idx`` (ideal for loop preheaders and kernel prologues so back-edges
      jumping to ``L_loop:`` do not re-execute hoisted setup instructions).
    - ``insertions_after_label[idx]`` inserts lines AFTER any labels attached to
      instruction ``idx`` (ideal for rematerialization right before a use inside a block).
    """
    replacements = replacements or {}
    insertions_before_label = insertions_before_label or {}
    insertions_after_label = insertions_after_label or {}

    lines = raw_text.splitlines()
    had_trailing_nl = raw_text.endswith("\n")
    insn_lines = locate_insn_lines(raw_text)

    # Map insn idx -> exact line index, plus find standalone label block start for before-label inserts
    line_to_insn: dict[int, int] = {lineno: idx for idx, lineno in enumerate(insn_lines)}

    before_line_inserts: dict[int, list[str]] = {}
    split_inline_for_prelabel: set[int] = set()
    for idx, ins_list in insertions_before_label.items():
        if not ins_list or idx < 0 or idx >= len(insn_lines):
            continue
        target_lineno = insn_lines[idx]
        # Walk upwards over contiguous standalone label lines directly preceding target_lineno
        anchor = target_lineno
        k = target_lineno - 1
        while k >= 0:
            c = _strip_comment(lines[k]).strip()
            if _LABEL_ONLY_RE.match(c):
                anchor = k
                k -= 1
            elif not c:
                k -= 1
            else:
                break
        before_line_inserts.setdefault(anchor, []).extend(ins_list)
        if anchor == target_lineno:
            _, lbl, _ = split_inline_label(lines[target_lineno])
            if lbl is not None:
                split_inline_for_prelabel.add(target_lineno)

    out_lines: list[str] = []
    for lineno, line in enumerate(lines):
        if lineno in before_line_inserts:
            out_lines.extend(before_line_inserts[lineno])

        if lineno not in line_to_insn:
            out_lines.append(line)
            continue

        idx = line_to_insn[lineno]
        indent, inline_lbl, body = split_inline_label(line)

        after_lbl_list = insertions_after_label.get(idx)
        if after_lbl_list:
            if inline_lbl is not None:
                out_lines.append(f"{inline_lbl}:")
                inline_lbl = None
                line = f"{indent}{body}"
            out_lines.extend(after_lbl_list)

        if lineno in split_inline_for_prelabel and inline_lbl is not None:
            out_lines.append(f"{inline_lbl}:")
            inline_lbl = None
            line = f"{indent}{body}"

        if idx in replacements:
            rep = replacements[idx]
            if not rep:
                if inline_lbl is not None:
                    out_lines.append(f"{inline_lbl}:")
            else:
                if inline_lbl is not None and not rep[0].lstrip().startswith(f"{inline_lbl}:"):
                    out_lines.append(f"{inline_lbl}:")
                out_lines.extend(rep)
        else:
            out_lines.append(line)

    result = "\n".join(out_lines)
    if had_trailing_nl:
        result += "\n"
    return result


_SCAVENGE_ANCHOR_OPS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "TRAP",
    "BAR", "BSSY", "BSYNC", "WARPSYNC", "DEPBAR", "MEMBAR", "FENCE", "SYNCS",
    "NANOSLEEP", "CS2R", "S2R", "LDCU", "SETMAXREG", "USETMAXREG",
})
_CTRL_INLINE_RE = re.compile(r"\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d{1,2})\]")


def scavenge_nops_before_insn(
    raw_text: str,
    kernel: KernelIR,
    target_idx: int,
    new_lines: Sequence[str],
) -> str | None:
    """In-place NOP slot scavenging: overwrite safe preheader/prologue NOPs with ZERO offset shift.

    Scans backwards inside the contiguous basic block immediately preceding ``target_idx``
    (or forward from index 0 when ``target_idx == 0``) for unguarded, unlabelled,
    non-barrier ``NOP`` slots. Preserves at least the original NOP's stall count (enforcing
    ``Y=0`` for ``S >= 12``) so upstream timing floors never shrink.
    """
    needed = len(new_lines)
    if needed == 0:
        return raw_text

    insns = kernel.insns
    if target_idx < 0 or target_idx >= len(insns):
        return None

    cand_slots: list[int] = []
    if target_idx == 0:
        for idx in range(0, min(len(insns), needed + 8)):
            ins = insns[idx]
            if idx > 0 and ins.label_before:
                break
            if ins.base_op.upper() in _SCAVENGE_ANCHOR_OPS:
                break
            ctrl = ins.ctrl
            if (
                ins.base_op.upper() == "NOP"
                and ins.guard is None
                and (ctrl is None or (ctrl.wait_mask == 0 and ctrl.read_bar is None and ctrl.write_bar is None))
                and (idx == 0 or not ins.label_before)
            ):
                cand_slots.append(idx)
                if len(cand_slots) >= needed:
                    break
            else:
                break
    else:
        for idx in range(target_idx - 1, -1, -1):
            ins = insns[idx]
            ctrl = ins.ctrl
            if (
                ins.base_op.upper() == "NOP"
                and not ins.label_before
                and ins.guard is None
                and (ctrl is None or (ctrl.wait_mask == 0 and ctrl.read_bar is None and ctrl.write_bar is None))
            ):
                cand_slots.append(idx)
                if len(cand_slots) >= needed:
                    break
            else:
                break
        cand_slots.reverse()

    if len(cand_slots) < needed:
        return None

    lines = raw_text.splitlines()
    had_nl = raw_text.endswith("\n")
    insn_lines = locate_insn_lines(raw_text)
    if len(insn_lines) < len(insns):
        return None

    for slot_idx, replacement in zip(cand_slots[:needed], new_lines):
        orig_ins = insns[slot_idx]
        lno = insn_lines[slot_idx]
        orig_ln = lines[lno]
        indent, inline_lbl, _ = split_inline_label(orig_ln)
        lbl_pref = f"{inline_lbl}:  " if inline_lbl else ""
        rep_s = replacement.strip()
        orig_stall = orig_ins.ctrl.stall if orig_ins.ctrl is not None else 1
        m_rep = _CTRL_INLINE_RE.search(rep_s)
        if m_rep and orig_stall > int(m_rep.group(5)):
            b_m, rb, wb, y_ch, _st = m_rep.groups()
            new_st = max(1, min(15, orig_stall))
            eff_y = "-" if new_st >= 12 else y_ch
            bumped = f"[B{b_m}:R{rb}:W{wb}:{eff_y}:S{new_st:02d}]"
            rep_s = rep_s[: m_rep.start()] + bumped + rep_s[m_rep.end() :]
        lines[lno] = f"{indent}{lbl_pref}{rep_s}"

    return "\n".join(lines) + ("\n" if had_nl else "")


def scavenge_or_insert_before_insn(
    raw_text: str,
    kernel: KernelIR,
    target_idx: int,
    new_lines: Sequence[str],
    *,
    allow_insert: bool = True,
) -> tuple[str | None, bool]:
    """Try in-place NOP scavenging first (0 offset shift); optionally fall back to pre-label insertion."""
    scavenged = scavenge_nops_before_insn(raw_text, kernel, target_idx, new_lines)
    if scavenged is not None:
        return scavenged, True
    if not allow_insert:
        return None, False
    return (
        rewrite_insn_lines(raw_text, insertions_before_label={target_idx: list(new_lines)}),
        False,
    )


def used_ugprs_in_kernel(
    kernel: KernelIR,
    bridge: CubitBridge | None = None,
) -> set[int]:
    """Collect every uniform register index touched anywhere in ``kernel``.

    Conservatively accounts for 64-bit / 128-bit ``UR`` pairs (e.g. ``desc[URn]``,
    ``LDCU.64``, ``LDCU.128``, ``FFMA2_R_R_UR_R``) and merges ``cubit.reg_liveness``
    uniform sets when available.
    """
    used: set[int] = set()
    for ins in kernel.insns:
        used.update(ins.dst_ugprs())
        used.update(ins.src_ugprs())
        # Conservative expansion for wide/descriptor uniform pairs (covers all 21/21 cr19 UDP ops + desc)
        op_up = ins.base_op.upper()
        is_uniform_wide_op = op_up in (
            "LDCU", "ULDC", "UMOV", "ULDG", "UIMAD", "UIADD3", "USEL", "UISETP", "UIMNMX",
        )
        for op in ins.operands:
            for m in _DESC_UR_ANY_RE.finditer(op):
                u = int(m.group(1))
                used.update({u, u + 1})
            for m in _UR_ANY_RE.finditer(op):
                u = int(m.group(1))
                if u < 255:
                    used.add(u)
                    if op_up in ("FFMA2", "FMUL2", "FADD2"):
                        used.add(u + 1)
                    elif is_uniform_wide_op:
                        if any(ins.has_modifier(md) for md in ("64", "U64", "S64", "F64", "WIDE")):
                            used.add(u + 1)
                        elif ins.has_modifier("128"):
                            used.update({u + 1, u + 2, u + 3})
                        elif ins.has_modifier("256"):
                            used.update(range(u, u + 8))

    # For very large kernels (> 3000 insns, e.g. 25k-insn _topk_topp_kernel), the conservative
    # syntactic scan above is already exact over all UR operands and avoids ~5s per call of
    # PyO3 reg_liveness dict marshaling.
    if (
        len(kernel.insns) <= 3000
        and bridge is not None
        and bridge.has_func("reg_liveness")
        and kernel.raw_text
    ):
        try:
            reps = bridge.reg_liveness(kernel.raw_text, arch=kernel.arch)
            for rep in reps:
                if rep.get("name") == kernel.name or len(reps) == 1:
                    for row in rep.get("ins", ()):
                        for key in ("udefs", "uuses", "ulive_in", "ulive_out"):
                            for u in row.get(key, ()):
                                used.add(int(u))
                    break
        except Exception:
            pass

    return used


def is_unconditional_insn(ins: SassInsn) -> bool:
    """True iff ``ins`` executes unconditionally for all active warp lanes."""
    if ins.guard is None:
        return True
    gp = ins.guard_pred()
    return gp is not None and gp[0] in ("PT", "UPT") and not gp[1]


def _direct_gpr_num(tok: str) -> int | None:
    s = tok.strip()
    if s.startswith(("[", "desc[", "c[", "tmem[")):
        return None
    s = s.lstrip("+-|!~")
    m = re.match(r"^R(\d+)\b", s)
    if not m:
        return None
    r = int(m.group(1))
    return r if r < 255 else None


def insn_reads_gprs_full(ins: SassInsn) -> set[int]:
    """Conservative GPR read set expanding 64b/128b/IMAD.WIDE/MMA source spans."""
    regs = {r for r in ins.src_gprs() if 0 <= r < 255}
    op_up = ins.base_op.upper()

    for op in ins.operands:
        for m in re.finditer(r"\bR(\d+)\.64\b", op):
            r0 = int(m.group(1))
            if r0 < 255:
                regs.add(r0)
            if r0 + 1 < 255:
                regs.add(r0 + 1)

    # IMAD.WIDE Rd, [P,] Ra, Rb, Rc -> Rc is a 64-bit accumulator pair (Rc, Rc+1)
    if op_up == "IMAD" and ins.has_modifier("WIDE"):
        c_idx = (
            4
            if (len(ins.operands) >= 5 and ins.operands[1].strip().lstrip("!").startswith(("P", "UP")))
            else 3
        )
        if c_idx < len(ins.operands):
            rc = _direct_gpr_num(ins.operands[c_idx])
            if rc is not None:
                regs.add(rc)
                if rc + 1 < 255:
                    regs.add(rc + 1)

    # 64-bit / FP64 source pairs (IADD.64, MOV.64, SEL.64, DFMA, DADD, DMUL, etc.)
    is_64_src = (
        op_up in ("IADD", "MOV", "SEL", "DFMA", "DADD", "DMUL", "DMNMX", "DSETP", "SHF")
        and (
            ins.has_modifier("64")
            or ins.has_modifier("F64")
            or ins.has_modifier("U64")
            or ins.has_modifier("S64")
            or op_up in ("DFMA", "DADD", "DMUL", "DMNMX", "DSETP")
        )
    )
    if is_64_src:
        src_start = 0 if op_up == "DSETP" else 1
        for op in ins.operands[src_start:]:
            r0 = _direct_gpr_num(op)
            if r0 is not None:
                regs.add(r0)
                if r0 + 1 < 255:
                    regs.add(r0 + 1)

    # Wide stores / atomics / MMA fragments
    if op_up in ("STG", "STS", "STL", "ST", "ATOM", "ATOMG", "ATOMS", "RED", "REDG"):
        width = 4 if ins.has_modifier("128") else (2 if ins.has_modifier("64") else 1)
        if width > 1:
            for op in ins.operands[1:]:
                r0 = _direct_gpr_num(op)
                if r0 is not None:
                    for off in range(width):
                        if r0 + off < 255:
                            regs.add(r0 + off)
    elif op_up in ("HMMA", "QMMA", "IMMA", "DMMA", "OMMA"):
        for op in ins.operands[1:]:
            r0 = _direct_gpr_num(op)
            if r0 is not None:
                for off in range(4):
                    if r0 + off < 255:
                        regs.add(r0 + off)

    return regs


def insn_writes_gprs_full(ins: SassInsn) -> set[int]:
    """Conservative GPR write set (expanding wide/vector destination spans)."""
    return {r for r in ins.dst_gprs() if 0 <= r < 255}


@dataclass(frozen=True)
class SoundRegLiveness:
    """Predicated-write-safe, guarded-EXIT-safe CFG backward liveness for GPRs and UGPRs."""

    succ: tuple[tuple[int, ...], ...]
    uses: tuple[frozenset[int], ...]
    defs: tuple[frozenset[int], ...]
    uuses: tuple[frozenset[int], ...]
    udefs: tuple[frozenset[int], ...]
    live_in: tuple[int, ...]
    live_out: tuple[int, ...]
    ulive_in: tuple[int, ...]
    ulive_out: tuple[int, ...]

    def entry_live_in_gprs(self) -> set[int]:
        if not self.live_in:
            return set()
        m = self.live_in[0]
        return {r for r in range(255) if (m >> r) & 1}

    def entry_live_in_ugprs(self) -> set[int]:
        if not self.ulive_in:
            return set()
        m = self.ulive_in[0]
        return {u for u in range(255) if (m >> u) & 1}


def _regs_to_mask(regs: set[int] | frozenset[int]) -> int:
    m = 0
    for r in regs:
        if 0 <= r < 255:
            m |= 1 << r
    return m


def compute_sound_reg_liveness(
    kernel: KernelIR,
    bridge: CubitBridge | None = None,
) -> SoundRegLiveness:
    """Compute CFG backward GPR & UGPR liveness where predicated writes NEVER kill.

    - Unconditional ``EXIT``/``RET``/``TRAP`` terminate execution (no fallthrough).
    - Guarded ``@P EXIT``/``@P RET``/``@P TRAP`` fall through to ``i + 1``.
    - Predicated writes (``@P MOV Rn, ...`` or ``@!PT ...``) NEVER kill ``Rn``/``URn``
      because false-predicate lanes retain the pre-existing register value.
    - When ``cubit.reg_liveness`` is available (for kernels <= 6000 insns), merges its
      exact ISA-decoded ``succ``/``uses``/``defs``/``uuses``/``udefs`` with conservative
      wide-span expansions.
    """
    insns = kernel.insns
    n = len(insns)
    if n == 0:
        return SoundRegLiveness((), (), (), (), (), (), (), (), ())

    cubit_rows: list[dict[str, Any]] | None = None
    if (
        n <= 6000
        and bridge is not None
        and bridge.has_func("reg_liveness")
        and kernel.raw_text
    ):
        try:
            reps = bridge.reg_liveness(kernel.raw_text, arch=kernel.arch)
            for rep in reps:
                if rep.get("name") == kernel.name or len(reps) == 1:
                    rows = rep.get("ins", ())
                    if len(rows) == n:
                        cubit_rows = list(rows)
                    break
        except Exception:
            cubit_rows = None

    label_pos: dict[str, int] = {}
    for i, ins in enumerate(insns):
        for lbl in ins.label_before:
            label_pos[lbl] = i
    all_label_targets = sorted(set(label_pos.values()))

    succ_list: list[tuple[int, ...]] = []
    uses_list: list[frozenset[int]] = []
    defs_list: list[frozenset[int]] = []
    uuses_list: list[frozenset[int]] = []
    udefs_list: list[frozenset[int]] = []

    uses_b = [0] * n
    kill_b = [0] * n
    uuses_b = [0] * n
    ukill_b = [0] * n

    for i, ins in enumerate(insns):
        uncond = is_unconditional_insn(ins)
        r_use = insn_reads_gprs_full(ins)
        r_def = insn_writes_gprs_full(ins)
        u_use = {u for u in ins.src_ugprs() if 0 <= u < 255}
        u_def = {u for u in ins.dst_ugprs() if 0 <= u < 255}

        if cubit_rows is not None:
            row = cubit_rows[i]
            for r in row.get("uses", ()):
                rv = int(r)
                if 0 <= rv < 255:
                    r_use.add(rv)
            for r in row.get("defs", ()):
                rv = int(r)
                if 0 <= rv < 255:
                    r_def.add(rv)
            for u in row.get("uuses", ()):
                uv = int(u)
                if 0 <= uv < 255:
                    u_use.add(uv)
            for u in row.get("udefs", ()):
                uv = int(u)
                if 0 <= uv < 255:
                    u_def.add(uv)
            raw_succ = tuple(int(s) for s in row.get("succ", ()) if 0 <= int(s) < n)
            # Ensure guarded EXIT/RET/TRAP always includes fallthrough i+1
            if not uncond and ins.base_op.upper() in ("EXIT", "RET", "TRAP") and i + 1 < n and (i + 1) not in raw_succ:
                raw_succ = (*raw_succ, i + 1)
            succ_list.append(raw_succ)
        else:
            op = ins.base_op.upper()
            if op in ("EXIT", "RET", "TRAP"):
                s_tup: tuple[int, ...] = () if uncond else ((i + 1,) if i + 1 < n else ())
            elif op in ("BRA", "JMP"):
                tgt = ins.branch_target_label()
                s_acc: list[int] = []
                if tgt and tgt in label_pos:
                    s_acc.append(label_pos[tgt])
                if (not uncond or ins.is_conditional_branch()) and i + 1 < n:
                    if (i + 1) not in s_acc:
                        s_acc.append(i + 1)
                s_tup = tuple(s_acc)
            elif op in ("BRX", "BRXU", "JMX", "JMXU"):
                s_set = set(all_label_targets)
                if i + 1 < n:
                    s_set.add(i + 1)
                s_tup = tuple(sorted(s_set))
            else:
                s_tup = (i + 1,) if i + 1 < n else ()
            succ_list.append(s_tup)

        uses_fs = frozenset(r_use)
        defs_fs = frozenset(r_def)
        uuses_fs = frozenset(u_use)
        udefs_fs = frozenset(u_def)
        uses_list.append(uses_fs)
        defs_list.append(defs_fs)
        uuses_list.append(uuses_fs)
        udefs_list.append(udefs_fs)

        uses_b[i] = _regs_to_mask(uses_fs)
        kill_b[i] = _regs_to_mask(defs_fs) if uncond else 0
        uuses_b[i] = _regs_to_mask(uuses_fs)
        ukill_b[i] = _regs_to_mask(udefs_fs) if uncond else 0

    live_in = [0] * n
    live_out = [0] * n
    ulive_in = [0] * n
    ulive_out = [0] * n

    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            out_r = 0
            out_u = 0
            for s in succ_list[i]:
                out_r |= live_in[s]
                out_u |= ulive_in[s]
            in_r = uses_b[i] | (out_r & ~kill_b[i])
            in_u = uuses_b[i] | (out_u & ~ukill_b[i])
            if out_r != live_out[i] or in_r != live_in[i] or out_u != ulive_out[i] or in_u != ulive_in[i]:
                live_out[i] = out_r
                live_in[i] = in_r
                ulive_out[i] = out_u
                ulive_in[i] = in_u
                changed = True

    return SoundRegLiveness(
        succ=tuple(succ_list),
        uses=tuple(uses_list),
        defs=tuple(defs_list),
        uuses=tuple(uuses_list),
        udefs=tuple(udefs_list),
        live_in=tuple(live_in),
        live_out=tuple(live_out),
        ulive_in=tuple(ulive_in),
        ulive_out=tuple(ulive_out),
    )


def diff_entry_liveness(
    pre: SoundRegLiveness,
    cand: SoundRegLiveness,
) -> tuple[list[int], list[int]]:
    """Return ``(new_entry_gprs, new_entry_ugprs)`` newly live-in (uninitialized) at entry."""
    new_r = sorted(cand.entry_live_in_gprs() - pre.entry_live_in_gprs())
    new_u = sorted(cand.entry_live_in_ugprs() - pre.entry_live_in_ugprs())
    return new_r, new_u


def find_free_ur_pair(
    kernel: KernelIR,
    bridge: CubitBridge | None = None,
    *,
    min_ur: int = 4,
    max_ur: int = 60,
    exclude: set[int] | None = None,
    prefer_quad: int | None = None,
) -> int | None:
    """Find an unused even-aligned uniform register pair ``URk:URk+1`` in ``[min_ur, max_ur]``.

    When ``prefer_quad`` (``UR >> 2``) is given, prefers a free even pair inside that
    128-bit aligned URF quad ``UR[4*q : 4*q+3]`` before scanning other quads (Note #024).
    """
    used = used_ugprs_in_kernel(kernel, bridge)
    if exclude:
        used |= exclude
    start = min_ur if min_ur % 2 == 0 else min_ur + 1
    if prefer_quad is not None and prefer_quad >= 0:
        q_base = prefer_quad * 4
        for k in (q_base, q_base + 2):
            if start <= k <= max_ur and k not in used and (k + 1) not in used and (k + 1) < 63:
                return k
    for k in range(start, max_ur + 1, 2):
        if k not in used and (k + 1) not in used and (k + 1) < 63:
            return k
    return None


def find_free_ur_quad(
    kernel: KernelIR,
    bridge: CubitBridge | None = None,
    *,
    min_ur: int = 4,
    max_ur: int = 56,
    exclude: set[int] | None = None,
) -> int | None:
    """Find an unused 128-bit aligned URF quad ``UR[4k:4k+3]`` in ``[min_ur, max_ur]`` (#024)."""
    used = used_ugprs_in_kernel(kernel, bridge)
    if exclude:
        used |= exclude
    start = ((min_ur + 3) // 4) * 4
    for k in range(start, max_ur + 1, 4):
        if k + 3 < 63 and all((k + off) not in used for off in range(4)):
            return k
    return None


def find_free_ur(
    kernel: KernelIR,
    bridge: CubitBridge | None = None,
    *,
    min_ur: int = 4,
    max_ur: int = 62,
    exclude: set[int] | None = None,
    prefer_quad: int | None = None,
) -> int | None:
    """Find a single unused uniform register ``URk`` in ``[min_ur, max_ur]``.

    When ``prefer_quad`` (``UR >> 2``) is supplied, co-locates the returned ``UR`` inside
    the same 128-bit aligned URF quad ``UR[4*q : 4*q+3]`` whenever a lane is free (#024).
    """
    used = used_ugprs_in_kernel(kernel, bridge)
    if exclude:
        used |= exclude
    if prefer_quad is not None and prefer_quad >= 0:
        q_base = prefer_quad * 4
        for k in range(q_base, q_base + 4):
            if min_ur <= k <= max_ur and k not in used and k < 63:
                return k
    for k in range(min_ur, max_ur + 1):
        if k not in used and k < 63:
            return k
    return None


def try_encode(
    bridge: CubitBridge | None,
    insn_body: str,
    arch: str,
) -> bool:
    """Verify ``insn_body`` encodes cleanly via ``bridge.encode`` when ``cubit`` is available."""
    if bridge is None or not bridge.has_func("encode"):
        return True
    try:
        bridge.encode(insn_body.rstrip(" ;"), arch=arch)
        return True
    except Exception:
        return False


def update_regcount_directive(sass_text: str, new_regcount: int) -> str:
    """Rewrite ``.regcount N`` to ``new_regcount`` (or insert after ``.entry`` if absent)."""
    lines = sass_text.splitlines()
    had_nl = sass_text.endswith("\n")
    updated = False
    out: list[str] = []
    for line in lines:
        m = _REGCOUNT_LINE_RE.match(line)
        if m and not updated:
            out.append(f"{m.group(1)}{new_regcount}{m.group(2)}")
            updated = True
        else:
            out.append(line)

    if not updated:
        inserted = False
        final: list[str] = []
        for line in out:
            final.append(line)
            if not inserted and _ENTRY_LINE_RE.match(line):
                final.append(f"    .regcount {new_regcount}")
                inserted = True
        out = final

    res = "\n".join(out)
    return res + "\n" if had_nl else res


_OPEX_FAST_RE = re.compile(r":Y:S(?:1[2-9]|[2-9]\d)\]")


def has_opex_violation(sass_text: str, arch: str) -> tuple[bool, list[int]]:
    """Return ``(True, bad_indices)`` if any instruction has ``stall >= 12`` with ``Y=1``."""
    if _OPEX_FAST_RE.search(sass_text) is None:
        return (False, [])
    kernels = parse_frozen_sass(sass_text, arch=arch)
    bad: list[int] = []
    for k in kernels:
        for ins in k.insns:
            if ins.ctrl is not None and ins.ctrl.stall >= 12 and ins.ctrl.yield_flag:
                bad.append(ins.idx)
    return (bool(bad), bad)


# ---------------------------------------------------------------------------
# Gate 1 Legality Validation Helpers
# ---------------------------------------------------------------------------


def _match_kernel_report(
    reports: list[dict[str, Any]],
    kernel_name: str,
) -> dict[str, Any] | None:
    for rep in reports:
        if rep.get("kernel") == kernel_name:
            return rep
    return reports[0] if reports else None


def _reuse_violation_count(leg_report: dict[str, Any]) -> int:
    reuse = leg_report.get("reuse", {})
    return (
        len(reuse.get("findings", ()))
        + int(reuse.get("flags_rewritten", 0))
        + int(reuse.get("without_yield", 0))
        + int(reuse.get("undecoded", 0))
    )


def _validate_length_changed_legality(
    pre_rep: dict[str, Any],
    cand_rep: dict[str, Any],
    *,
    strict_reuse_zero: bool = False,
) -> tuple[bool, str]:
    """Fail-closed legality check when a rewrite legitimately changed instruction count.

    ``cubit.legality_diff`` returns ``verdict="not-comparable"`` whenever seed and
    candidate have different instruction counts (e.g., prologue ``UMOV``, preheader
    ``R2UR``, ``CREDUX`` collapse, ``PRMT+HADD2`` fold, or rematerialization).
    We still enforce ZERO regression across scoreboard, flow, store_paths, reuse,
    and dep latency findings.
    """
    reasons: list[str] = []

    for section in ("scoreboard", "flow", "store_paths"):
        pre_n = len(pre_rep.get(section, {}).get("findings", ()))
        cand_findings = cand_rep.get(section, {}).get("findings", ())
        if len(cand_findings) > pre_n:
            sample = str(cand_findings[0])[:160]
            reasons.append(f"{section} findings increased {pre_n}->{len(cand_findings)} ({sample})")

    pre_reuse = _reuse_violation_count(pre_rep)
    cand_reuse = _reuse_violation_count(cand_rep)
    if strict_reuse_zero and pre_reuse == 0 and cand_reuse > 0:
        reasons.append(f"REUSE FLAG violations present ({cand_reuse})")
    elif cand_reuse > pre_reuse:
        reasons.append(f"REUSE FLAG violations increased {pre_reuse}->{cand_reuse}")

    pre_dep = pre_rep.get("dep", {}).get("findings", ())
    cand_dep = cand_rep.get("dep", {}).get("findings", ())
    if len(cand_dep) > len(pre_dep):
        sample = cand_dep[0].get("text", str(cand_dep[0]))[:160]
        reasons.append(f"dep latency findings increased {len(pre_dep)}->{len(cand_dep)} ({sample})")
    else:
        # Also verify worst-case deficit (need - have) did not worsen
        pre_worst = max((int(f.get("need", 0)) - int(f.get("have", 0)) for f in pre_dep), default=0)
        cand_worst = max((int(f.get("need", 0)) - int(f.get("have", 0)) for f in cand_dep), default=0)
        if cand_worst > pre_worst:
            reasons.append(f"dep worst stall deficit worsened {pre_worst}->{cand_worst}")

    for p0_list in (
        "warpsync_collective_targets",
        "arch_illegal_trap715",
        "cctl_rml2_dirty_hazard",
        "umemsets_missing_fence_view",
        "utccp_to_ldtm_raw",
        "tcgen05_2cta_hazards",
        "bar0_partial_count",
        "expect_tx_20bit",
        "bar_defer_blocking_slip_past",
        "usetmaxreg_ungated_inc",
    ):
        pre_err = sum(
            1
            for f in (pre_rep.get(p0_list) or ())
            if isinstance(f, dict) and f.get("severity", "error") == "error"
        )
        cand_err = sum(
            1
            for f in (cand_rep.get(p0_list) or ())
            if isinstance(f, dict) and f.get("severity", "error") == "error"
        )
        if cand_err > pre_err:
            reasons.append(f"{p0_list} errors increased {pre_err}->{cand_err}")

    if reasons:
        return False, "; ".join(reasons)
    return True, ""


def _format_diff_failure(diff: dict[str, Any]) -> str:
    parts: list[str] = []
    verdict = diff.get("verdict", "worse")
    parts.append(f"verdict={verdict}")
    new_items = diff.get("new", ())
    if new_items:
        sample = new_items[0].get("text", str(new_items[0]))[:160]
        parts.append(f"{len(new_items)} new finding(s) (e.g. {sample})")
    closer_items = diff.get("closer", ())
    if closer_items:
        sample = closer_items[0].get("text", str(closer_items[0]))[:160]
        parts.append(f"{len(closer_items)} closer finding(s) (e.g. {sample})")
    if diff.get("not_comparable"):
        parts.append(str(diff["not_comparable"]))
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# RewritePipeline
# ---------------------------------------------------------------------------


class RewritePipeline:
    """Sequential pass runner with per-pass Gate 0 + Gate 1 atomic rollback."""

    def __init__(self, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge or CubitBridge()

    def _parse_kernel(
        self,
        sass_text: str,
        arch: str,
        kernel_name: str | None,
    ) -> KernelIR:
        cfg_reports = None
        if self.bridge.has_func("cfg_analyze"):
            try:
                cfg_reports = self.bridge.cfg_analyze(sass_text, arch=arch)
            except Exception:
                cfg_reports = None
        kernels = parse_frozen_sass(sass_text, arch=arch, cfg_reports=cfg_reports)
        if not kernels:
            raise ValueError("No kernel found in SASS input.")
        if kernel_name:
            for k in kernels:
                if k.name == kernel_name:
                    return k
            for k in kernels:
                if kernel_name in k.name:
                    return k
        return kernels[0]

    def run(
        self,
        sass_text: str,
        passes: Sequence[str | RewritePass],
        *,
        arch: str = "auto",
        kernel_name: str | None = None,
        template_bytes: bytes | None = None,
        plan: AuditPlan | None = None,
        config: dict[str, Any] | None = None,
        driver_abi: int = 13,
        relocate_metadata: bool = True,
        verify: bool = True,
        parsed_kernel: KernelIR | None = None,
    ) -> PipelineResult:
        """Apply ``passes`` sequentially with fail-closed Gate 0 + Gate 1 verification."""
        resolved_arch = canonical_arch(arch)
        if resolved_arch in ("auto", "unknown"):
            if template_bytes is not None:
                resolved_arch = self.bridge.cubin_arch(template_bytes)
            else:
                init_k = parse_frozen_sass(sass_text, arch="auto")
                if init_k and init_k[0].arch not in ("auto", "unknown"):
                    resolved_arch = init_k[0].arch
                else:
                    resolved_arch = "sm_120"

        current_sass = sass_text
        current_cubin: bytes | None = None
        init_kernel = (
            parsed_kernel
            if parsed_kernel is not None
            else self._parse_kernel(current_sass, resolved_arch, kernel_name)
        )
        target_kname = init_kernel.name
        cached_kernel: KernelIR | None = init_kernel
        cached_liveness: SoundRegLiveness | None = None

        v2_ready = self.bridge.has_v2_api and verify
        current_legality: list[dict[str, Any]] | None = None
        if v2_ready:
            try:
                current_legality = self.bridge.legality_report(
                    current_sass,
                    config=config,
                    flow=True,
                    arch=resolved_arch,
                )
            except Exception:
                current_legality = None

        pass_results: list[RewriteResult] = []

        for item in passes:
            p = get_pass(item, bridge=self.bridge) if isinstance(item, str) else item
            if hasattr(p, "bridge") and getattr(p, "bridge") is None:
                setattr(p, "bridge", self.bridge)

            supported = {canonical_arch(a) for a in p.supported_archs}
            if resolved_arch not in supported:
                pass_results.append(
                    RewriteResult(
                        pass_name=p.name,
                        applied=False,
                        sites_found=0,
                        sites_applied=0,
                        sass_text=current_sass,
                        rolled_back=False,
                        rollback_reason="",
                        detail=f"Skipped: target {resolved_arch} not in supported_archs {sorted(supported)}.",
                    )
                )
                continue

            cur_kernel = (
                cached_kernel
                if cached_kernel is not None
                else self._parse_kernel(current_sass, resolved_arch, target_kname)
            )
            sites = p.analyze(cur_kernel, plan)
            if not sites:
                skip_detail = getattr(p, "last_skip_reason", None) or "No applicable rewrite sites found."
                pass_results.append(
                    RewriteResult(
                        pass_name=p.name,
                        applied=False,
                        sites_found=0,
                        sites_applied=0,
                        sass_text=current_sass,
                        rolled_back=False,
                        rollback_reason="",
                        detail=skip_detail,
                    )
                )
                continue

            res = p.apply(cur_kernel, sites)
            if not res.applied or res.sass_text == current_sass:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=current_sass,
                        rolled_back=res.rolled_back,
                        rollback_reason=res.rollback_reason,
                        detail=res.detail or "Pass produced no changes.",
                    )
                )
                continue

            # Candidate modified SASS -> enforce Gate 0 + Gate 1 atomically
            pre_sass = current_sass
            cand_sass = res.sass_text

            # Structural OPEX check (always active, even offline)
            opex_bad, opex_idxs = has_opex_violation(cand_sass, resolved_arch)
            if opex_bad:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=f"OPEX guard failed: stall>=12 with Y=1 at insn(s) {opex_idxs[:8]}",
                        detail=res.detail,
                    )
                )
                continue

            if not v2_ready:
                # Offline fallback: re-parse + pure-stdlib entry-liveness soundness when verify=True
                if verify:
                    try:
                        cand_k_off = self._parse_kernel(cand_sass, resolved_arch, target_kname)
                    except Exception as exc:
                        pass_results.append(
                            RewriteResult(
                                pass_name=res.pass_name or p.name,
                                applied=False,
                                sites_found=res.sites_found,
                                sites_applied=0,
                                sass_text=pre_sass,
                                rolled_back=True,
                                rollback_reason=f"Re-parse failed: {exc}",
                                detail=res.detail,
                            )
                        )
                        continue
                    if cached_liveness is None:
                        cached_liveness = compute_sound_reg_liveness(cur_kernel, self.bridge)
                    cand_liveness = compute_sound_reg_liveness(cand_k_off, self.bridge)
                    new_entry_r, new_entry_u = diff_entry_liveness(cached_liveness, cand_liveness)
                    if new_entry_r or new_entry_u:
                        bad_parts: list[str] = []
                        if new_entry_r:
                            bad_parts.append("GPRs=" + ",".join(f"R{r}" for r in new_entry_r[:8]))
                        if new_entry_u:
                            bad_parts.append("UGPRs=" + ",".join(f"UR{u}" for u in new_entry_u[:8]))
                        pass_results.append(
                            RewriteResult(
                                pass_name=res.pass_name or p.name,
                                applied=False,
                                sites_found=res.sites_found,
                                sites_applied=0,
                                sass_text=pre_sass,
                                rolled_back=True,
                                rollback_reason=(
                                    "Gate 1 (liveness soundness) failed: newly uninitialized entry live-in "
                                    + " ".join(bad_parts)
                                ),
                                detail=res.detail,
                            )
                        )
                        continue
                    cached_kernel = cand_k_off
                    cached_liveness = cand_liveness
                else:
                    cached_kernel = None
                    cached_liveness = None
                current_sass = cand_sass
                pass_results.append(res)
                continue

            # Gate 0: Re-parse + Re-assemble via cubit (fail-closed!)
            allow_regcount = p.name == "reg-rescue" or p.name.startswith("reg-rescue:")
            try:
                if template_bytes is not None:
                    cand_cubin, _asm_rep = self.bridge.asm_template(
                        cand_sass,
                        template_bytes,
                        config=config,
                        kernel=target_kname,
                        allow_regcount_change=allow_regcount,
                        allow_stale_metadata=False,
                        relocate_metadata=relocate_metadata,
                        driver_abi=driver_abi,
                        arch=resolved_arch,
                    )
                else:
                    cand_cubin, _asm_rep = self.bridge.asm_standalone(
                        cand_sass,
                        config=config,
                        driver_abi=driver_abi,
                        arch=resolved_arch,
                    )
            except Exception as exc:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=f"Gate 0 (cubit assemble) failed: {exc}",
                        detail=res.detail,
                    )
                )
                continue

            # Gate 1: Formal legality_report(flow=True) + legality_diff
            try:
                cand_legality = self.bridge.legality_report(
                    cand_sass,
                    config=config,
                    flow=True,
                    arch=resolved_arch,
                )
            except Exception as exc:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=f"Gate 1 (legality_report) failed: {exc}",
                        detail=res.detail,
                    )
                )
                continue

            pre_rep = _match_kernel_report(current_legality or [], target_kname)
            cand_rep = _match_kernel_report(cand_legality, target_kname)
            if pre_rep is None or cand_rep is None:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason="Gate 1 failed: missing legality report for target kernel.",
                        detail=res.detail,
                    )
                )
                continue

            # Strict REUSE FLAG enforcement: never allow new violations beyond seed
            # (when seed is clean at 0, candidate must remain strictly 0; when seed
            # has pre-existing vendor/closed-source findings, candidate must not increase
            # and legality_diff below enforces zero new finding keys).
            strict_reuse = p.name in ("reuse-inject", "coexec-polite", "sm120-shfl-ffma-y0")
            pre_reuse_bad = _reuse_violation_count(pre_rep)
            cand_reuse_bad = _reuse_violation_count(cand_rep)
            if (strict_reuse and pre_reuse_bad == 0 and cand_reuse_bad > 0) or (
                cand_reuse_bad > pre_reuse_bad
            ):
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=(
                            f"Gate 1 REUSE FLAG check failed: {pre_reuse_bad} -> {cand_reuse_bad} violation(s)."
                        ),
                        detail=res.detail,
                    )
                )
                continue

            diff = self.bridge.legality_diff(pre_rep, cand_rep)
            gate1_ok = bool(diff.get("ok", False))
            gate1_reason = ""

            if not gate1_ok:
                if diff.get("verdict") == "not-comparable" and (
                    int(pre_rep.get("instructions", 0)) != int(cand_rep.get("instructions", 0))
                ):
                    # Legitimate instruction-count change: verify zero regression fail-closed
                    gate1_ok, gate1_reason = _validate_length_changed_legality(
                        pre_rep,
                        cand_rep,
                        strict_reuse_zero=strict_reuse,
                    )
                else:
                    gate1_reason = _format_diff_failure(diff)

            if not gate1_ok:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=f"Gate 1 (legality_diff) failed: {gate1_reason}",
                        detail=res.detail,
                    )
                )
                continue

            # Gate 1 RD8 Wave 4 P0 silicon soundness check (fail-closed atomic rollback)
            from sasskit.audit.rules_common import (
                count_rd8_p0_soundness_violations,
                diff_rd8_p0_soundness,
            )

            cand_k_rd8 = self._parse_kernel(cand_sass, resolved_arch, target_kname)
            pre_rd8 = count_rd8_p0_soundness_violations(cur_kernel, resolved_arch)
            cand_rd8 = count_rd8_p0_soundness_violations(cand_k_rd8, resolved_arch)
            rd8_regs = diff_rd8_p0_soundness(pre_rd8, cand_rd8)
            if rd8_regs:
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=(
                            f"Gate 1 (RD8 P0 silicon soundness) failed: {', '.join(rd8_regs)}"
                        ),
                        detail=res.detail,
                    )
                )
                continue

            # Gate 1 entry-liveness soundness check (blocks newly uninitialized GPR/UGPR reads)
            if cached_liveness is None:
                cached_liveness = compute_sound_reg_liveness(cur_kernel, self.bridge)
            cand_liveness = compute_sound_reg_liveness(cand_k_rd8, self.bridge)
            new_entry_r, new_entry_u = diff_entry_liveness(cached_liveness, cand_liveness)
            if new_entry_r or new_entry_u:
                bad_parts: list[str] = []
                if new_entry_r:
                    bad_parts.append("GPRs=" + ",".join(f"R{r}" for r in new_entry_r[:8]))
                if new_entry_u:
                    bad_parts.append("UGPRs=" + ",".join(f"UR{u}" for u in new_entry_u[:8]))
                pass_results.append(
                    RewriteResult(
                        pass_name=res.pass_name or p.name,
                        applied=False,
                        sites_found=res.sites_found,
                        sites_applied=0,
                        sass_text=pre_sass,
                        rolled_back=True,
                        rollback_reason=(
                            "Gate 1 (liveness soundness) failed: newly uninitialized entry live-in "
                            + " ".join(bad_parts)
                        ),
                        detail=res.detail,
                    )
                )
                continue

            # Accepted! Commit pass output atomically
            current_sass = cand_sass
            cached_kernel = cand_k_rd8
            cached_liveness = cand_liveness
            current_cubin = cand_cubin
            current_legality = cand_legality
            pass_results.append(res)

        # Ensure final_cubin is populated when valid even if no pass mutated SASS
        if current_cubin is None and v2_ready:
            try:
                if template_bytes is not None:
                    current_cubin, _ = self.bridge.asm_template(
                        current_sass,
                        template_bytes,
                        config=config,
                        kernel=target_kname,
                        allow_regcount_change=False,
                        allow_stale_metadata=False,
                        driver_abi=driver_abi,
                        arch=resolved_arch,
                    )
                else:
                    current_cubin, _ = self.bridge.asm_standalone(
                        current_sass,
                        config=config,
                        driver_abi=driver_abi,
                        arch=resolved_arch,
                    )
            except Exception:
                current_cubin = None

        return PipelineResult(
            original_sass=sass_text,
            final_sass=current_sass,
            final_cubin=current_cubin,
            pass_results=pass_results,
            arch=resolved_arch,
            kernel_name=target_kname,
        )

    def run_profile(
        self,
        sass_text: str,
        profile_name: str,
        *,
        phase: str | None = None,
        arch: str = "auto",
        kernel_name: str | None = None,
        template_bytes: bytes | None = None,
        config: dict[str, Any] | None = None,
        plan: AuditPlan | None = None,
        driver_abi: int = 13,
    ) -> PipelineResult:
        """Resolve a named GLM-5.4 profile (e.g. ``glm54-sm120-decode`` / ``glm54-sm103a``) and run its passes."""
        from sasskit.tune.portfolio import glm54_profile

        gp = glm54_profile(profile_name, phase=phase)
        eff_arch = gp.arch if canonical_arch(arch) in ("auto", "unknown") else arch
        eff_config = dict(gp.cubit_config)
        if config:
            eff_config.update(config)
        if gp.keep_barriers:
            eff_config["keep_barriers"] = True
        return self.run(
            sass_text,
            gp.passes,
            arch=eff_arch,
            kernel_name=kernel_name,
            template_bytes=template_bytes,
            config=eff_config,
            plan=plan,
            driver_abi=driver_abi,
        )


# ---------------------------------------------------------------------------
# Pass Registry & Parameterized Pass Spec Resolver
# ---------------------------------------------------------------------------

PassFactory = Callable[[str | None, CubitBridge | None], RewritePass]
PASS_REGISTRY: dict[str, PassFactory] = {}

GLM54_PROFILE_PASSES: dict[str, tuple[str, ...]] = {
    "glm54-sm120-decode": (
        "sm120-port-balance",
        "reuse-inject",
        "sb-balance",
        "sm120-shfl-ffma-y0",
        "l2-policy:evict-first",
        "fhfma-peephole",
        "pc128-loop-align",
    ),
    "glm54-sm120-decode:cycle-0": (
        "sm120-port-balance",
        "reuse-inject",
        "sb-balance",
        "sm120-shfl-ffma-y0",
        "l2-policy:evict-first",
        "fhfma-peephole",
        "pc128-loop-align",
    ),
    "glm54-sm120-decode:compact-loop": (
        "sm120-port-balance",
        "reuse-inject",
        "sb-balance",
        "sm120-shfl-ffma-y0",
        "l2-policy:evict-normal",
        "fhfma-peephole",
        "pc128-loop-align",
    ),
    "glm54-sm120-decode:multi-pass": (
        "sm120-port-balance",
        "reuse-inject",
        "sb-balance",
        "sm120-shfl-ffma-y0",
        "fhfma-peephole",
        "pc128-loop-align",
    ),
    "glm54-sm120-decode:serial-latency": (
        "reuse-inject",
        "sb-balance",
        "sm120-shfl-ffma-y0",
        "fhfma-peephole",
        "pc128-loop-align",
    ),
    "glm54-sm103a": (
        "b300-stsm-x2-split",
        "b300-bra-s04",
        "l2-policy:ltc64b",
        "sb-balance",
        "b300-ffma2-ur",
    ),
}


def glm54_profile_passes(name: str, *, phase: str | None = None) -> tuple[str, ...]:
    """Return the ordered rewrite-pass specs for a named GLM-5.4 profile and optional decode phase."""
    from sasskit.tune.portfolio import glm54_profile

    return glm54_profile(name, phase=phase).passes


def register_pass(name: str, factory: PassFactory) -> None:
    """Register a pass factory under canonical kebab-case ``name``."""
    PASS_REGISTRY[name.strip().lower()] = factory


def _ensure_builtin_passes_registered() -> None:
    if PASS_REGISTRY:
        return
    from sasskit.rewrite.b300_bra_s04 import B300BraS04Pass
    from sasskit.rewrite.b300_credux import B300CreduxPass
    from sasskit.rewrite.b300_ffma2_ur import B300Ffma2UrPass
    from sasskit.rewrite.b300_lds_addr_war import B300LdsAddrWarPass
    from sasskit.rewrite.b300_ldtm_stat_max import B300LdtmStatMaxPass
    from sasskit.rewrite.b300_stsm_x2_split import B300StsmX2SplitPass
    from sasskit.rewrite.bank_parity import BankParityPass
    from sasskit.rewrite.coexec_polite import CoexecPolitePass
    from sasskit.rewrite.fhfma_peephole import FhfmaPeepholePass
    from sasskit.rewrite.l2_policy import L2PolicyPass
    from sasskit.rewrite.ldcu_offload import LdcuOffloadPass
    from sasskit.rewrite.pc128_loop_align import Pc128LoopAlignPass
    from sasskit.rewrite.pred_to_bra import PredToBraPass
    from sasskit.rewrite.reg_rescue import RegRescuePass
    from sasskit.rewrite.reuse_inject import ReuseInjectPass
    from sasskit.rewrite.sb_balance import SbBalancePass
    from sasskit.rewrite.sm120_port_balance import Sm120PortBalancePass
    from sasskit.rewrite.sm120_shfl_ffma_y0 import Sm120ShflFfmaY0Pass
    from sasskit.rewrite.udp_offload import UdpOffloadPass
    from sasskit.rewrite.ws_yield_polarize import WsYieldPolarizePass

    register_pass(
        "reuse-inject",
        lambda arg, b: ReuseInjectPass(
            force_ffma2_y1=(arg in ("force-ffma2-y1", "force_ffma2_y1")),
            bridge=b,
        ),
    )
    register_pass("ws-yield-polarize", lambda _arg, b: WsYieldPolarizePass(bridge=b))
    register_pass("sm120-shfl-ffma-y0", lambda arg, b: Sm120ShflFfmaY0Pass(mode=arg, bridge=b))
    register_pass("l2-policy", lambda arg, b: L2PolicyPass(mode=(arg or "evict-first"), bridge=b))
    register_pass("sm120-port-balance", lambda _arg, b: Sm120PortBalancePass(bridge=b))
    register_pass("b300-ffma2-ur", lambda _arg, b: B300Ffma2UrPass(bridge=b))
    register_pass("b300-credux", lambda _arg, b: B300CreduxPass(bridge=b))
    register_pass(
        "b300-ldtm-stat-max",
        lambda arg, b: B300LdtmStatMaxPass(mode=(arg or "max"), bridge=b),
    )
    register_pass("b300-lds-addr-war", lambda _arg, b: B300LdsAddrWarPass(bridge=b))
    register_pass(
        "b300-stsm-x2-split",
        lambda arg, b: B300StsmX2SplitPass(
            q_hw=(int(arg) if (arg and arg.isdigit()) else 14),
            bridge=b,
        ),
    )
    register_pass(
        "b300-bra-s04",
        lambda arg, b: B300BraS04Pass(
            target_stall=(int(arg) if (arg and arg.isdigit()) else 4),
            bridge=b,
        ),
    )
    register_pass(
        "pc128-loop-align",
        lambda arg, b: Pc128LoopAlignPass(
            mode=(arg or "pad"),
            bridge=b,
        ),
    )
    register_pass("reg-rescue", lambda _arg, b: RegRescuePass(bridge=b))
    register_pass("coexec-polite", lambda _arg, b: CoexecPolitePass(bridge=b))
    register_pass("fhfma-peephole", lambda _arg, b: FhfmaPeepholePass(bridge=b))
    register_pass("udp-offload", lambda arg, b: UdpOffloadPass(mode=(arg or "32"), bridge=b))
    register_pass("ldcu-offload", lambda arg, b: LdcuOffloadPass(mode=(arg or "32"), bridge=b))
    register_pass("bank-parity", lambda _arg, b: BankParityPass(bridge=b))
    register_pass(
        "sb-balance",
        lambda arg, b: SbBalancePass(
            limit=(int(arg) if (arg and arg.isdigit()) else 54),
            bridge=b,
        ),
    )
    register_pass(
        "pred-to-bra",
        lambda arg, b: PredToBraPass(
            min_block_len=(int(arg) if (arg and arg.isdigit()) else 4),
            bridge=b,
        ),
    )


def get_pass(spec: str, *, bridge: CubitBridge | None = None) -> RewritePass:
    """Instantiate a registered pass from a spec string.

    Supports:
    - Bare pass names: ``"reuse-inject"``, ``"b300-ffma2-ur"``, ``"reg-rescue"``, ...
    - Parameterized colon syntax: ``"l2-policy:evict-first"``, ``"l2-policy:fix-enl2"``
    - CLI-flag / AuditPlan syntax: ``"rewrite:l2-policy --fix-enl2"``, ``"rewrite:reuse-inject"``
    """
    _ensure_builtin_passes_registered()
    raw = spec.strip()
    if raw.startswith("rewrite:"):
        raw = raw[len("rewrite:") :].strip()

    arg: str | None = None
    if ":" in raw:
        base, arg = raw.split(":", 1)
        base = base.strip().lower()
        arg = arg.strip().lower() or None
    elif " --" in raw:
        base, flag = raw.split(" --", 1)
        base = base.strip().lower()
        arg = flag.strip().lower() or None
    else:
        base = raw.lower()

    if base not in PASS_REGISTRY:
        available = ", ".join(sorted(PASS_REGISTRY.keys()))
        raise KeyError(f"Unknown rewrite pass `{spec}`. Available passes: {available}")
    return PASS_REGISTRY[base](arg, bridge)
