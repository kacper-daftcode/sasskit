"""Typed IR over `cubit disassemble --frozen` SASS text, CFG, natural loops, and liveness.

All parsing is pure Python stdlib so offline tests and `.frozen.sass` audits work
with zero native dependencies, while seamlessly adopting `cubit.cfg_analyze` output
whenever `cubit` is available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import canonical_arch

# Regex patterns for cubit frozen SASS syntax (optional non-capturing :M<3b|name> / :EXEMPT suffix preserves group 6 = body!)
_CTRL_RE = re.compile(
    r"^\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d{2})(?::(?:M)?(?:[01]{3}|[0-7]|EXEMPT|EX|START|TILE|END|NONE))?\]\s*(.*)$",
    re.IGNORECASE,
)
_CTRL_SCHED_MARK_RE = re.compile(
    r"^\[B[0-5-]{6}:R[0-5-]:W[0-5-]:[Y-]:S\d{2}:(?:M)?([01]{3}|[0-7]|EXEMPT|EX|START|TILE|END|NONE)\]",
    re.IGNORECASE,
)
_LABEL_ONLY_RE = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.$]*):$")
_INLINE_LABEL_RE = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.$]*):\s+(.+)$")
_GUARD_RE = re.compile(r"^(@!?U?P(?:[0-6]|T))\s+(.*)$")
_SHARED_RE = re.compile(r"^\.shared(?:\s+\.align\s+\d+)?\s+[A-Za-z0-9_.$]+\[([^\]]+)\]")
_REG_RANGE_RE = re.compile(r"^\.reg(?:\s+\.u(?:32|64))?\s+R(\d+)(?:-R(\d+))?")
_GPR_RE = re.compile(r"\bR(\d+)\b")
_UGPR_RE = re.compile(r"\bUR(\d+)\b")
_PRED_RE = re.compile(r"\bP([0-6])\b")
_UPRED_RE = re.compile(r"\bUP([0-6])\b")
_REUSE_RE = re.compile(r"\.reuse\b")
_DESC_PAIR_UR_RE = re.compile(r"(?:^|[^A-Za-z0-9_])(?:g?desc|tmem)\[\s*UR(\d+)\b", re.IGNORECASE)
_BRACKET_UR_RE = re.compile(r"\[\s*UR(\d+)\b")
_TMA_PAIR_OPS = frozenset({"UTMALDG", "UTMASTG", "UTMAREDG"})
_VPRED_DEF_OPS = frozenset({"ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "ELECT"})
_UPRED_DEF_OPS_01 = frozenset({"UISETP", "UFSETP", "UPLOP3", "VOTEU"})
_UPRED_DEF_OPS_0 = frozenset({"ULOP3", "UIMNMX", "UTCATOMSWS", "USETMAXREG", "SYNCS", "R2UP"})

# Ops whose operand 0 is a source/address (never a GPR destination)
_NO_GPR_DST_OPS = frozenset({
    "STG",
    "STS",
    "STL",
    "ST",
    "STSM",
    "STTM",
    "STAS",
    "UMEMSETS",
    "UTMASTG",
    "UTMALDG",
    "UTMAPF",
    "UTMACCTL",
    "UTMACMDFLUSH",
    "UVIRTCOUNT",
    "UBLKCP",
    "UBLKPF",
    "UBLKRED",
    "UTCCP",
    "UTCSHIFT",
    "UTCBAR",
    "UCGABAR_ARV",
    "UCGABAR_WAIT",
    "UTCHMMA",
    "UTCQMMA",
    "UTCOMMA",
    "UTCMMA",
    "UTCIMMA",
    "LDGSTS",
    "BAR",
    "BSYNC",
    "BSSY",
    "BRA",
    "BRX",
    "BRXU",
    "JMP",
    "JMX",
    "JMXU",
    "CALL",
    "EXIT",
    "PREEXIT",
    "GRIDDEPCONTROL",
    "RET",
    "TRAP",
    "NOP",
    "WARPSYNC",
    "MEMBAR",
    "FENCE",
    "ERRBAR",
    "CGAERRBAR",
    "DEPBAR",
    "CCTL",
    "SYNCS",
    "RED",
    "REDG",
    "REDS",
    "USETMAXREG",
    "SETMAXREG",
    "ENDCOLLECTIVE",
    "NANOSLEEP",
    "ACQBULK",
})

# Ops that write predicates (P / UP) in leading operand positions
_PRED_DEF_OPS = frozenset({
    "ISETP",
    "FSETP",
    "DSETP",
    "HSETP2",
    "PLOP3",
    "ELECT",
    "VOTE",
    "VOTEU",
    "UISETP",
    "UFSETP",
    "UPLOP3",
    "R2P",
})

# Ops where operand 0 is a predicate output and operand 1 is a GPR output
_PRED_THEN_GPR_DST_OPS = frozenset({
    "SHFL",
    "ATOM",
    "ATOMG",
    "ATOMS",
    "MATCH",
})


_SCHED_MARK_TOKEN_MAP = {
    "NONE": 0,
    "START": 1,
    "TILE": 2,
    "END": 4,
    "EXEMPT": 5,
    "EX": 5,
}


def _parse_sched_mark_token(tok: str | None) -> int:
    if not tok:
        return 0
    u = tok.strip().upper()
    if u in _SCHED_MARK_TOKEN_MAP:
        return _SCHED_MARK_TOKEN_MAP[u]
    if len(u) == 3 and set(u) <= {"0", "1"}:
        return int(u, 2)
    if u.isdigit():
        v = int(u)
        return v & 0x7
    return 0


@dataclass(frozen=True)
class ControlWord:
    """Blackwell 23-bit scheduling control word parsed from ``[B......:R.:W.:.:S..]`` (+ optional ``bits[124:122]`` mark)."""

    wait_mask: int = 0
    read_bar: int | None = None
    write_bar: int | None = None
    yield_flag: bool = False
    stall: int = 1
    sched_mark: int = 0

    def hw_stall(self) -> int:
        """Effective hardware issue cycles: ``max(2, stall)`` when ``Y=1`` else ``max(1, stall)``."""
        if self.yield_flag:
            return max(2, self.stall)
        return max(1, self.stall)

    def wait_barriers(self) -> tuple[int, ...]:
        """Tuple of barrier indices (0..5) waited on by ``wait_mask``."""
        return tuple(b for b in range(6) if self.wait_mask & (1 << b))

    def format(self) -> str:
        """Render back to canonical cubit frozen control-word bracket syntax."""
        b_chars = "".join(str(b) if (self.wait_mask & (1 << b)) else "-" for b in range(6))
        r_ch = "-" if self.read_bar is None else str(self.read_bar)
        w_ch = "-" if self.write_bar is None else str(self.write_bar)
        y_ch = "Y" if self.yield_flag else "-"
        if self.sched_mark:
            return f"[B{b_chars}:R{r_ch}:W{w_ch}:{y_ch}:S{self.stall:02d}:M{self.sched_mark & 0x7:03b}]"
        return f"[B{b_chars}:R{r_ch}:W{w_ch}:{y_ch}:S{self.stall:02d}]"


def parse_control_word(text: str) -> ControlWord | None:
    """Parse a standalone ``[B......:R.:W.:.:S..]`` control word string."""
    s = text.strip()
    m = _CTRL_RE.match(s)
    if not m:
        return None
    b_str, r_str, w_str, y_str, s_str, _rest = m.groups()
    wait_mask = 0
    for ch in b_str:
        if ch != "-":
            wait_mask |= 1 << int(ch)
    read_bar = None if r_str == "-" else int(r_str)
    write_bar = None if w_str == "-" else int(w_str)
    yield_flag = y_str.upper() == "Y"
    stall = int(s_str)
    m_mark = _CTRL_SCHED_MARK_RE.match(s)
    sched_mark = _parse_sched_mark_token(m_mark.group(1) if m_mark else None)
    return ControlWord(
        wait_mask=wait_mask,
        read_bar=read_bar,
        write_bar=write_bar,
        yield_flag=yield_flag,
        stall=stall,
        sched_mark=sched_mark,
    )


def _split_operands(operand_str: str) -> tuple[str, ...]:
    """Split SASS operands on top-level commas while preserving ``[...]`` expressions."""
    s = operand_str.strip()
    if not s:
        return ()
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in s:
        if ch in "[({":
            depth += 1
            buf.append(ch)
        elif ch in "])}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                parts.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return tuple(parts)


def _extract_leading_gpr(op_str: str) -> int | None:
    """Extract GPR number if ``op_str`` is a direct GPR operand (not inside ``[...]``)."""
    tok = op_str.strip()
    if tok.startswith("[") or tok.startswith("desc[") or tok.startswith("c[") or tok.startswith("tmem["):
        return None
    tok = tok.lstrip("-|!")
    m = re.match(r"^R(\d+)\b", tok)
    return int(m.group(1)) if m else None


def _extract_leading_ugpr(op_str: str) -> int | None:
    tok = op_str.strip()
    if tok.startswith("[") or tok.startswith("desc[") or tok.startswith("c[") or tok.startswith("tmem["):
        return None
    tok = tok.lstrip("-|!")
    m = re.match(r"^UR(\d+)\b", tok)
    return int(m.group(1)) if m else None


def _extract_leading_pred(op_str: str) -> int | None:
    tok = op_str.strip().lstrip("!")
    m = re.match(r"^P([0-6])\b", tok)
    return int(m.group(1)) if m else None


def _extract_leading_upred(op_str: str) -> int | None:
    tok = op_str.strip().lstrip("!")
    m = re.match(r"^UP([0-6])\b", tok)
    return int(m.group(1)) if m else None


def _is_pred_tok(op_str: str) -> bool:
    tok = op_str.strip().lstrip("!").upper()
    return tok == "PT" or (len(tok) == 2 and tok[0] == "P" and "0" <= tok[1] <= "6")


def _is_upred_tok(op_str: str) -> bool:
    tok = op_str.strip().lstrip("!").upper()
    return tok == "UPT" or (len(tok) == 3 and tok[:2] == "UP" and "0" <= tok[2] <= "6")


def _tmem_x_width(modifiers: tuple[str, ...], default: int = 1) -> int:
    """Extract `.xN` register width (1..128) for ``LDTM`` / ``STTM``."""
    for m in modifiers:
        ml = m.lower()
        if ml.startswith("x") and ml[1:].isdigit():
            return min(128, max(1, int(ml[1:])))
    return default


def _stsm_width(modifiers: tuple[str, ...]) -> int:
    """Extract vector width (1, 2, or 4) for ``STSM`` store data operand."""
    mods_upper = {m.upper() for m in modifiers}
    if "4" in mods_upper or "X4" in mods_upper:
        return 4
    if "2" in mods_upper or "X2" in mods_upper:
        return 2
    if "1" in mods_upper or "X1" in mods_upper:
        return 1
    return 1


def _gpr_width(base_op: str, modifiers: tuple[str, ...], operand: str, is_dst: bool) -> int:
    """Estimate register vector width (1, 2, 4, ...) for a GPR operand."""
    mods_upper = {m.upper() for m in modifiers}
    if ".64" in operand or ".F32X2" in operand.upper():
        return 2
    if is_dst:
        if base_op == "LDTM":
            return _tmem_x_width(modifiers, default=1)
        if base_op in ("FFMA2", "FMUL2", "FADD2"):
            return 2
        if base_op == "CS2R":
            return 1 if "32" in mods_upper else 2
        if "128" in mods_upper or "M88.4" in ".".join(modifiers).upper() or ("4" in mods_upper and base_op == "LDSM"):
            return 4
        if "64" in mods_upper or "WIDE" in mods_upper or "F64" in mods_upper:
            return 2
        if base_op in ("HMMA", "QMMA", "IMMA", "DMMA", "OMMA"):
            return 4
    else:
        if base_op == "STSM":
            return _stsm_width(modifiers)
        if base_op == "STTM":
            return _tmem_x_width(modifiers, default=1)
        if "128" in mods_upper and base_op in ("STG", "STS", "STL", "ST"):
            return 4
        if "64" in mods_upper and base_op in ("STG", "STS", "STL", "ST"):
            return 2
    return 1


def _expand_reg_span(base_num: int, width: int) -> list[int]:
    return [base_num + k for k in range(width) if base_num + k < 255]


@dataclass(frozen=True)
class SassInsn:
    """Single parsed SASS instruction in frozen or editable format."""

    idx: int
    raw_line: str
    guard: str | None
    opcode_full: str
    base_op: str
    modifiers: tuple[str, ...]
    operands: tuple[str, ...]
    ctrl: ControlWord | None
    label_before: tuple[str, ...] = ()
    is_frozen: bool = False
    has_reuse: bool = False
    reuse_operands: tuple[str, ...] = ()

    @property
    def addr(self) -> int:
        return self.idx * 16

    def has_modifier(self, mod: str) -> bool:
        target = mod.upper()
        return any(m.upper() == target for m in self.modifiers)

    def has_modifier_substr(self, sub: str) -> bool:
        target = sub.upper()
        return any(target in m.upper() for m in self.modifiers)

    def guard_pred(self) -> tuple[str, bool] | None:
        """Return ``(pred_name, negated)`` for ``@P0`` / ``@!P0`` / ``@UP0``, else None."""
        if not self.guard:
            return None
        g = self.guard[1:]  # strip '@'
        neg = g.startswith("!")
        if neg:
            g = g[1:]
        return (g, neg)

    def is_conditional_branch(self) -> bool:
        """True if this control-flow instruction can fall through."""
        if self.guard:
            gp = self.guard_pred()
            if gp is not None:
                name, neg = gp
                if name not in ("PT", "UPT"):
                    return True
                if neg:
                    # @!PT never executes -> always falls through
                    return True
        if self.base_op == "BRA" and (self.has_modifier("DIV") or self.has_modifier("CONV")):
            return True
        for op in self.operands:
            if _extract_leading_pred(op) is not None or _extract_leading_upred(op) is not None:
                return True
        return False

    def branch_target_label(self) -> str | None:
        """Return symbolic label or hex target referenced by ``BRA``/``JMP``/``CALL``/``BSSY``/``WARPSYNC``."""
        if self.base_op not in ("BRA", "JMP", "CALL", "BSSY", "WARPSYNC"):
            return None
        if self.base_op == "WARPSYNC" and not self.has_modifier("COLLECTIVE"):
            return None
        for op in reversed(self.operands):
            tok = op.strip()
            # Handle space-separated tokens like `BRA L_top` or `BRA.DIV UR4, L_slow`
            subtoks = tok.split()
            cand = subtoks[-1] if subtoks else ""
            if cand and not cand.startswith(("R", "UR", "P", "UP", "B", "[", "desc[", "c[")):
                return cand
            # Labels can start with L_ / .L_ / etc. (even starting with B/P/R if followed by _)
            if re.match(r"^[A-Za-z_.][A-Za-z0-9_.$]*$", cand) and not re.match(
                r"^(?:R\d+|RZ|UR\d+|URZ|P[0-6]|PT|UP[0-6]|UPT|B\d+)$", cand
            ):
                return cand
        return None

    def dst_gprs(self) -> tuple[int, ...]:
        """GPR indices written by this instruction (including wide/vector spans)."""
        if not self.operands or self.base_op in _NO_GPR_DST_OPS:
            return ()
        if self.base_op in _PRED_DEF_OPS:
            # LOP3.LUT P0, RZ, ... is handled via _PRED_THEN_GPR_DST_OPS check below;
            # VOTE Rd, P0, ... can write GPR at op 1 if op 0 is pred, or op 0 if GPR
            if self.base_op == "VOTE":
                r0 = _extract_leading_gpr(self.operands[0])
                if r0 is not None:
                    return (r0,)
                if len(self.operands) > 1:
                    r1 = _extract_leading_gpr(self.operands[1])
                    if r1 is not None:
                        return (r1,)
            return ()
        if self.base_op in _PRED_THEN_GPR_DST_OPS:
            if (
                self.operands
                and self.base_op in ("ATOM", "ATOMG", "ATOMS")
                and _extract_leading_pred(self.operands[0]) is None
                and self.operands[0].strip().lstrip("!").upper() != "PT"
            ):
                r0 = _extract_leading_gpr(self.operands[0])
                if r0 is not None:
                    w = _gpr_width(self.base_op, self.modifiers, self.operands[0], is_dst=True)
                    return tuple(_expand_reg_span(r0, w))
                return ()
            if len(self.operands) >= 2:
                r1 = _extract_leading_gpr(self.operands[1])
                if r1 is not None:
                    w = _gpr_width(self.base_op, self.modifiers, self.operands[1], is_dst=True)
                    return tuple(_expand_reg_span(r1, w))
            return ()
        # LOP3.LUT P0, Rd, Ra, Rb, Rc, imm, !PT  (optional leading pred destination)
        if self.base_op == "LOP3" and len(self.operands) >= 2:
            if self.operands[0].strip().lstrip("!").startswith("P"):
                r1 = _extract_leading_gpr(self.operands[1])
                return (r1,) if r1 is not None else ()
        # LDTM.F32.MAX.STAT.xN Rd, Rstat, tmem[UR] (or any 2-dest LDTM) writes two destination operands
        if self.base_op == "LDTM" and (
            self.has_modifier("STAT")
            or (
                len(self.operands) >= 3
                and _extract_leading_gpr(self.operands[1]) is not None
                and self.operands[2].strip().lower().startswith("tmem[")
            )
        ) and len(self.operands) >= 2:
            out: list[int] = []
            r0 = _extract_leading_gpr(self.operands[0])
            if r0 is not None:
                out.extend(_expand_reg_span(r0, _gpr_width(self.base_op, self.modifiers, self.operands[0], True)))
            r1 = _extract_leading_gpr(self.operands[1])
            if r1 is not None and r1 not in out:
                out.append(r1)
            return tuple(out)
        r0 = _extract_leading_gpr(self.operands[0])
        if r0 is None:
            return ()
        w = _gpr_width(self.base_op, self.modifiers, self.operands[0], is_dst=True)
        return tuple(_expand_reg_span(r0, w))

    def src_gprs(self) -> tuple[int, ...]:
        """GPR indices read by this instruction (including address/bracket operands)."""
        if not self.operands:
            return ()
        # Determine which leading operand indices are pure destinations
        dst_op_indices: set[int] = set()
        if self.base_op not in _NO_GPR_DST_OPS:
            if self.base_op in _PRED_THEN_GPR_DST_OPS:
                if (
                    self.base_op in ("ATOM", "ATOMG", "ATOMS")
                    and _extract_leading_pred(self.operands[0]) is None
                    and self.operands[0].strip().lstrip("!").upper() != "PT"
                ):
                    dst_op_indices.add(0)
                else:
                    dst_op_indices.update({0, 1})
            elif self.base_op == "LOP3" and len(self.operands) >= 2 and self.operands[0].strip().lstrip("!").startswith("P"):
                dst_op_indices.update({0, 1})
            elif self.base_op == "LDTM" and (
                self.has_modifier("STAT")
                or (
                    len(self.operands) >= 3
                    and _extract_leading_gpr(self.operands[1]) is not None
                    and self.operands[2].strip().lower().startswith("tmem[")
                )
            ):
                dst_op_indices.update({0, 1})
            elif self.base_op not in _PRED_DEF_OPS:
                if _extract_leading_gpr(self.operands[0]) is not None or _extract_leading_ugpr(self.operands[0]) is not None:
                    dst_op_indices.add(0)
            else:
                dst_op_indices.add(0)
                if len(self.operands) > 1 and self.operands[1].strip().lstrip("!").startswith(("P", "UP")):
                    dst_op_indices.add(1)

        seen: list[int] = []
        for idx, op in enumerate(self.operands):
            if idx in dst_op_indices:
                continue
            for m in _GPR_RE.finditer(op):
                rnum = int(m.group(1))
                if rnum >= 255:
                    continue
                # Expand 64-bit / F32x2 / 128-bit / STSM / STTM source spans
                op_up = op.upper()
                is_mem_addr = ".64" in op
                is_scalar_f32 = ".F32" in op_up and ".F32X2" not in op_up
                if is_mem_addr or ".F32X2" in op_up or (
                    self.base_op in ("FFMA2", "FMUL2", "FADD2") and not is_scalar_f32
                ):
                    span = _expand_reg_span(rnum, 2)
                elif idx == 1 and self.base_op == "STSM" and not op.strip().startswith("["):
                    span = _expand_reg_span(rnum, _stsm_width(self.modifiers))
                elif idx == 1 and self.base_op == "STTM" and not op.strip().lower().startswith("tmem["):
                    span = _expand_reg_span(rnum, _tmem_x_width(self.modifiers, default=1))
                elif idx == 1 and self.base_op in ("STG", "STS", "STL", "ST") and self.has_modifier("128"):
                    span = _expand_reg_span(rnum, 4)
                elif idx == 1 and self.base_op in ("STG", "STS", "STL", "ST") and self.has_modifier("64"):
                    span = _expand_reg_span(rnum, 2)
                else:
                    span = [rnum]
                for reg in span:
                    if reg not in seen:
                        seen.append(reg)
        return tuple(seen)

    def _dst_ugpr_slot(self) -> int | None:
        """Operand index of the destination UR (matching cubit cr19 N-URF1 21/21 UDP rules)."""
        if not self.operands or self.base_op in _NO_GPR_DST_OPS:
            return None
        b = self.base_op.upper()
        if b in ("UISETP", "UFSETP", "UPLOP3"):
            return None
        if b == "ULOP3":
            if _extract_leading_upred(self.operands[0]) is not None or self.operands[0].strip().lstrip("!").upper() == "UPT":
                return 1 if len(self.operands) > 1 and _extract_leading_ugpr(self.operands[1]) is not None else None
            return 0 if _extract_leading_ugpr(self.operands[0]) is not None else None
        if b == "UIMNMX":
            if _extract_leading_upred(self.operands[0]) is not None or self.operands[0].strip().lstrip("!").upper() == "UPT":
                for idx, op in enumerate(self.operands):
                    if _extract_leading_ugpr(op) is not None:
                        return idx
                return None
            return 0 if _extract_leading_ugpr(self.operands[0]) is not None else None
        return 0 if _extract_leading_ugpr(self.operands[0]) is not None else None

    def dst_ugprs(self) -> tuple[int, ...]:
        """Uniform GPR (``URn``) indices written by this instruction."""
        didx = self._dst_ugpr_slot()
        if didx is None:
            return ()
        u0 = _extract_leading_ugpr(self.operands[didx])
        if u0 is None:
            return ()
        if (
            self.has_modifier("64")
            or self.has_modifier("U64")
            or self.has_modifier("S64")
            or self.has_modifier("WIDE")
            or (self.base_op.upper() == "CS2UR" and not self.has_modifier("32"))
        ):
            return (u0, u0 + 1) if u0 + 1 < 255 else (u0,)
        return (u0,)

    def src_ugprs(self) -> tuple[int, ...]:
        """Uniform GPR (``URn``) indices read by this instruction (including 64-bit pairs)."""
        if not self.operands:
            return ()
        didx = self._dst_ugpr_slot()
        b = self.base_op.upper()
        has_64_mod = self.has_modifier("64")
        is_tma_pair = b in _TMA_PAIR_OPS

        # For UIMAD.WIDE, ONLY the trailing non-predicate addend operand is a 64-bit UR pair
        wide_addend_idx: int | None = None
        if b == "UIMAD" and self.has_modifier("WIDE"):
            for op_i in range(len(self.operands) - 1, -1, -1):
                if didx is not None and op_i == didx:
                    continue
                if _is_upred_tok(self.operands[op_i]) or _is_pred_tok(self.operands[op_i]):
                    continue
                wide_addend_idx = op_i
                break

        seen: list[int] = []
        for idx, op in enumerate(self.operands):
            if didx is not None and idx == didx:
                continue
            desc_pair_bases = {int(m.group(1)) for m in _DESC_PAIR_UR_RE.finditer(op)}
            tma_bracket_bases = (
                {int(m.group(1)) for m in _BRACKET_UR_RE.finditer(op)} if is_tma_pair else set()
            )
            op_has_64 = ".64" in op
            is_direct_64 = has_64_mod and (b.startswith("U") or b == "SYNCS") and ("[" not in op)
            for m in _UGPR_RE.finditer(op):
                unum = int(m.group(1))
                if unum >= 255:
                    continue
                if unum not in seen:
                    seen.append(unum)
                expand_pair = (
                    unum % 2 == 0
                    and unum + 1 < 255
                    and (
                        unum in desc_pair_bases
                        or unum in tma_bracket_bases
                        or op_has_64
                        or is_direct_64
                        or (wide_addend_idx is not None and idx == wide_addend_idx)
                    )
                )
                if expand_pair and (unum + 1) not in seen:
                    seen.append(unum + 1)
        return tuple(seen)

    def _dst_pred_slots(self) -> tuple[int, ...]:
        """Operand indices that are vector predicate (``P0..P6``/``PT``) destinations."""
        if not self.operands:
            return ()
        b = self.base_op.upper()
        if b in _VPRED_DEF_OPS:
            return tuple(i for i in range(min(2, len(self.operands))) if _is_pred_tok(self.operands[i]))
        if b == "VOTE":
            if len(self.operands) >= 3 and _extract_leading_gpr(self.operands[0]) is not None:
                return (1,) if _is_pred_tok(self.operands[1]) else ()
            return (0,) if _is_pred_tok(self.operands[0]) else ()
        if b in _PRED_THEN_GPR_DST_OPS:
            return (0,) if _is_pred_tok(self.operands[0]) else ()
        if b in ("LOP3", "SYNCS"):
            return (0,) if _is_pred_tok(self.operands[0]) else ()
        if b in ("IADD3", "IADD"):
            if len(self.operands) >= 2 and _is_pred_tok(self.operands[1]):
                return tuple(i for i in (1, 2) if i < len(self.operands) and _is_pred_tok(self.operands[i]))
            return ()
        if b == "IMAD":
            if len(self.operands) >= 2 and _is_pred_tok(self.operands[1]):
                return (1,)
            return ()
        return ()

    def _dst_upred_slots(self) -> tuple[int, ...]:
        """Operand indices that are uniform predicate (``UP0..UP6``/``UPT``) destinations."""
        if not self.operands:
            return ()
        b = self.base_op.upper()
        if b in _UPRED_DEF_OPS_01:
            return tuple(i for i in range(min(2, len(self.operands))) if _is_upred_tok(self.operands[i]))
        if b in _UPRED_DEF_OPS_0:
            return (0,) if _is_upred_tok(self.operands[0]) else ()
        if b in ("UIADD3", "UIMAD", "ULEA"):
            if len(self.operands) >= 2 and _is_upred_tok(self.operands[1]):
                return tuple(i for i in (1, 2) if i < len(self.operands) and _is_upred_tok(self.operands[i]))
            return ()
        return ()

    def dst_preds(self) -> tuple[int, ...]:
        """Predicate (``P0..P6``) indices written by this instruction."""
        if not self.operands:
            return ()
        out: list[int] = []
        for idx in self._dst_pred_slots():
            p = _extract_leading_pred(self.operands[idx])
            if p is not None and p not in out:
                out.append(p)
        return tuple(out)

    def dst_upreds(self) -> tuple[int, ...]:
        """Uniform predicate (``UP0..UP6``) indices written by this instruction."""
        if not self.operands:
            return ()
        out: list[int] = []
        for idx in self._dst_upred_slots():
            up = _extract_leading_upred(self.operands[idx])
            if up is not None and up not in out:
                out.append(up)
        return tuple(out)

    def src_preds(self) -> tuple[int, ...]:
        """Predicate (``P0..P6``) indices read as guard or source operands."""
        seen: list[int] = []
        gp = self.guard_pred()
        if gp and gp[0].startswith("P") and gp[0] != "PT":
            seen.append(int(gp[0][1:]))
        dst_slots = set(self._dst_pred_slots())
        for idx, op in enumerate(self.operands):
            if idx in dst_slots:
                continue
            for m in _PRED_RE.finditer(op):
                p = int(m.group(1))
                if p not in seen:
                    seen.append(p)
        return tuple(seen)

    def src_upreds(self) -> tuple[int, ...]:
        """Uniform predicate (``UP0..UP6``) indices read as guard or source operands."""
        seen: list[int] = []
        gp = self.guard_pred()
        if gp and gp[0].startswith("UP") and gp[0] != "UPT":
            seen.append(int(gp[0][2:]))
        dst_slots = set(self._dst_upred_slots())
        for idx, op in enumerate(self.operands):
            if idx in dst_slots:
                continue
            for m in _UPRED_RE.finditer(op):
                up = int(m.group(1))
                if up not in seen:
                    seen.append(up)
        return tuple(seen)


@dataclass(frozen=True)
class BasicBlock:
    """CFG basic block spanning instruction indices ``[start, end)``."""

    id: int
    start: int
    end: int
    succ: tuple[int, ...] = ()
    pred: tuple[int, ...] = ()

    @property
    def insn_count(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True)
class NaturalLoop:
    """Natural loop identified via dominator back-edges."""

    header: int
    backedges: tuple[int, ...]
    body_insns: tuple[int, ...]
    start: int
    end: int
    depth: int = 1

    @property
    def insn_count(self) -> int:
        return len(self.body_insns)

    def contains(self, idx: int) -> bool:
        return idx in self.body_insns


@dataclass
class KernelIR:
    """Typed kernel representation over frozen SASS + CFG + natural loops."""

    name: str
    arch: str
    regcount: int | None
    shared_bytes: int
    directives: tuple[str, ...]
    insns: tuple[SassInsn, ...]
    blocks: tuple[BasicBlock, ...]
    loops: tuple[NaturalLoop, ...]
    raw_text: str
    tail: int = 0
    indirect_targets: tuple[int, ...] = ()
    labels: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.tail == 0 and self.insns:
            self.tail = len(self.insns)

    def block_of(self, idx: int) -> BasicBlock | None:
        for blk in self.blocks:
            if blk.start <= idx < blk.end:
                return blk
        return None

    def loop_of(self, idx: int) -> NaturalLoop | None:
        """Return innermost natural loop containing ``idx``, or None."""
        matches = [lp for lp in self.loops if lp.contains(idx)]
        if not matches:
            return None
        return max(matches, key=lambda lp: (lp.depth, -lp.insn_count))

    def hot_loop_ranges(self) -> list[tuple[int, int]]:
        return [(lp.start, lp.end) for lp in self.loops]


def _strip_comment(line: str) -> str:
    """Remove trailing ``//`` or ``#`` comments."""
    idx_slash = line.find("//")
    idx_hash = line.find("#")
    cut = len(line)
    if idx_slash != -1:
        cut = min(cut, idx_slash)
    if idx_hash != -1:
        cut = min(cut, idx_hash)
    return line[:cut]


def _parse_int_literal(text: str) -> int | None:
    s = text.strip()
    try:
        return int(s, 0)
    except ValueError:
        return None


def split_sass_kernels(text: str) -> dict[str, str]:
    """Split multi-kernel `.sass` text into ``{kernel_name: kernel_sass_text}``."""
    kernels: dict[str, str] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []
    header_lines: list[str] = []

    for line in text.splitlines():
        t = _strip_comment(line).strip()
        if t.startswith((".entry ", ".func ")):
            if cur_name is not None:
                kernels[cur_name] = "\n".join(cur_lines) + "\n"
            cur_name = t.split(None, 1)[1].strip()
            cur_lines = list(header_lines) + [line]
        elif t in (".endentry", ".endfunc") or t.startswith((".endentry ", ".endfunc ")):
            if cur_name is not None:
                cur_lines.append(line)
                kernels[cur_name] = "\n".join(cur_lines) + "\n"
                cur_name = None
                cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)
        elif t.startswith((".version", ".target", ".address_size", ";; era=")):
            header_lines.append(line)

    if cur_name is not None:
        kernels[cur_name] = "\n".join(cur_lines) + "\n"
    return kernels


def _parse_insn_line(
    idx: int,
    raw_line: str,
    body_text: str,
    pending_labels: list[str],
) -> SassInsn:
    """Parse one instruction line (after labels have been peeled off)."""
    s = body_text.strip()
    if s.endswith(";"):
        s = s[:-1].strip()

    ctrl: ControlWord | None = None
    is_frozen = False
    m_ctrl = _CTRL_RE.match(s)
    if m_ctrl:
        ctrl = parse_control_word(s)
        is_frozen = ctrl is not None
        s = m_ctrl.group(6).strip()

    guard: str | None = None
    m_guard = _GUARD_RE.match(s)
    if m_guard:
        guard = m_guard.group(1)
        s = m_guard.group(2).strip()

    parts = s.split(None, 1)
    opcode_full = parts[0] if parts else ""
    op_rest = parts[1].strip() if len(parts) > 1 else ""
    op_tokens = opcode_full.split(".")
    base_op = op_tokens[0] if op_tokens else ""
    modifiers = tuple(op_tokens[1:]) if len(op_tokens) > 1 else ()
    operands = _split_operands(op_rest)

    reuse_ops = tuple(op for op in operands if _REUSE_RE.search(op))
    return SassInsn(
        idx=idx,
        raw_line=raw_line,
        guard=guard,
        opcode_full=opcode_full,
        base_op=base_op,
        modifiers=modifiers,
        operands=operands,
        ctrl=ctrl,
        label_before=tuple(pending_labels),
        is_frozen=is_frozen,
        has_reuse=bool(reuse_ops),
        reuse_operands=reuse_ops,
    )


def analyze_cfg_python(
    insns: tuple[SassInsn, ...] | list[SassInsn],
    labels: dict[str, int],
    *,
    name: str = "",
) -> dict[str, Any]:
    """Pure-Python CFG + dominator natural-loop analyzer matching `cubit.cfg_analyze` schema."""
    n = len(insns)
    if n == 0:
        return {
            "name": name,
            "n_insns": 0,
            "tail": 0,
            "indirect_targets": [],
            "blocks": [],
            "loops": [],
        }

    addr2idx = {ins.addr: ins.idx for ins in insns}

    def resolve_target(ins: SassInsn) -> int | None:
        tgt = ins.branch_target_label()
        if tgt is None:
            return None
        if tgt in labels:
            return labels[tgt]
        val = _parse_int_literal(tgt)
        if val is not None and val in addr2idx:
            return addr2idx[val]
        return None

    # Trim dead tail (trailing NOPs and unconditional self-branches)
    tail = n
    while tail > 0:
        x = insns[tail - 1]
        is_self_bra = (
            x.base_op == "BRA"
            and not x.is_conditional_branch()
            and resolve_target(x) == tail - 1
        )
        if x.base_op == "NOP" or is_self_bra:
            tail -= 1
        else:
            break
    if tail == 0:
        tail = n

    def ends_path(i: int) -> bool:
        ins = insns[i]
        return (
            ins.base_op in ("BRA", "JMP", "BRX", "JMX", "BRXU", "JMXU", "EXIT", "RET")
            and not ins.is_conditional_branch()
        )

    named = [False] * n
    targets: dict[int, int | None] = {}
    for i in range(n):
        t = resolve_target(insns[i])
        targets[i] = t
        if t is not None and 0 <= t < n:
            named[t] = True

    indirect_targets = [i for i in range(1, tail) if ends_path(i - 1) and not named[i]]

    # Per-instruction successors
    ins_succ: list[list[int]] = [[] for _ in range(tail)]
    for i in range(tail):
        ins = insns[i]
        op = ins.base_op
        fall = i + 1 if i + 1 < tail else None
        t = targets.get(i)
        if t is not None and t >= tail:
            t = None
        if op in ("EXIT", "RET"):
            if ins.is_conditional_branch() and fall is not None:
                ins_succ[i].append(fall)
        elif op in ("BRA", "JMP"):
            if t is not None:
                ins_succ[i].append(t)
            if ins.is_conditional_branch() and fall is not None and fall not in ins_succ[i]:
                ins_succ[i].append(fall)
        elif op in ("BRX", "JMX", "BRXU", "JMXU"):
            for it in indirect_targets:
                if it not in ins_succ[i]:
                    ins_succ[i].append(it)
            if ins.is_conditional_branch() and fall is not None and fall not in ins_succ[i]:
                ins_succ[i].append(fall)
        elif op == "WARPSYNC" and ins.has_modifier("COLLECTIVE"):
            if fall is not None:
                ins_succ[i].append(fall)
            if t is not None and t not in ins_succ[i]:
                ins_succ[i].append(t)
        else:
            if fall is not None:
                ins_succ[i].append(fall)

    # Identify basic block leaders
    leaders: set[int] = {0}
    for it in indirect_targets:
        leaders.add(it)
    for i in range(tail):
        ins = insns[i]
        t = targets.get(i)
        if t is not None and t < tail:
            leaders.add(t)
        if ins.base_op in ("BRA", "JMP", "BRX", "JMX", "BRXU", "JMXU", "EXIT", "RET") or (
            ins.base_op == "WARPSYNC" and ins.has_modifier("COLLECTIVE")
        ):
            if i + 1 < tail:
                leaders.add(i + 1)

    sorted_leaders = sorted(leaders)
    start_to_bid = {s: bid for bid, s in enumerate(sorted_leaders)}
    num_blocks = len(sorted_leaders)

    block_ranges: list[tuple[int, int]] = []
    for bid, s in enumerate(sorted_leaders):
        e = sorted_leaders[bid + 1] if bid + 1 < num_blocks else tail
        block_ranges.append((s, e))

    b_succ: list[list[int]] = [[] for _ in range(num_blocks)]
    b_pred: list[list[int]] = [[] for _ in range(num_blocks)]
    for bid, (s, e) in enumerate(block_ranges):
        last = e - 1
        if last < s:
            continue
        for dst_i in ins_succ[last]:
            dst_bid = start_to_bid.get(dst_i)
            if dst_bid is not None and dst_bid not in b_succ[bid]:
                b_succ[bid].append(dst_bid)
                if bid not in b_pred[dst_bid]:
                    b_pred[dst_bid].append(bid)

    # Compute reachability from entry block 0
    reachable: set[int] = set()
    stack = [0]
    while stack:
        u = stack.pop()
        if u in reachable:
            continue
        reachable.add(u)
        stack.extend(b_succ[u])

    # Iterative dominator computation over reachable blocks
    all_reach = frozenset(reachable)
    dom: dict[int, set[int]] = {b: set(all_reach) for b in reachable}
    dom[0] = {0}
    changed = True
    while changed:
        changed = False
        for b in sorted(reachable):
            if b == 0:
                continue
            rpreds = [p for p in b_pred[b] if p in reachable]
            if not rpreds:
                continue
            new_dom = set.intersection(*(dom[p] for p in rpreds)) | {b}
            if new_dom != dom[b]:
                dom[b] = new_dom
                changed = True

    # Natural loops grouped by header block
    loops_by_header: dict[int, tuple[list[int], set[int]]] = {}
    for u in sorted(reachable):
        for h in b_succ[u]:
            if h in dom[u]:
                # Back-edge u -> h
                body_blocks = {h}
                work = [u]
                while work:
                    curr = work.pop()
                    if curr not in body_blocks:
                        body_blocks.add(curr)
                        for p in b_pred[curr]:
                            if p in reachable and p not in body_blocks:
                                work.append(p)
                if h not in loops_by_header:
                    loops_by_header[h] = ([], set())
                be_list, bset = loops_by_header[h]
                be_list.append(block_ranges[u][1] - 1)
                bset.update(body_blocks)

    raw_loops: list[dict[str, Any]] = []
    for h, (backedges, body_blocks) in loops_by_header.items():
        body_insns: list[int] = []
        for bid in sorted(body_blocks):
            s, e = block_ranges[bid]
            body_insns.extend(range(s, e))
        if not body_insns:
            continue
        raw_loops.append({
            "header": block_ranges[h][0],
            "backedges": sorted(set(backedges)),
            "body_insns": body_insns,
            "start": body_insns[0],
            "end": body_insns[-1] + 1,
            "depth": 1,
            "_bset": body_blocks,
        })

    # Compute nesting depth
    for lp in raw_loops:
        depth = 1
        for other in raw_loops:
            if other is not lp and lp["_bset"] < other["_bset"]:
                depth += 1
        lp["depth"] = depth

    for lp in raw_loops:
        del lp["_bset"]

    raw_loops.sort(key=lambda x: (x["start"], -len(x["body_insns"])))

    blocks_out = [
        {
            "id": bid,
            "start": block_ranges[bid][0],
            "end": block_ranges[bid][1],
            "succ": b_succ[bid],
            "pred": b_pred[bid],
        }
        for bid in range(num_blocks)
    ]

    return {
        "name": name,
        "n_insns": n,
        "tail": tail,
        "indirect_targets": indirect_targets,
        "blocks": blocks_out,
        "loops": raw_loops,
    }


def _cfg_dict_to_objects(
    cfg_dict: dict[str, Any],
) -> tuple[tuple[BasicBlock, ...], tuple[NaturalLoop, ...], int, tuple[int, ...]]:
    blocks = tuple(
        BasicBlock(
            id=int(b["id"]),
            start=int(b["start"]),
            end=int(b["end"]),
            succ=tuple(int(x) for x in b.get("succ", ())),
            pred=tuple(int(x) for x in b.get("pred", ())),
        )
        for b in cfg_dict.get("blocks", ())
    )
    loops_list: list[NaturalLoop] = []
    for lp in cfg_dict.get("loops", ()):
        start = int(lp["start"])
        end = int(lp["end"])
        raw_body = lp.get("body_insns")
        if isinstance(raw_body, (list, tuple)):
            body_insns = tuple(int(x) for x in raw_body)
        else:
            body_insns = tuple(range(start, end))
        raw_be = lp.get("backedges", ())
        if isinstance(raw_be, (list, tuple)):
            backedges = tuple(
                int(x[0]) if isinstance(x, (list, tuple)) and len(x) >= 1 else int(x)
                for x in raw_be
            )
        else:
            backedges = ()
        loops_list.append(
            NaturalLoop(
                header=int(lp["header"]),
                backedges=backedges,
                body_insns=body_insns,
                start=start,
                end=end,
                depth=int(lp.get("depth", 1)),
            )
        )
    tail = int(cfg_dict.get("tail", cfg_dict.get("n_insns", 0)))
    indirect = tuple(int(x) for x in cfg_dict.get("indirect_targets", ()))
    return blocks, tuple(loops_list), tail, indirect


def parse_frozen_sass(
    text: str,
    *,
    arch: str = "auto",
    cfg_reports: list[dict[str, Any]] | None = None,
) -> list[KernelIR]:
    """Parse one or more kernels from `cubit disassemble --frozen` SASS text."""
    cfg_by_name: dict[str, dict[str, Any]] = {}
    if cfg_reports:
        for rep in cfg_reports:
            if isinstance(rep, dict) and "name" in rep:
                cfg_by_name[str(rep["name"])] = rep

    inferred_arch = canonical_arch(arch)
    kernels: list[KernelIR] = []

    cur_name: str | None = None
    cur_raw: list[str] = []
    cur_directives: list[str] = []
    cur_regcount: int | None = None
    cur_max_reg: int | None = None
    cur_shared: int = 0
    cur_insns: list[SassInsn] = []
    cur_labels: dict[str, int] = {}
    pending_labels: list[str] = []

    def finalize_kernel() -> None:
        nonlocal cur_name, cur_raw, cur_directives, cur_regcount, cur_max_reg
        nonlocal cur_shared, cur_insns, cur_labels, pending_labels
        if cur_name is None:
            return
        insns_tuple = tuple(cur_insns)
        effective_regcount = cur_regcount
        if effective_regcount is None and cur_max_reg is not None:
            effective_regcount = cur_max_reg + 1

        cfg_dict = cfg_by_name.get(cur_name)
        if cfg_dict is None:
            cfg_dict = analyze_cfg_python(insns_tuple, cur_labels, name=cur_name)
        blocks, loops, tail, indirect = _cfg_dict_to_objects(cfg_dict)

        kernels.append(
            KernelIR(
                name=cur_name,
                arch=inferred_arch,
                regcount=effective_regcount,
                shared_bytes=cur_shared,
                directives=tuple(cur_directives),
                insns=insns_tuple,
                blocks=blocks,
                loops=loops,
                raw_text="\n".join(cur_raw) + "\n",
                tail=tail if insns_tuple else 0,
                indirect_targets=indirect,
                labels=dict(cur_labels),
            )
        )
        cur_name = None
        cur_raw = []
        cur_directives = []
        cur_regcount = None
        cur_max_reg = None
        cur_shared = 0
        cur_insns = []
        cur_labels = {}
        pending_labels = []

    for raw_line in text.splitlines():
        stripped_raw = raw_line.strip()
        if stripped_raw.startswith(";; era=sm100") and inferred_arch in ("auto", "unknown"):
            inferred_arch = "sm_103a"
            continue

        clean = _strip_comment(raw_line).strip()
        if not clean:
            if cur_name is not None:
                cur_raw.append(raw_line)
            continue

        if clean.startswith(".target "):
            if inferred_arch in ("auto", "unknown"):
                tgt = clean.split(None, 1)[1].strip().rstrip(";").split(",")[0].strip()
                inferred_arch = canonical_arch(tgt)
            continue
        if clean.startswith((".version ", ".address_size ")):
            continue

        if clean.startswith((".entry ", ".func ")):
            finalize_kernel()
            cur_name = clean.split(None, 1)[1].strip()
            cur_raw = [raw_line]
            continue

        if clean in (".endentry", ".endfunc") or clean.startswith((".endentry ", ".endfunc ")):
            if cur_name is not None:
                cur_raw.append(raw_line)
                finalize_kernel()
            continue

        if cur_name is None:
            # Tolerate headerless snippet as an anonymous kernel
            if _CTRL_RE.match(clean) or _LABEL_ONLY_RE.match(clean) or clean.endswith(";"):
                cur_name = "<anonymous>"
                cur_raw = []
            else:
                continue

        cur_raw.append(raw_line)

        # Standalone label (check before directives since labels can start with `.L_`)
        m_lbl_only = _LABEL_ONLY_RE.match(clean)
        if m_lbl_only:
            pending_labels.append(m_lbl_only.group(1))
            continue

        # Inline label + instruction (not a directive and not `[B...:R.:W.:.:S..]`)
        m_inline_lbl = None
        if not clean.startswith("["):
            m_inline_lbl = _INLINE_LABEL_RE.match(clean)
        if m_inline_lbl:
            lbl_name, rest = m_inline_lbl.group(1), m_inline_lbl.group(2)
            pending_labels.append(lbl_name)
            clean = rest.strip()
            if not clean:
                continue

        # In-kernel directives
        if clean.startswith("."):
            cur_directives.append(clean)
            dclean = clean.rstrip(";").strip()
            if dclean.startswith(".regcount "):
                val = _parse_int_literal(dclean.split(None, 1)[1])
                if val is not None:
                    cur_regcount = val
            elif dclean.startswith(".maxreg "):
                val = _parse_int_literal(dclean.split(None, 1)[1])
                if val is not None and cur_regcount is None:
                    cur_regcount = val
            elif dclean.startswith(".reg "):
                m_reg = _REG_RANGE_RE.match(dclean)
                if m_reg:
                    lo = int(m_reg.group(1))
                    hi = int(m_reg.group(2)) if m_reg.group(2) is not None else lo
                    cur_max_reg = max(cur_max_reg or 0, hi)
            elif dclean.startswith(".shared"):
                m_sh = _SHARED_RE.match(dclean)
                if m_sh:
                    sz = _parse_int_literal(m_sh.group(1))
                    if sz is not None:
                        cur_shared += sz
            continue

        # Instruction line
        idx = len(cur_insns)
        for lbl in pending_labels:
            cur_labels[lbl] = idx
        insn = _parse_insn_line(idx, raw_line, clean, pending_labels)
        pending_labels = []
        cur_insns.append(insn)

    finalize_kernel()
    return kernels


def parse_frozen_sass_file(
    path: str | Path,
    *,
    arch: str = "auto",
    cfg_reports: list[dict[str, Any]] | None = None,
) -> list[KernelIR]:
    """Read and parse a `.sass` / `.frozen.sass` file from disk."""
    p = Path(path)
    return parse_frozen_sass(p.read_text(encoding="utf-8"), arch=arch, cfg_reports=cfg_reports)


def analyze_cfg_text_python(sass_text: str) -> list[dict[str, Any]]:
    """Run pure-Python CFG analysis over all kernels in ``sass_text``."""
    kernels = parse_frozen_sass(sass_text)
    out: list[dict[str, Any]] = []
    for k in kernels:
        out.append({
            "name": k.name,
            "n_insns": len(k.insns),
            "tail": k.tail,
            "indirect_targets": list(k.indirect_targets),
            "blocks": [
                {
                    "id": b.id,
                    "start": b.start,
                    "end": b.end,
                    "succ": list(b.succ),
                    "pred": list(b.pred),
                }
                for b in k.blocks
            ],
            "loops": [
                {
                    "header": lp.header,
                    "backedges": list(lp.backedges),
                    "body_insns": list(lp.body_insns),
                    "start": lp.start,
                    "end": lp.end,
                    "depth": lp.depth,
                }
                for lp in k.loops
            ],
        })
    return out


def compute_gpr_liveness(
    kernel: KernelIR,
    *,
    ignore_cs2r_hi_def: bool = False,
) -> tuple[list[set[int]], list[set[int]], int]:
    """Iterative backward GPR liveness over ``kernel.blocks``.

    Returns ``(live_in, live_out, peak_live_r)`` indexed by instruction index.
    When ``ignore_cs2r_hi_def=True``, 64-bit ``CS2R Rd, SR`` is modeled as only
    intentionally defining ``Rd`` (not ``Rd+1``) so callers can detect whether
    ``Rd+1`` was live across the ``CS2R`` and silently clobbered!
    """
    n = len(kernel.insns)
    if n == 0:
        return [], [], 0

    uses: list[set[int]] = []
    defs: list[set[int]] = []
    for ins in kernel.insns:
        u = set(ins.src_gprs())
        d = set(ins.dst_gprs())
        if ignore_cs2r_hi_def and ins.base_op == "CS2R" and not ins.has_modifier("32") and d:
            d = {min(d)}
        # Guarded instructions conditionally overwrite -> conservatively do not kill prior defs
        if ins.guard is not None:
            gp = ins.guard_pred()
            if gp is not None and gp[0] not in ("PT", "UPT"):
                d = set()
        uses.append(u)
        defs.append(d)

    num_b = len(kernel.blocks)
    if num_b == 0:
        return [set() for _ in range(n)], [set() for _ in range(n)], 0

    # Block summaries (use_b, def_b)
    b_use: list[set[int]] = [set() for _ in range(num_b)]
    b_def: list[set[int]] = [set() for _ in range(num_b)]
    for blk in kernel.blocks:
        u_acc: set[int] = set()
        d_acc: set[int] = set()
        for i in range(blk.start, blk.end):
            u_acc |= uses[i] - d_acc
            d_acc |= defs[i]
        b_use[blk.id] = u_acc
        b_def[blk.id] = d_acc

    b_in: list[set[int]] = [set() for _ in range(num_b)]
    b_out: list[set[int]] = [set() for _ in range(num_b)]
    changed = True
    while changed:
        changed = False
        for blk in reversed(kernel.blocks):
            out_s: set[int] = set()
            for s in blk.succ:
                if 0 <= s < num_b:
                    out_s |= b_in[s]
            in_s = b_use[blk.id] | (out_s - b_def[blk.id])
            if out_s != b_out[blk.id] or in_s != b_in[blk.id]:
                b_out[blk.id] = out_s
                b_in[blk.id] = in_s
                changed = True

    live_in: list[set[int]] = [set() for _ in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    peak = 0
    for blk in kernel.blocks:
        curr = set(b_out[blk.id])
        for i in range(blk.end - 1, blk.start - 1, -1):
            live_out[i] = set(curr)
            # Peak includes registers simultaneously live at output + written by insn
            raw_defs = set(kernel.insns[i].dst_gprs())
            curr_in = uses[i] | (curr - defs[i])
            live_in[i] = set(curr_in)
            peak = max(peak, len(curr_in), len(curr | raw_defs))
            curr = curr_in

    return live_in, live_out, peak


# ---------------------------------------------------------------------------
# Blackwell 64-bit Little-Endian `desc[URk]` L2 Cache Policy Bitfield Helpers
# (Notes #004, #008, #021; blackwell-isa/docs/DESC_UR_AND_E0M3_SILICON_2026-12-07.md)
# ---------------------------------------------------------------------------
# Layout:
#   UR{k}   (even, bits[31:0])  = 0x00000000 (URZ)
#   UR{k+1} (odd,  bits[63:32]) = policy high word carrying bits[63:52]:
#       0x10f00000 -> evict-unchanged (1.0)
#       0x12f00000 -> evict-first     (1.0)
#       0x14f00000 -> evict-last      (1.0)
#       0x16f00000 -> evict-normal    (1.0)

DESC_POLICY_EVICT_UNCHANGED = 0x10F00000
DESC_POLICY_EVICT_FIRST = 0x12F00000
DESC_POLICY_EVICT_LAST = 0x14F00000
DESC_POLICY_EVICT_NORMAL = 0x16F00000

DESC_POLICY_BY_MODE: dict[str, int] = {
    "evict-unchanged": DESC_POLICY_EVICT_UNCHANGED,
    "evict-first": DESC_POLICY_EVICT_FIRST,
    "evict-last": DESC_POLICY_EVICT_LAST,
    "evict-normal": DESC_POLICY_EVICT_NORMAL,
}

_POLICY_TOP8_TO_NAME: dict[int, str] = {
    0x10: "evict-unchanged",
    0x12: "evict-first",
    0x14: "evict-last",
    0x16: "evict-normal",
    # Address-range mode (bit 59 = 1 -> top8 + 0x08)
    0x18: "evict-unchanged",
    0x1A: "evict-first",
    0x1C: "evict-last",
    0x1E: "evict-normal",
}

_POLICY_TAG12_TOP_TO_NAME: dict[int, str] = {
    0x10: "evict-unchanged",
    0x12: "evict-first",
    0x14: "evict-last",
    0x16: "evict-normal",
}

_DESC_IMM_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")


def _parse_desc_imm(tok: str) -> int | None:
    s = tok.strip()
    if not _DESC_IMM_RE.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def classify_desc_policy_hi_word(val: int) -> str | None:
    """Classify a 32-bit Blackwell ``desc[UR]`` high word (``bits[63:32]``) to policy name."""
    if val < 0x10000000 or val > 0x1FFFFFFF:
        return None
    top8 = (val >> 24) & 0xFF
    name = _POLICY_TOP8_TO_NAME.get(top8)
    if name is None:
        return None
    # Fractional policies (bit 27 == 0) have low 20 bits == 0
    if (top8 & 0x08) == 0 and (val & 0x000FFFFF) != 0:
        return None
    return name


def analyze_desc_ur_policies(
    kernel: KernelIR,
) -> tuple[dict[int, tuple[str, int, int]], dict[int, tuple[str, int, int]]]:
    """Decode Blackwell ``desc[URk]`` L2 policy pair initializations in ``kernel``.

    Returns ``(valid_policies, swapped_policies)``:
    - ``valid_policies``: maps even base ``k`` -> ``(policy_name, hi_word, insn_idx)``
      where the ODD high-word register ``UR{k+1}`` holds a valid L2 policy word.
    - ``swapped_policies``: maps even base ``k`` -> ``(policy_name, word, insn_idx)``
      where an L2 policy high word was mistakenly written to the EVEN low-word register
      ``UR{k}`` (leaving ``UR{k+1}`` without a valid policy -> silent hardware no-op!).
    """
    valid: dict[int, tuple[str, int, int]] = {}
    swapped: dict[int, tuple[str, int, int]] = {}
    # Track ptxas createpolicy pre-shift 12-bit tags (e.g. UMOV UR7, 0x160; ULOP3 ...; USHF.L.U32 UR7, UR7, 0x14, URZ)
    pre_shift_tags: dict[int, tuple[str, int]] = {}

    for ins in kernel.insns:
        op = ins.base_op.upper()
        dsts = ins.dst_ugprs()
        if not dsts:
            continue

        if op in ("UMOV", "ULOP3", "UIADD3") and len(ins.operands) >= 2:
            matched_hi: tuple[str, int] | None = None
            matched_tag: tuple[str, int] | None = None
            for operand in ins.operands[1:]:
                v = _parse_desc_imm(operand)
                if v is None:
                    continue
                pname = classify_desc_policy_hi_word(v)
                if pname is not None:
                    matched_hi = (pname, v)
                    break
                # Pre-shift 12-bit createpolicy tag (0x100..0x16f)
                if 0x100 <= v <= 0x16F and ((v >> 4) in _POLICY_TAG12_TOP_TO_NAME):
                    matched_tag = (_POLICY_TAG12_TOP_TO_NAME[v >> 4], v)

            if matched_hi is not None:
                pname, val = matched_hi
                for u in dsts:
                    pre_shift_tags.pop(u, None)
                    if u % 2 == 1:
                        valid[u - 1] = (pname, val, ins.idx)
                    else:
                        swapped[u] = (pname, val, ins.idx)
            elif matched_tag is not None:
                for u in dsts:
                    pre_shift_tags[u] = matched_tag
            elif op == "ULOP3":
                # Propagate createpolicy tag across ULOP3.LUT UR7, UR7, 0xf, UR6, 0xf8, !UPT
                inherited: tuple[str, int] | None = None
                for su in ins.src_ugprs():
                    if su in pre_shift_tags:
                        inherited = pre_shift_tags[su]
                        break
                if inherited is not None:
                    for u in dsts:
                        pre_shift_tags[u] = inherited
                else:
                    for u in dsts:
                        pre_shift_tags.pop(u, None)
            else:
                for u in dsts:
                    pre_shift_tags.pop(u, None)

        elif op == "USHF" and ins.has_modifier("L") and len(ins.operands) >= 4:
            # ptxas lowering: USHF.L.U32 UR7, UR7, 0x14, URZ (shifts 12-bit tag into bits[31:20])
            shift_amt = None
            for operand in ins.operands[1:]:
                v = _parse_desc_imm(operand)
                if v == 0x14:
                    shift_amt = v
                    break
            inherited = None
            if shift_amt == 0x14:
                for su in ins.src_ugprs():
                    if su in pre_shift_tags:
                        inherited = pre_shift_tags[su]
                        break
            if inherited is not None:
                pname, tag = inherited
                val = ((tag | 0xF) if (tag & 0xF) == 0 else tag) << 20
                for u in dsts:
                    pre_shift_tags.pop(u, None)
                    if u % 2 == 1:
                        valid[u - 1] = (pname, val, ins.idx)
                    else:
                        swapped[u] = (pname, val, ins.idx)
            else:
                for u in dsts:
                    pre_shift_tags.pop(u, None)
        else:
            for u in dsts:
                pre_shift_tags.pop(u, None)

    # An even base with a valid odd high word is NOT swapped
    for k_even in list(swapped.keys()):
        if k_even in valid:
            del swapped[k_even]

    return valid, swapped

