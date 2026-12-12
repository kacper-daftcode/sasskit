"""MegaVM `.nvlop` Tasklet Builder & ABI Lowering (`T14`).

Compiles a `.cubin` (extracting target ``__device__`` symbol via
``cubit.disassemble_frozen``) OR `.sass` source text into raw 128-bit Blackwell
``sm_103a`` tasklet bytes compliant with the NVL-OS MegaVM ABI:

1. Replaces ``EXIT`` with ``RET.ABS.NODEC R20 0x0 ;`` (or ``RET.REL.NODEC R20, 0x0 ;``
   when ``ret_mode="rel"``) carrying ``[B012345:R-:W-:-:S05]`` (``wait_mask=0x3F``).
2. Safely strips trailing ``NOP`` / dead fallthrough words without breaking live
   branch target labels, and guarantees an unconditional terminating ``RET`` / ``BRA``.
3. Verifies all constant-bank reads against the ``V2_CONST_BANK_VIOLATION`` whitelist
   (``c[0x0][0x0..0x28]``, ``c[0x0][0x358]``, ``c[0x0][0x35c]``, ``c[0x0][0x37c]``).
4. Assembles raw 128-bit tasklet bytes via ``cubit.asm_standalone``, patching canonical
   128-bit encodings for ``RET.ABS.NODEC R20 0x0`` and ``SYNCS.CCTL.IV`` verified by
   ``nvl-verify/src/lib.rs``.
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.backend.fatbin import ELF_MAGIC, parse_elf64_sections
from sasskit.ir.model import (
    ControlWord,
    KernelIR,
    SassInsn,
    parse_frozen_sass,
    split_sass_kernels,
)
from sasskit.rewrite.pipeline import format_insn_line

# ---------------------------------------------------------------------------
# Canonical Blackwell sm_103a 128-Bit Instruction & Control-Word Constants
# ---------------------------------------------------------------------------

# Control word bits inside word_hi (bits 41..57 inclusive = 17 bits):
#   stall[41:45] | yield[45] | wr_bar[46:49] | rd_bar[49:52] | wait_mask[52:58]
CTRL_HI_MASK = 0x1FFFF << 41
STALL_SHIFT = 41
YIELD_SHIFT = 45
WR_BAR_SHIFT = 46
RD_BAR_SHIFT = 49
WAIT_MASK_SHIFT = 52
WAIT_MASK_ALL = 0x3F

# Verified canonical 128-bit fast-path encodings in `nvl-verify/src/lib.rs:233-290`:
#   RET.ABS.NODEC R20 0x0  (guard in bits 12..15 of word_lo; 7 = unconditional PT)
RET_ABS_NODEC_LO_BASE = 0x00000000_14000950
RET_ABS_NODEC_HI_BASE = 0x00000000_03E00000
RET_ABS_NODEC_LO_MASK = 0xFFFFFFFF_FFFF0FFF
HI_PAYLOAD_MASK = 0x000001FF_FFFFFFFF

#   SYNCS.CCTL.IV [Ra+URZ+imm]
SYNCS_CCTL_IV_LO_OPCODE = 0x09B1
SYNCS_CCTL_IV_HI_BASE = 0x00000000_080000FF

#   NOP (unconditional: lo=0x7918, hi payload=0)
NOP_LO_OPCODE = 0x0918

# V2_CONST_BANK_VIOLATION whitelist (`nvl-verify/src/lib.rs:647-652`)
ALLOWED_CONST_BANK0_OFFSETS = frozenset({0x358, 0x35C, 0x37C})
ALLOWED_CONST_BANK0_RANGE = (0x0, 0x28)

_CONST_MEM_RE = re.compile(
    r"c\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\[\s*([^\]]+)\s*\]",
    re.IGNORECASE,
)
_SYNCS_IV_RE = re.compile(
    r"^SYNCS\.CCTL\.IV\s*\[\s*R(\d+)\s*\+\s*URZ\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\]$",
    re.IGNORECASE,
)
_HEX_TARGET_RE = re.compile(r"\b(0x[0-9a-fA-F]+)\b")
_PURE_INT_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$", re.IGNORECASE)

DEFAULT_RET_CTRL = ControlWord(
    wait_mask=WAIT_MASK_ALL,
    read_bar=None,
    write_bar=None,
    yield_flag=False,
    stall=5,
)


class NvlopBuildError(ValueError):
    """Base error raised during MegaVM `.nvlop` tasklet lowering or assembly."""


class ConstBankViolationError(NvlopBuildError):
    """Raised when a tasklet reads constant memory outside the MegaVM whitelist."""

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        summary = "; ".join(
            f"{v['pc']} {v['operand']}" for v in violations[:5]
        )
        super().__init__(
            f"V2_CONST_BANK_VIOLATION ({len(violations)} forbidden read(s)): {summary}"
        )


# ---------------------------------------------------------------------------
# 128-Bit Word & Control-Word Bit Helpers
# ---------------------------------------------------------------------------


def unpack_word_u64(raw: bytes | bytearray, insn_idx: int) -> tuple[int, int]:
    """Read little-endian ``(word_lo, word_hi)`` for instruction ``insn_idx``."""
    off = insn_idx * 16
    return struct.unpack_from("<QQ", raw, off)


def pack_word_u64(raw: bytearray, insn_idx: int, word_lo: int, word_hi: int) -> None:
    """Write little-endian ``(word_lo, word_hi)`` for instruction ``insn_idx``."""
    off = insn_idx * 16
    struct.pack_into("<QQ", raw, off, word_lo & 0xFFFFFFFF_FFFFFFFF, word_hi & 0xFFFFFFFF_FFFFFFFF)


def unpack_ctrl_hi(word_hi: int) -> ControlWord:
    """Extract Blackwell 17-bit scheduling control word from ``word_hi``."""
    stall = (word_hi >> STALL_SHIFT) & 0xF
    yield_flag = bool((word_hi >> YIELD_SHIFT) & 1)
    wr_raw = (word_hi >> WR_BAR_SHIFT) & 0x7
    rd_raw = (word_hi >> RD_BAR_SHIFT) & 0x7
    wait_mask = (word_hi >> WAIT_MASK_SHIFT) & 0x3F
    return ControlWord(
        wait_mask=wait_mask,
        read_bar=None if rd_raw >= 6 else rd_raw,
        write_bar=None if wr_raw >= 6 else wr_raw,
        yield_flag=yield_flag,
        stall=stall,
    )


def pack_ctrl_hi(word_hi: int, ctrl: ControlWord) -> int:
    """Replace the 17-bit control-word fields in ``word_hi`` with ``ctrl``."""
    base = word_hi & ~CTRL_HI_MASK
    wr = 7 if ctrl.write_bar is None else (ctrl.write_bar & 0x7)
    rd = 7 if ctrl.read_bar is None else (ctrl.read_bar & 0x7)
    return (
        base
        | ((ctrl.stall & 0xF) << STALL_SHIFT)
        | ((1 if ctrl.yield_flag else 0) << YIELD_SHIFT)
        | (wr << WR_BAR_SHIFT)
        | (rd << RD_BAR_SHIFT)
        | ((ctrl.wait_mask & 0x3F) << WAIT_MASK_SHIFT)
    )


def _guard_str_to_bits(guard: str | None) -> int:
    """Convert ``None`` / ``@PT`` / ``@Pn`` / ``@!Pn`` into 4-bit Blackwell guard field."""
    if not guard:
        return 7
    g = guard.strip()
    if g.startswith("@"):
        g = g[1:]
    neg = g.startswith("!")
    if neg:
        g = g[1:]
    g_up = g.upper()
    if g_up == "PT":
        return 15 if neg else 7
    if g_up.startswith("P") and g_up[1:].isdigit():
        p = int(g_up[1:])
        if 0 <= p <= 6:
            return p | (8 if neg else 0)
    raise NvlopBuildError(f"Unsupported RET guard predicate: {guard!r}")


def _guard_bits_to_prefix(guard_bits: int) -> str:
    if guard_bits == 7:
        return ""
    neg = bool(guard_bits & 8)
    p = guard_bits & 7
    pname = "PT" if p == 7 else f"P{p}"
    return f"@{'!' if neg else ''}{pname} "


def encode_ret_abs_nodec(
    *,
    guard: str | None = None,
    ctrl: ControlWord | None = None,
) -> bytes:
    """Encode canonical 128-bit ``RET.ABS.NODEC R20 0x0`` accepted by ``nvl-verify``."""
    gbits = _guard_str_to_bits(guard)
    lo = RET_ABS_NODEC_LO_BASE | ((gbits & 0xF) << 12)
    hi = pack_ctrl_hi(RET_ABS_NODEC_HI_BASE, ctrl or DEFAULT_RET_CTRL)
    return struct.pack("<QQ", lo, hi)


def is_ret_abs_nodec(word_lo: int, word_hi: int) -> bool:
    """Return True if ``(word_lo, word_hi)`` matches canonical ``RET.ABS.NODEC R20 0x0``."""
    return (
        (word_lo & RET_ABS_NODEC_LO_MASK) == RET_ABS_NODEC_LO_BASE
        and (word_hi & HI_PAYLOAD_MASK) == RET_ABS_NODEC_HI_BASE
    )


def decode_ret_abs_nodec(word_lo: int, word_hi: int) -> tuple[str, ControlWord]:
    """Decode canonical ``RET.ABS.NODEC R20 0x0`` word to ``(sass_body, ControlWord)``."""
    gbits = (word_lo >> 12) & 0xF
    prefix = _guard_bits_to_prefix(gbits)
    return f"{prefix}RET.ABS.NODEC R20 0x0", unpack_ctrl_hi(word_hi)


def encode_syncs_cctl_iv(
    ra: int,
    imm: int = 0,
    *,
    ctrl: ControlWord | None = None,
) -> bytes:
    """Encode canonical 128-bit ``SYNCS.CCTL.IV [Ra+URZ+imm]`` accepted by ``nvl-verify``."""
    lo = (
        SYNCS_CCTL_IV_LO_OPCODE
        | (7 << 12)
        | ((ra & 0xFF) << 24)
        | ((imm & 0xFFFFFF) << 40)
    )
    eff_ctrl = ctrl or ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=False, stall=5)
    hi = pack_ctrl_hi(SYNCS_CCTL_IV_HI_BASE, eff_ctrl)
    return struct.pack("<QQ", lo, hi)


def is_syncs_cctl_iv(word_lo: int, word_hi: int) -> bool:
    """Return True if ``(word_lo, word_hi)`` matches ``SYNCS.CCTL.IV [Ra+URZ+imm]``."""
    return (
        (word_lo & 0xFFF) == SYNCS_CCTL_IV_LO_OPCODE
        and (word_hi & HI_PAYLOAD_MASK) == SYNCS_CCTL_IV_HI_BASE
    )


def decode_syncs_cctl_iv(word_lo: int, word_hi: int) -> tuple[str, ControlWord]:
    """Decode canonical ``SYNCS.CCTL.IV`` word to ``(sass_body, ControlWord)``."""
    ra = (word_lo >> 24) & 0xFF
    imm = (word_lo >> 40) & 0xFFFFFF
    return f"SYNCS.CCTL.IV [R{ra}+URZ+0x{imm:x}]", unpack_ctrl_hi(word_hi)


def is_nop_word(word_lo: int, word_hi: int) -> bool:
    """Return True if ``(word_lo, word_hi)`` is a Blackwell ``NOP`` instruction."""
    return (
        (word_lo & RET_ABS_NODEC_LO_MASK) == NOP_LO_OPCODE
        and (word_hi & HI_PAYLOAD_MASK) == 0
    )


# ---------------------------------------------------------------------------
# Builder Config & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class NvlopBuildConfig:
    """Configuration for MegaVM `.nvlop` tasklet lowering & assembly."""

    name: str
    version: str = "1.0.0"
    arch: str = "sm_103a"
    max_regs: int = 168
    max_uregs: int = 255
    ret_mode: str = "abs"  # "abs" | "rel" | "any"
    strict_tma_sfi: bool = False
    symbol: str | None = None

    def __post_init__(self) -> None:
        self.arch = canonical_arch(self.arch)
        self.ret_mode = self.ret_mode.strip().lower()
        if self.ret_mode not in ("abs", "rel", "any"):
            raise ValueError(
                f"Invalid ret_mode {self.ret_mode!r}; expected 'abs', 'rel', or 'any'"
            )
        if not (1 <= self.max_regs <= 255):
            raise ValueError(f"max_regs must be in 1..255, got {self.max_regs}")
        if not (1 <= self.max_uregs <= 255):
            raise ValueError(f"max_uregs must be in 1..255, got {self.max_uregs}")


@dataclass
class NvlopBuildResult:
    """Result of compiling a `.cubin` or `.sass` into MegaVM tasklet SASS bytes."""

    config: NvlopBuildConfig
    raw_sass: bytes
    sass_text: str
    n_insns: int
    code_bytes: int
    sass_sha256: str
    lowered_exits: int = 0
    stripped_trailing_nops: int = 0
    const_bank_violations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.config.name,
            "version": self.config.version,
            "arch": self.config.arch,
            "max_regs": self.config.max_regs,
            "max_uregs": self.config.max_uregs,
            "ret_mode": self.config.ret_mode,
            "strict_tma_sfi": self.config.strict_tma_sfi,
            "n_insns": self.n_insns,
            "code_bytes": self.code_bytes,
            "sass_sha256": self.sass_sha256,
            "lowered_exits": self.lowered_exits,
            "stripped_trailing_nops": self.stripped_trailing_nops,
            "const_bank_violations": list(self.const_bank_violations),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Constant-Bank Whitelist Verification (`V2_CONST_BANK_VIOLATION`)
# ---------------------------------------------------------------------------


def is_const_mem_allowed(bank: int, inner_expr: str) -> tuple[bool, int | None]:
    """Check whether ``c[bank][inner_expr]`` is whitelisted by MegaVM V2."""
    expr = inner_expr.strip()
    if bank != 0:
        return False, None
    if not _PURE_INT_RE.match(expr):
        # Dynamic register/UR indexing or offset expression is forbidden
        return False, None
    offset = int(expr, 0)
    lo_rng, hi_rng = ALLOWED_CONST_BANK0_RANGE
    allowed = (lo_rng <= offset <= hi_rng) or (offset in ALLOWED_CONST_BANK0_OFFSETS)
    return allowed, offset


def check_const_bank_whitelist(insns: tuple[SassInsn, ...] | list[SassInsn]) -> list[dict[str, Any]]:
    """Verify every constant-bank operand against ``V2_CONST_BANK_VIOLATION`` whitelist."""
    violations: list[dict[str, Any]] = []
    for ins in insns:
        for operand in ins.operands:
            for match in _CONST_MEM_RE.finditer(operand):
                bank = int(match.group(1), 0)
                inner = match.group(2).strip()
                allowed, offset = is_const_mem_allowed(bank, inner)
                if not allowed:
                    violations.append({
                        "rule": "V2_CONST_BANK_VIOLATION",
                        "insn_idx": ins.idx,
                        "pc": f"0x{ins.addr:x}",
                        "operand": match.group(0),
                        "bank": bank,
                        "offset": offset,
                        "raw_expr": inner,
                        "detail": (
                            f"Forbidden constant-bank read {match.group(0)} on "
                            f"`{ins.opcode_full}` (allowed: c[0x0][0x0..0x28], 0x358, 0x35c, 0x37c)"
                        ),
                    })
    return violations


# ---------------------------------------------------------------------------
# Raw 128-Bit Disassembly <-> Directive Assembly Round-Trip Helpers
# ---------------------------------------------------------------------------


def _extract_text_section(cubin_bytes: bytes, kernel_name: str) -> bytes:
    """Extract raw ``.text.<kernel_name>`` bytes from an ELF64 cubin."""
    sections = parse_elf64_sections(cubin_bytes)
    exact_name = f".text.{kernel_name}"
    for sec in sections:
        if sec.name == exact_name:
            return cubin_bytes[sec.sh_offset : sec.sh_offset + sec.sh_size]
    for sec in sections:
        if sec.name.startswith(".text.") and kernel_name in sec.name:
            return cubin_bytes[sec.sh_offset : sec.sh_offset + sec.sh_size]
    for sec in sections:
        if sec.name.startswith(".text."):
            return cubin_bytes[sec.sh_offset : sec.sh_offset + sec.sh_size]
    raise NvlopBuildError(f"No .text section found in assembled cubin for kernel {kernel_name!r}")


def _make_ret_operand_str(ret_mode: str) -> tuple[str, tuple[str, ...]]:
    if ret_mode == "rel":
        return "RET.REL.NODEC", ("R20", "0x0")
    return "RET.ABS.NODEC", ("R20 0x0",)


def _ensure_wrapped_entry(sass_text: str, name: str, max_regs: int) -> str:
    """Ensure ``sass_text`` has ``.entry <name> ... .endentry`` framing for ``cubit``."""
    stripped_lines = [ln.strip() for ln in sass_text.splitlines() if ln.strip()]
    has_entry = any(ln.startswith((".entry ", ".func ")) for ln in stripped_lines)
    if has_entry:
        return sass_text
    reg_hi = max(15, min(max_regs - 1, 254))
    body_lines = [f"    {ln}" for ln in sass_text.splitlines() if ln.strip()]
    return (
        f".entry {name}\n"
        f"    .reg R0-R{reg_hi}\n"
        + "\n".join(body_lines)
        + "\n.endentry\n"
    )


def _select_kernel_text(sass_text: str, symbol: str | None) -> str:
    """Select one target kernel from multi-kernel SASS text."""
    kmap = split_sass_kernels(sass_text)
    if not kmap:
        return sass_text
    if symbol is None:
        return next(iter(kmap.values()))
    if symbol in kmap:
        return kmap[symbol]
    matches = [k for k in kmap if symbol in k]
    if len(matches) == 1:
        return kmap[matches[0]]
    if len(matches) > 1:
        # Prefer shortest match (closest to exact demangled name)
        matches.sort(key=len)
        return kmap[matches[0]]
    raise NvlopBuildError(
        f"Symbol {symbol!r} not found in SASS kernels: {sorted(kmap.keys())}"
    )


def _referenced_labels(insns: list[SassInsn]) -> set[str]:
    refs: set[str] = set()
    for ins in insns:
        tgt = ins.branch_target_label()
        if tgt:
            refs.add(tgt)
    return refs


def _is_self_branch(ins: SassInsn, idx: int, labels: dict[str, int]) -> bool:
    if ins.base_op.upper() != "BRA" or ins.is_conditional_branch():
        return False
    tgt = ins.branch_target_label()
    if tgt is None:
        return False
    if tgt in labels and labels[tgt] == idx:
        return True
    try:
        return int(tgt, 0) == idx * 16
    except ValueError:
        return False


def assemble_tasklet_sass_text(
    sass_text: str,
    *,
    arch: str = "sm_103a",
    kernel_name: str = "tasklet",
    max_regs: int = 168,
    config: dict[str, Any] | None = None,
    bridge: CubitBridge | None = None,
    force_ret_wait_mask: bool = False,
) -> bytes:
    """Assemble directive-format SASS (supporting ``RET.ABS.NODEC`` and ``SYNCS.CCTL.IV``) into raw 128-bit bytes."""
    br = bridge or CubitBridge()
    canon_arch = canonical_arch(arch)
    wrapped = _ensure_wrapped_entry(sass_text, kernel_name, max_regs)
    kernels = parse_frozen_sass(wrapped, arch=canon_arch)
    if not kernels:
        raise NvlopBuildError("No instructions found in tasklet SASS input")
    kern = kernels[0]
    target_name = kern.name

    # Build sanitized assembly text replacing RET.ABS.NODEC / SYNCS.CCTL.IV with 1:1 placeholders
    ret_abs_patches: dict[int, tuple[str | None, ControlWord | None]] = {}
    syncs_iv_patches: dict[int, tuple[int, int, ControlWord | None]] = {}
    ret_rel_indices: set[int] = set()

    out_lines: list[str] = [f".entry {target_name}"]
    for d in kern.directives:
        out_lines.append(f"    {d}")
    if not any(d.startswith((".reg ", ".regcount ", ".maxreg ")) for d in kern.directives):
        reg_hi = max(15, min(max_regs - 1, 254))
        out_lines.append(f"    .reg R0-R{reg_hi}")

    for idx, ins in enumerate(kern.insns):
        for lbl in ins.label_before:
            out_lines.append(f"{lbl}:")

        op_up = ins.opcode_full.upper()
        if op_up == "RET.ABS.NODEC" or (ins.base_op.upper() == "RET" and ins.has_modifier("ABS")):
            ret_abs_patches[idx] = (ins.guard, ins.ctrl)
            placeholder_ctrl = ins.ctrl
            out_lines.append(
                format_insn_line(
                    placeholder_ctrl,
                    ins.guard,
                    "RET.REL.NODEC",
                    ("R20", "0x0"),
                    indent="    ",
                )
            )
            continue

        if ins.base_op.upper() == "RET":
            ret_rel_indices.add(idx)

        body_no_ctrl = f"{ins.opcode_full} {', '.join(ins.operands)}".strip()
        m_syncs = _SYNCS_IV_RE.match(body_no_ctrl)
        if m_syncs:
            ra = int(m_syncs.group(1))
            imm = int(m_syncs.group(2), 0)
            syncs_iv_patches[idx] = (ra, imm, ins.ctrl)
            out_lines.append(format_insn_line(ins.ctrl, None, "NOP", (), indent="    "))
            continue

        out_lines.append(
            format_insn_line(
                ins.ctrl,
                ins.guard,
                ins.opcode_full,
                ins.operands,
                indent="    ",
            )
        )

    out_lines.append(".endentry")
    asm_src = "\n".join(out_lines) + "\n"

    cubin_bytes, _meta = br.asm_standalone(asm_src, config=config, arch=canon_arch)
    raw = bytearray(_extract_text_section(cubin_bytes, target_name))
    expected_bytes = len(kern.insns) * 16

    # Trim trailing alignment NOP padding appended by ELF emitter if present
    while len(raw) > expected_bytes:
        last_idx = (len(raw) // 16) - 1
        lo, hi = unpack_word_u64(raw, last_idx)
        if is_nop_word(lo, hi):
            del raw[-16:]
        else:
            break

    if len(raw) != expected_bytes:
        raise NvlopBuildError(
            f"Assembled text length {len(raw)}B does not match {len(kern.insns)} instructions ({expected_bytes}B)"
        )

    # Patch canonical 128-bit encodings for RET.ABS.NODEC and SYNCS.CCTL.IV
    for idx, (guard, orig_ctrl) in ret_abs_patches.items():
        _cur_lo, cur_hi = unpack_word_u64(raw, idx)
        ctrl = orig_ctrl if orig_ctrl is not None else unpack_ctrl_hi(cur_hi)
        if force_ret_wait_mask:
            ctrl = ControlWord(
                wait_mask=WAIT_MASK_ALL,
                read_bar=ctrl.read_bar,
                write_bar=ctrl.write_bar,
                yield_flag=ctrl.yield_flag if ctrl.stall < 12 else False,
                stall=max(ctrl.stall, 5),
            )
        word = encode_ret_abs_nodec(guard=guard, ctrl=ctrl)
        raw[idx * 16 : (idx + 1) * 16] = word

    for idx, (ra, imm, orig_ctrl) in syncs_iv_patches.items():
        _cur_lo, cur_hi = unpack_word_u64(raw, idx)
        ctrl = orig_ctrl if orig_ctrl is not None else unpack_ctrl_hi(cur_hi)
        raw[idx * 16 : (idx + 1) * 16] = encode_syncs_cctl_iv(ra, imm, ctrl=ctrl)

    if force_ret_wait_mask:
        for idx in ret_rel_indices:
            lo, hi = unpack_word_u64(raw, idx)
            hi |= WAIT_MASK_ALL << WAIT_MASK_SHIFT
            pack_word_u64(raw, idx, lo, hi)

    return bytes(raw)


def disassemble_raw_tasklet(
    raw_sass: bytes,
    *,
    arch: str = "sm_103a",
    name: str = "tasklet",
    include_ctrl: bool = True,
    regcount: int | None = None,
    bridge: CubitBridge | None = None,
) -> str:
    """Disassemble raw 128-bit Blackwell tasklet bytes into directive-format SASS text.

    Reconstructs symbolic ``L_0x<addr>:`` labels for in-bounds ``BRA``/``BSSY`` targets
    and decodes ``RET.ABS.NODEC`` and ``SYNCS.CCTL.IV`` alongside ``cubit.to_sass``.
    """
    if not raw_sass or len(raw_sass) % 16 != 0:
        raise NvlopBuildError(
            f"Raw tasklet bytes length {len(raw_sass)} must be non-empty multiple of 16"
        )
    br = bridge or CubitBridge()
    canon_arch = canonical_arch(arch)
    br.select_table(canon_arch)
    mod = br._mod
    if mod is None or not hasattr(mod, "to_sass"):
        raise NvlopBuildError("cubit PyO3 module with `to_sass` is required to disassemble raw SASS")

    n_insns = len(raw_sass) // 16
    code_bytes = len(raw_sass)
    decoded_rows: list[tuple[str, ControlWord]] = []
    label_targets: set[int] = set()

    for idx in range(n_insns):
        addr = idx * 16
        lo, hi = unpack_word_u64(raw_sass, idx)
        if is_ret_abs_nodec(lo, hi):
            text, ctrl = decode_ret_abs_nodec(lo, hi)
        elif is_syncs_cctl_iv(lo, hi):
            text, ctrl = decode_syncs_cctl_iv(lo, hi)
        else:
            text = str(mod.to_sass(lo, hi, addr=addr)).strip()
            ctrl = unpack_ctrl_hi(hi)

        # Detect in-bounds numeric branch targets on BRA/BSSY so labels survive re-assembly
        stripped = text
        if stripped.startswith("@"):
            parts = stripped.split(None, 1)
            stripped = parts[1] if len(parts) > 1 else ""
        op_base = stripped.split(None, 1)[0].split(".")[0].upper() if stripped else ""
        if op_base in ("BRA", "BSSY"):
            matches = list(_HEX_TARGET_RE.finditer(text))
            if matches:
                last_m = matches[-1]
                tgt_addr = int(last_m.group(1), 16)
                if 0 <= tgt_addr < code_bytes and tgt_addr % 16 == 0:
                    tgt_idx = tgt_addr // 16
                    label_targets.add(tgt_idx)
                    text = text[: last_m.start()] + f"L_0x{tgt_addr:x}" + text[last_m.end() :]

        decoded_rows.append((text, ctrl))

    lines: list[str] = [f".entry {name}"]
    if regcount is not None:
        lines.append(f"    .regcount {int(regcount)}")
    for idx, (text, ctrl) in enumerate(decoded_rows):
        if idx in label_targets:
            lines.append(f"L_0x{idx * 16:x}:")
        if include_ctrl:
            lines.append(f"    {ctrl.format()} {text} ;")
        else:
            lines.append(f"    {text} ;")
    lines.append(".endentry")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Public Builder Entrypoint (`build_tasklet_sass`)
# ---------------------------------------------------------------------------


def build_tasklet_sass(
    source: bytes | str | Path,
    config: NvlopBuildConfig,
    *,
    bridge: CubitBridge | None = None,
    fail_on_const_violation: bool = True,
    enforce_ret_drain: bool = True,
    schedule_unfrozen: bool = True,
) -> NvlopBuildResult:
    """Lower a `.cubin` or `.sass` into MegaVM-ABI compliant raw 128-bit tasklet bytes.

    Args:
        source: Either `.cubin` bytes, a ``Path`` to a `.cubin`/`.sass` file, or `.sass` text.
        config: :class:`NvlopBuildConfig` specifying target arch, register envelope, and ``ret_mode``.
        bridge: Optional :class:`CubitBridge` instance.
        fail_on_const_violation: If True, raise :class:`ConstBankViolationError` on any
            constant-bank access outside the MegaVM V2 whitelist.
        enforce_ret_drain: If True, ensure every ``RET`` carries ``wait_mask=0x3F``.
        schedule_unfrozen: If True and input contains unfrozen instructions, schedule via
            ``cubit`` with ``sync_classes=True, wait_policy=True, sched2=True, sched2_lat="sm103a"``.
    """
    br = bridge or CubitBridge()
    warnings: list[str] = []

    # 1. Resolve input (.cubin vs .sass source text)
    if isinstance(source, Path):
        raw_in = source.read_bytes()
        if raw_in[:4] == ELF_MAGIC:
            source_is_cubin = True
            cubin_bytes = raw_in
            sass_in = ""
        else:
            source_is_cubin = False
            cubin_bytes = b""
            sass_in = raw_in.decode("utf-8")
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw_in = bytes(source)
        if raw_in[:4] == ELF_MAGIC:
            source_is_cubin = True
            cubin_bytes = raw_in
            sass_in = ""
        else:
            source_is_cubin = False
            cubin_bytes = b""
            sass_in = raw_in.decode("utf-8")
    else:
        maybe_path = Path(source)
        if "\n" not in source and len(source) < 512 and maybe_path.is_file():
            raw_in = maybe_path.read_bytes()
            if raw_in[:4] == ELF_MAGIC:
                source_is_cubin = True
                cubin_bytes = raw_in
                sass_in = ""
            else:
                source_is_cubin = False
                cubin_bytes = b""
                sass_in = raw_in.decode("utf-8")
        else:
            source_is_cubin = False
            cubin_bytes = b""
            sass_in = source

    if source_is_cubin:
        kmap = br.disassemble_frozen(
            cubin_bytes,
            kernel=config.symbol,
            arch=config.arch,
        )
        if not kmap:
            raise NvlopBuildError(
                f"No kernels found when disassembling cubin (symbol={config.symbol!r})"
            )
        if config.symbol and config.symbol in kmap:
            sass_in = kmap[config.symbol]
        elif config.symbol:
            matches = [k for k in kmap if config.symbol in k]
            if not matches:
                raise NvlopBuildError(
                    f"Symbol {config.symbol!r} not found in cubin kernels: {sorted(kmap.keys())}"
                )
            sass_in = kmap[sorted(matches, key=len)[0]]
        else:
            sass_in = next(iter(kmap.values()))
    else:
        sass_in = _select_kernel_text(sass_in, config.symbol)

    wrapped = _ensure_wrapped_entry(sass_in, config.name, config.max_regs)
    kernels = parse_frozen_sass(wrapped, arch=config.arch)
    if not kernels:
        raise NvlopBuildError("Could not parse any SASS kernel from input")
    kern: KernelIR = kernels[0]

    # 2. Check V2 constant-bank whitelist before assembly
    const_viols = check_const_bank_whitelist(kern.insns)
    if const_viols and fail_on_const_violation:
        raise ConstBankViolationError(const_viols)

    # 3. Strip trailing NOPs & unreachable trailing self-branches safely
    insns = list(kern.insns)
    ref_labels = _referenced_labels(insns)
    stripped_nops = 0
    while insns:
        last_idx = len(insns) - 1
        last = insns[-1]
        is_trailing_nop = last.base_op.upper() == "NOP"
        is_dead_self_bra = _is_self_branch(last, last_idx, kern.labels)
        if not (is_trailing_nop or is_dead_self_bra):
            break
        # Never drop an instruction carrying a referenced branch target label
        if any(lbl in ref_labels for lbl in last.label_before):
            break
        insns.pop()
        if is_trailing_nop:
            stripped_nops += 1

    # 4. MegaVM ABI Lowering: EXIT -> RET.{ABS,REL}.NODEC R20 0x0 with [B012345:R-:W-:-:S05]
    ret_op, ret_ops = _make_ret_operand_str(config.ret_mode)
    lowered_exits = 0
    has_unfrozen = False
    lowered_lines: list[str] = [f".entry {config.name}"]

    # Preserve non-regcount directives safely (filter out param directives that aren't needed for raw tasklets)
    for d in kern.directives:
        lowered_lines.append(f"    {d}")
    if not any(d.startswith((".reg ", ".regcount ", ".maxreg ")) for d in kern.directives):
        reg_hi = max(15, min(config.max_regs - 1, 254))
        lowered_lines.append(f"    .reg R0-R{reg_hi}")

    has_any_ret = False
    last_is_uncond_term = False

    for ins in insns:
        for lbl in ins.label_before:
            lowered_lines.append(f"{lbl}:")

        base_up = ins.base_op.upper()
        if base_up == "EXIT":
            lowered_exits += 1
            has_any_ret = True
            last_is_uncond_term = ins.guard is None
            lowered_lines.append(
                format_insn_line(DEFAULT_RET_CTRL, ins.guard, ret_op, ret_ops, indent="    ")
            )
            continue

        if base_up == "RET":
            has_any_ret = True
            last_is_uncond_term = ins.guard is None
            cur_ctrl = ins.ctrl
            if enforce_ret_drain:
                if cur_ctrl is None:
                    new_ctrl = DEFAULT_RET_CTRL
                else:
                    new_ctrl = ControlWord(
                        wait_mask=WAIT_MASK_ALL,
                        read_bar=cur_ctrl.read_bar,
                        write_bar=cur_ctrl.write_bar,
                        yield_flag=cur_ctrl.yield_flag if cur_ctrl.stall < 12 else False,
                        stall=max(cur_ctrl.stall, 5),
                    )
            else:
                new_ctrl = cur_ctrl
                if new_ctrl is None:
                    has_unfrozen = True

            # Normalize RET mode if requested (abs/rel)
            if config.ret_mode == "abs":
                out_op, out_ops = "RET.ABS.NODEC", ("R20 0x0",)
            elif config.ret_mode == "rel":
                out_op, out_ops = "RET.REL.NODEC", ("R20", "0x0")
            else:
                out_op, out_ops = ins.opcode_full, ins.operands
            lowered_lines.append(
                format_insn_line(new_ctrl, ins.guard, out_op, out_ops, indent="    ")
            )
            continue

        if ins.ctrl is None:
            has_unfrozen = True

        last_is_uncond_term = base_up == "BRA" and not ins.is_conditional_branch()
        lowered_lines.append(
            format_insn_line(
                ins.ctrl,
                ins.guard,
                ins.opcode_full,
                ins.operands,
                indent="    ",
            )
        )

    # Guarantee no V3_MISSING_RET / V3_FALLTHROUGH_END dead fallthrough
    if not has_any_ret or not last_is_uncond_term:
        lowered_lines.append(
            format_insn_line(DEFAULT_RET_CTRL, None, ret_op, ret_ops, indent="    ")
        )
        warnings.append(
            f"Appended terminating `{ret_op} {' '.join(ret_ops)}` to prevent code-slot fallthrough."
        )

    lowered_lines.append(".endentry")
    lowered_sass_text = "\n".join(lowered_lines) + "\n"

    # 5. Assemble to raw 128-bit Blackwell tasklet bytes
    sched_cfg: dict[str, Any] | None = None
    if has_unfrozen and schedule_unfrozen:
        sched_cfg = {
            "sync_classes": True,
            "wait_policy": True,
            "sched2": True,
            "sched2_lat": "sm103a",
        }

    raw_sass = assemble_tasklet_sass_text(
        lowered_sass_text,
        arch=config.arch,
        kernel_name=config.name,
        max_regs=config.max_regs,
        config=sched_cfg,
        bridge=br,
        force_ret_wait_mask=enforce_ret_drain,
    )

    # Re-render final frozen SASS text so caller sees exact scheduled words
    final_sass_text = (
        disassemble_raw_tasklet(
            raw_sass,
            arch=config.arch,
            name=config.name,
            include_ctrl=True,
            bridge=br,
        )
        if has_unfrozen
        else lowered_sass_text
    )

    return NvlopBuildResult(
        config=config,
        raw_sass=raw_sass,
        sass_text=final_sass_text,
        n_insns=len(raw_sass) // 16,
        code_bytes=len(raw_sass),
        sass_sha256=hashlib.sha256(raw_sass).hexdigest(),
        lowered_exits=lowered_exits,
        stripped_trailing_nops=stripped_nops,
        const_bank_violations=const_viols,
        warnings=warnings,
    )


__all__ = [
    "ALLOWED_CONST_BANK0_OFFSETS",
    "ALLOWED_CONST_BANK0_RANGE",
    "CTRL_HI_MASK",
    "DEFAULT_RET_CTRL",
    "NOP_LO_OPCODE",
    "RD_BAR_SHIFT",
    "RET_ABS_NODEC_HI_BASE",
    "RET_ABS_NODEC_LO_BASE",
    "STALL_SHIFT",
    "SYNCS_CCTL_IV_HI_BASE",
    "SYNCS_CCTL_IV_LO_OPCODE",
    "WAIT_MASK_ALL",
    "WAIT_MASK_SHIFT",
    "WR_BAR_SHIFT",
    "YIELD_SHIFT",
    "ConstBankViolationError",
    "NvlopBuildConfig",
    "NvlopBuildError",
    "NvlopBuildResult",
    "assemble_tasklet_sass_text",
    "build_tasklet_sass",
    "check_const_bank_whitelist",
    "decode_ret_abs_nodec",
    "decode_syncs_cctl_iv",
    "disassemble_raw_tasklet",
    "encode_ret_abs_nodec",
    "encode_syncs_cctl_iv",
    "is_const_mem_allowed",
    "is_nop_word",
    "is_ret_abs_nodec",
    "is_syncs_cctl_iv",
    "pack_ctrl_hi",
    "pack_word_u64",
    "unpack_ctrl_hi",
    "unpack_word_u64",
]
