"""RD11 BB-SM120/BB-B300 & RD12 GG-P3A: L0 I$ & ``PC % 128`` Loop-Header Alignment Pass (``pc128-loop-align``).

Analyzes backward-branch hot loops on Blackwell:
- **SM120 / SM120a / SM121a**: ``4 KiB`` L0 I$ + I-Buffer spill boundary at
  ``4,336 B - (PC % 128)`` (``64 KiB/TPC`` L1 I$).
- **SM103a / SM100a (B300)**: ``6 KiB`` L0 I$ spill boundary at
  ``5,888 B - (PC % 128)`` under legal ``BRA [>=S04]`` (``32 KiB/TPC`` L1 I$).

Detects two silicon cliffs per backward-branch hot loop:
1. **L0 I$ overflow**: ``len(body_insns) * 16 > l0_base_bytes - (header_pc % 128)`` ->
   emits structured alignment / code-size advisory (never degrades L0 further).
2. **``PC % 128 in {0x60, 0x70}`` 128 B fetch-line header crossing**:
   - Computes exact RD11 W=1 crossing penalty ``max(0, 3 - sum(S_i))`` across the
     ``r_head = (128 - (PC % 128)) // 16`` header instruction(s) before the 128 B boundary
     (``2`` insns for ``0x60``, ``1`` insn for ``0x70``).
   - Enforces the RD12 GG-P3A **RAW-stall guard**: NEVER pads RAW-stalled loops
     (``mean_body_stall > 2.5`` regresses ``-5.96%`` if blindly padded!).
   - In ``pad`` mode (default), when NOP budget and enclosing-loop / kernel I$ budgets
     permit and no PC-sensitive/opaque ``__raw__`` ops block offset shifts, inserts
     ``1`` (for ``0x70``) or ``2`` (for ``0x60``) pre-header ``NOP`` instruction(s)
     BEFORE the loop header label(s) so ``header_pc % 128`` aligns cleanly to ``0x00``
     (and adjusts any absolute hex branch offsets if present; symbolic labels re-resolve
     automatically).
   - In ``safe`` / ``advisory`` mode (or whenever fail-closed guards / budgets block
     padding), emits a zero-mutation alignment advisory (``applied=False``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import ControlWord, KernelIR
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    try_encode,
)

_PC_SENSITIVE_OPS = frozenset({
    "CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC",
    "BSSY", "PBK", "PCNT",
})
_BRANCH_OPS = frozenset({"BRA", "JMP"})
_TARGET_SHIFT_OPS = _BRANCH_OPS | frozenset({"BSSY", "PBK", "PCNT", "WARPSYNC"})
_CROSSING_OFFSETS = frozenset({0x60, 0x70})
_INSN_BYTES = 16
_SM120_L0_BYTES = 4336
_SM120_L1_BYTES = 65536
_SM103A_L0_BYTES = 5888
_SM103A_L1_BYTES = 32768
_ABS_HEX_TARGET_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_SIGNED_NUM_TARGET_RE = re.compile(r"^[+-](?:0x[0-9a-fA-F]+|\d+)$")
_DEC_TARGET_RE = re.compile(r"^\d+$")


@dataclass(frozen=True)
class _LoopSpan:
    header: int
    start: int
    end: int
    body_insns: tuple[int, ...]
    backedges: tuple[int, ...]
    depth: int


def _icache_limits(arch: str) -> tuple[int, int]:
    """Return ``(l0_base_bytes, l1_bytes)`` for canonical Blackwell ``arch``."""
    canon = canonical_arch(arch)
    if canon in ("sm_103a", "sm_100a"):
        return (_SM103A_L0_BYTES, _SM103A_L1_BYTES)
    return (_SM120_L0_BYTES, _SM120_L1_BYTES)


def _collect_backward_branch_loops(kernel: KernelIR) -> list[_LoopSpan]:
    """Collect natural loops plus any irreducible backward-BRA loops, deduplicated by header."""
    by_header: dict[int, _LoopSpan] = {}
    for lp in kernel.loops:
        prev = by_header.get(lp.header)
        if prev is None:
            by_header[lp.header] = _LoopSpan(
                header=lp.header,
                start=lp.start,
                end=lp.end,
                body_insns=lp.body_insns,
                backedges=lp.backedges,
                depth=lp.depth,
            )
        else:
            merged_body = tuple(sorted(set(prev.body_insns) | set(lp.body_insns)))
            merged_be = tuple(sorted(set(prev.backedges) | set(lp.backedges)))
            by_header[lp.header] = _LoopSpan(
                header=lp.header,
                start=min(prev.start, lp.start),
                end=max(prev.end, lp.end),
                body_insns=merged_body,
                backedges=merged_be,
                depth=max(prev.depth, lp.depth),
            )

    # Fallback: detect raw backward BRA/JMP edges not already represented as natural loops
    active_end = kernel.tail if kernel.tail > 0 else len(kernel.insns)
    for ins in kernel.insns[:active_end]:
        if ins.guard == "@!PT" or ins.base_op.upper() not in _BRANCH_OPS or not ins.operands:
            continue
        tgt_tok = ins.operands[-1].strip()
        tgt_idx = kernel.labels.get(tgt_tok)
        if tgt_idx is None and _ABS_HEX_TARGET_RE.match(tgt_tok):
            tgt_addr = int(tgt_tok, 16)
            if tgt_addr % _INSN_BYTES == 0:
                cand_idx = tgt_addr // _INSN_BYTES
                if 0 <= cand_idx < active_end:
                    tgt_idx = cand_idx
        if tgt_idx is not None and tgt_idx <= ins.idx and tgt_idx not in by_header:
            body = tuple(range(tgt_idx, ins.idx + 1))
            by_header[tgt_idx] = _LoopSpan(
                header=tgt_idx,
                start=tgt_idx,
                end=ins.idx + 1,
                body_insns=body,
                backedges=(ins.idx,),
                depth=1,
            )

    return sorted(by_header.values(), key=lambda lp: (lp.header, -len(lp.body_insns)))


def _scan_branch_targets(kernel: KernelIR) -> tuple[bool, list[tuple[int, int]]]:
    """Inspect branch, reconvergence, and ``WARPSYNC.COLLECTIVE`` targets; return ``(all_adjustable, [(insn_idx, abs_hex_addr), ...])``."""
    abs_hex_branches: list[tuple[int, int]] = []
    for ins in kernel.insns:
        op_up = ins.base_op.upper()
        if op_up not in _TARGET_SHIFT_OPS:
            continue
        if op_up == "WARPSYNC":
            if not ins.has_modifier("COLLECTIVE"):
                continue
            if not ins.operands:
                return (False, [])
        elif not ins.operands:
            continue
        tgt = ins.operands[-1].strip()
        if tgt in kernel.labels:
            continue
        if op_up in ("BSSY", "PBK", "PCNT"):
            # Numeric or unresolved reconvergence / break / continue target -> fail closed
            return (False, [])
        if _ABS_HEX_TARGET_RE.match(tgt):
            addr = int(tgt, 16)
            if op_up == "WARPSYNC" and addr % _INSN_BYTES != 0:
                return (False, [])
            abs_hex_branches.append((ins.idx, addr))
            continue
        if _SIGNED_NUM_TARGET_RE.match(tgt) or _DEC_TARGET_RE.match(tgt):
            # Relative signed or ambiguous decimal offset -> fail closed to advisory mode
            return (False, [])
        # Symbolic label outside kernel.labels (e.g. external/unresolved) -> fail closed
        return (False, [])
    return (True, abs_hex_branches)


class Pc128LoopAlignPass:
    """Analyze L0 I$ overflow & align high-IPC ``PC % 128 in {0x60, 0x70}`` loop headers."""

    name: str = "pc128-loop-align"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_120a", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        mode: str = "pad",
        max_pad_nops: int = 2,
        max_total_nops: int = 8,
        max_mean_stall: float = 2.5,
        bridge: CubitBridge | None = None,
    ) -> None:
        norm = (mode or "pad").strip().lower()
        if norm not in ("pad", "safe", "advisory"):
            raise ValueError(
                f"Unsupported pc128-loop-align mode `{mode}`; expected 'pad', 'safe', or 'advisory'."
            )
        self.mode = norm
        self.max_pad_nops = max(0, int(max_pad_nops))
        self.max_total_nops = max(0, int(max_total_nops))
        self.max_mean_stall = float(max_mean_stall)
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []

        canon = canonical_arch(kernel.arch)
        if canon not in ("auto", "unknown") and canon not in self.supported_archs:
            return []

        loops = _collect_backward_branch_loops(kernel)
        if not loops:
            return []

        l0_base_bytes, l1_bytes = _icache_limits(kernel.arch)
        has_pc_sensitive = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in kernel.insns)
        has_opaque_raw = "__raw__" in kernel.raw_text.lower() or any(
            ins.base_op.lower().startswith("__raw__") for ins in kernel.insns
        )
        branches_adjustable, abs_hex_branches = _scan_branch_targets(kernel)
        nop_encodable = try_encode(self.bridge, "NOP", kernel.arch)

        pad_globally_safe = (
            self.mode == "pad"
            and not has_pc_sensitive
            and not has_opaque_raw
            and branches_adjustable
            and nop_encodable
        )

        kernel_base_bytes = (kernel.tail if kernel.tail > 0 else len(kernel.insns)) * _INSN_BYTES
        cumulative_shift_bytes = 0
        total_nops_used = 0
        # Track additional bytes inserted inside each loop body (when inner loops are padded)
        extra_body_bytes: dict[int, int] = {lp.header: 0 for lp in loops}
        eff_pc_mod_by_header: dict[int, int] = {}
        sites: list[Site] = []

        for lp in loops:
            orig_pc = (
                kernel.insns[lp.header].addr
                if 0 <= lp.header < len(kernel.insns)
                else lp.header * _INSN_BYTES
            )
            eff_pc = orig_pc + cumulative_shift_bytes
            pc_mod = eff_pc % 128
            body_bytes = len(lp.body_insns) * _INSN_BYTES + extra_body_bytes[lp.header]
            l0_limit = max(128, l0_base_bytes - pc_mod)
            l0_overflow = body_bytes > l0_limit

            crossing_header = (
                pc_mod in _CROSSING_OFFSETS
                and (pc_mod + body_bytes) > 128
                and len(lp.body_insns) >= 2
            )

            r_head = (128 - pc_mod) // _INSN_BYTES if crossing_header else 0
            head_insns = [
                kernel.insns[lp.header + j]
                for j in range(r_head)
                if 0 <= lp.header + j < len(kernel.insns)
            ]
            head_stall_sum = sum(
                (x.ctrl.stall if x.ctrl is not None else 1) for x in head_insns
            )
            w1_penalty = max(0, 3 - head_stall_sum) if crossing_header else 0

            body_for_ipc = [
                kernel.insns[i]
                for i in lp.body_insns
                if kernel.insns[i].base_op.upper() not in ("BRA", "JMP", "ISETP", "UISETP")
            ]
            if body_for_ipc:
                mean_stall = sum(
                    (x.ctrl.stall if x.ctrl is not None else 1) for x in body_for_ipc
                ) / len(body_for_ipc)
            else:
                mean_stall = 1.0
            raw_stalled = mean_stall > self.max_mean_stall

            # Flag high-IPC crossing loops (W=1 penalty > 0 or short W=4 crossing loop <= 16 insns)
            high_ipc_crossing = (
                crossing_header
                and not raw_stalled
                and (w1_penalty > 0 or len(lp.body_insns) <= 16)
            )

            if not l0_overflow and not crossing_header:
                continue

            action = "advisory"
            pad_nops = 0
            advisory_reason = "l0_icache_overflow"
            target_pc_mod = pc_mod

            if crossing_header:
                if raw_stalled:
                    advisory_reason = "raw_stalled_skip"
                elif not high_ipc_crossing:
                    advisory_reason = "no_crossing_penalty"
                else:
                    needed_nops = (128 - pc_mod) // _INSN_BYTES
                    needed_bytes = needed_nops * _INSN_BYTES
                    if self.mode != "pad":
                        advisory_reason = "safe_mode"
                    elif not pad_globally_safe:
                        advisory_reason = (
                            "pc_sensitive_or_raw"
                            if (has_pc_sensitive or has_opaque_raw)
                            else "unadjustable_branch_or_nop"
                        )
                    elif needed_nops > self.max_pad_nops or (
                        total_nops_used + needed_nops > self.max_total_nops
                    ):
                        advisory_reason = "nop_budget_exceeded"
                    elif (
                        kernel_base_bytes + cumulative_shift_bytes + needed_bytes > l1_bytes
                        and kernel_base_bytes <= l1_bytes
                    ):
                        advisory_reason = "kernel_l1_icache_budget"
                    else:
                        # Check enclosing outer loops so inner padding never pushes outer loop over L0/L1
                        outer_budget_ok = True
                        for outer in loops:
                            if outer.header != lp.header and lp.header in outer.body_insns:
                                outer_body = (
                                    len(outer.body_insns) * _INSN_BYTES
                                    + extra_body_bytes[outer.header]
                                )
                                outer_pc_mod = eff_pc_mod_by_header.get(
                                    outer.header,
                                    (
                                        kernel.insns[outer.header].addr % 128
                                        if 0 <= outer.header < len(kernel.insns)
                                        else (outer.header * _INSN_BYTES) % 128
                                    ),
                                )
                                outer_l0 = max(128, l0_base_bytes - outer_pc_mod)
                                if outer_body <= outer_l0 and (outer_body + needed_bytes) > outer_l0:
                                    outer_budget_ok = False
                                    break
                                if outer_body <= l1_bytes and (outer_body + needed_bytes) > l1_bytes:
                                    outer_budget_ok = False
                                    break
                        if not outer_budget_ok:
                            advisory_reason = "outer_loop_icache_budget"
                        else:
                            action = "pad_nop"
                            pad_nops = needed_nops
                            advisory_reason = "aligned_preheader_nop"
                            cumulative_shift_bytes += needed_bytes
                            total_nops_used += needed_nops
                            target_pc_mod = (eff_pc + needed_bytes) % 128
                            for outer in loops:
                                if outer.header != lp.header and lp.header in outer.body_insns:
                                    extra_body_bytes[outer.header] += needed_bytes

            # Recompute post-alignment L0 overflow status when padded
            eff_pc_mod_by_header[lp.header] = target_pc_mod
            post_l0_limit = max(128, l0_base_bytes - target_pc_mod)
            post_l0_overflow = body_bytes > post_l0_limit

            if action == "pad_nop":
                detail = (
                    f"Insert {pad_nops} pre-header NOP(s) before loop [{lp.start}, {lp.end}) "
                    f"header insn[{lp.header}] to align PC%128 {pc_mod:#x} -> {target_pc_mod:#x} "
                    f"(w1_penalty=+{w1_penalty}c/it, mean_stall={mean_stall:.2f}, "
                    f"body={body_bytes} B, L0_limit={l0_limit}->{post_l0_limit} B)."
                )
            else:
                parts: list[str] = []
                if l0_overflow:
                    parts.append(
                        f"L0 I$ overflow ({body_bytes} B > {l0_limit} B = {l0_base_bytes} - {pc_mod:#x})"
                    )
                if crossing_header:
                    parts.append(
                        f"PC%128=={pc_mod:#x} crossing (w1_penalty=+{w1_penalty}c/it, "
                        f"mean_stall={mean_stall:.2f}, reason={advisory_reason})"
                    )
                detail = (
                    f"Advisory for loop [{lp.start}, {lp.end}) header insn[{lp.header}]: "
                    + "; ".join(parts)
                    + "."
                )

            sites.append(
                Site(
                    insn_idx=lp.header,
                    end_idx=lp.end,
                    detail=detail,
                    metadata={
                        "action": action,
                        "reason": advisory_reason,
                        "header_idx": lp.header,
                        "loop_start": lp.start,
                        "loop_end": lp.end,
                        "body_insns": len(lp.body_insns),
                        "body_bytes": body_bytes,
                        "l0_base_bytes": l0_base_bytes,
                        "l0_limit_bytes": l0_limit,
                        "post_l0_limit_bytes": post_l0_limit,
                        "l0_overflow": l0_overflow,
                        "post_l0_overflow": post_l0_overflow,
                        "header_pc": eff_pc,
                        "header_pc_mod_128": pc_mod,
                        "target_pc_mod_128": target_pc_mod,
                        "crossing_header": crossing_header,
                        "head_insns_before_cross": r_head,
                        "head_stall_sum": head_stall_sum,
                        "w1_penalty_cy": w1_penalty,
                        "mean_body_stall": round(mean_stall, 3),
                        "raw_stalled": raw_stalled,
                        "pad_nops": pad_nops,
                        "abs_hex_branch_count": len(abs_hex_branches),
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
                detail="All backward-branch hot loops fit L0 I$ with clean PC % 128 alignment.",
            )

        pad_sites = [s for s in sites if s.metadata.get("action") == "pad_nop"]
        adv_sites = [s for s in sites if s.metadata.get("action") != "pad_nop"]

        if not pad_sites:
            adv_summary = "; ".join(s.detail for s in adv_sites[:4])
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail=f"pc128-loop-align advisory only ({len(adv_sites)} loop(s)): {adv_summary}",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        is_frozen = any(ins.is_frozen for ins in kernel.insns)
        nop_ctrl = (
            ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=True, stall=1)
            if is_frozen
            else None
        )

        insertions_before_label: dict[int, list[str]] = {}
        pad_events: list[tuple[int, int]] = []  # (orig_header_byte_addr, inserted_bytes)
        total_nops = 0

        for s in pad_sites:
            hdr_idx = int(s.metadata["header_idx"])
            n_nops = int(s.metadata["pad_nops"])
            if n_nops <= 0:
                continue
            indent, _, _ = split_inline_label(lines[insn_lines[hdr_idx]])
            if not indent:
                indent = "    "
            nop_line = format_insn_line(nop_ctrl, None, "NOP", (), indent=indent)
            insertions_before_label[hdr_idx] = [nop_line] * n_nops
            orig_addr = (
                kernel.insns[hdr_idx].addr
                if 0 <= hdr_idx < len(kernel.insns)
                else hdr_idx * _INSN_BYTES
            )
            pad_events.append((orig_addr, n_nops * _INSN_BYTES))
            total_nops += n_nops

        # Adjust any absolute hex branch or WARPSYNC.COLLECTIVE targets affected by pre-header NOP insertions
        replacements: dict[int, list[str]] = {}
        adjusted_branches = 0
        for ins in kernel.insns:
            op_up = ins.base_op.upper()
            is_ws_col = op_up == "WARPSYNC" and ins.has_modifier("COLLECTIVE")
            if (op_up not in _BRANCH_OPS and not is_ws_col) or not ins.operands:
                continue
            tgt = ins.operands[-1].strip()
            if not _ABS_HEX_TARGET_RE.match(tgt):
                continue
            old_addr = int(tgt, 16)
            delta = sum(ins_bytes for hdr_addr, ins_bytes in pad_events if old_addr >= hdr_addr)
            if delta > 0:
                new_addr = old_addr + delta
                new_ops = (*ins.operands[:-1], f"0x{new_addr:x}")
                indent, inline_lbl, _ = split_inline_label(lines[insn_lines[ins.idx]])
                replacements[ins.idx] = [
                    format_insn_line(
                        ins.ctrl,
                        ins.guard,
                        ins.opcode_full,
                        new_ops,
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                adjusted_branches += 1

        new_sass = rewrite_insn_lines(
            kernel.raw_text,
            replacements,
            insertions_before_label=insertions_before_label,
        )

        extra_parts: list[str] = []
        if adjusted_branches:
            extra_parts.append(f"adjusted {adjusted_branches} numeric branch target(s)")
        if adv_sites:
            extra_parts.append(f"{len(adv_sites)} advisory-only loop(s)")
        extra_note = f" ({', '.join(extra_parts)})" if extra_parts else ""

        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(pad_sites),
            sass_text=new_sass,
            detail=(
                f"pc128-loop-align inserted {total_nops} pre-header NOP(s) across "
                f"{len(pad_sites)} crossing loop header(s){extra_note}."
            ),
        )
