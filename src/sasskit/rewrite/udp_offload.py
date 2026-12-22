"""Track I: Automatic Loop-Invariant Vector ALU -> 128-bit Quad-Aligned UDP Offload (32b / 64b / ustride).

Grounded in Blackwell silicon physics (BWM #020, #024, #027, #028):
- Offloads CTA-uniform 32-bit (`IMAD`/`IADD3`/`IADD`) and 64-bit (`IADD.64`/`IMAD.WIDE`)
  loop recurrences from the 348-794 pJ/op vector RF+ALU pipe onto the 43-71 pJ/op Uniform
  Datapath (UDP), saving TDP headroom (converting cycle-slower or cycle-equal code into
  higher SM boost clocks under 400 W SM120 / 1,100 W B300 power caps!).
- Packs all allocated URs into minimum 128-bit aligned quads (`UR[4q:4q+3]`, BWM #024).
- Enforces RD8 Front U C11 3-tier `R2UR`/`UMOV` stall floors (`S08` UDP / `S10` Vec / `S12:-`
  Stage-0, anchored against installed `cubit` `dep_latency_*.json`).
- Uses zero-offset-shift in-place NOP slot scavenging whenever available (preserving
  `.nv.info` and PC-sensitive offsets), falling back to clean pre-label preheader insertion
  only when the kernel has no PC-sensitive ops (`CALL`/`RET`/`BRX`/`JMX`/`LEPC`).
- Also supports `udp-offload:ustride` (anti-strawman uniform-stride hybrid `IMAD Rd, Ra, URc, Rc`)
  for burst / uncapped regimes where vector throughput beats pure UDP.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR, SassInsn, parse_frozen_sass
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    find_free_ur,
    find_free_ur_pair,
    find_free_ur_quad,
    locate_insn_lines,
    rewrite_insn_lines,
    scavenge_or_insert_before_insn,
    split_inline_label,
    used_ugprs_in_kernel,
)

_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})
_IMM_RE = re.compile(r"^(?:-?0x[0-9a-fA-F]+|-?\d+)$")
_UNIFORM_SYSREGS = frozenset({
    "SR_CTAID.X", "SR_CTAID.Y", "SR_CTAID.Z",
    "SR_NCTAID.X", "SR_NCTAID.Y", "SR_NCTAID.Z",
    "SR_CGACTAID", "SR_GRIDID", "SRZ",
})
_UNIFORM_PRELOOP_ALU_OPS = frozenset({
    "MOV", "IMAD", "IADD3", "IADD", "LEA", "SHF", "LOP3", "SGXT", "SEL", "IABS", "IMNMX",
})
_CTRL_INLINE_RE = re.compile(r"\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d{1,2})\]")


def _set_ctrl_stall(ctrl_str: str, new_stall: int) -> str:
    m = _CTRL_INLINE_RE.match(ctrl_str)
    if not m:
        return ctrl_str
    b_m, rb, wb, y_ch, _st = m.groups()
    st = max(1, min(15, int(new_stall)))
    eff_y = "-" if st >= 12 else y_ch
    return f"[B{b_m}:R{rb}:W{wb}:{eff_y}:S{st:02d}]"


@lru_cache(maxsize=4)
def _load_dep_tables(arch: str) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str, str], int], int]:
    from sasskit.backend.cubit_bridge import _candidate_table_dirs

    is_b300 = "103" in arch.lower() or "100" in arch.lower() or "b300" in arch.lower()
    fname = "dep_latency_sm103a.json" if is_b300 else "dep_latency_sm120.json"
    candidates = [d / fname for d in _candidate_table_dirs(module=None)]
    raw: dict[str, Any] = {}
    for p in candidates:
        try:
            if p.is_file():
                raw = json.loads(p.read_text(encoding="utf-8"))
                break
        except Exception:
            pass
    defs = raw.get("defaults", {})
    default_uniform = int(defs.get("uniform", 13))
    cells: dict[tuple[str, str], int] = {}
    role_cells: dict[tuple[str, str, str], int] = {}
    for row in raw.get("cells", []):
        p_op = str(row.get("producer", "")).upper().split(".", 1)[0]
        c_op = str(row.get("consumer", "")).upper().split(".", 1)[0]
        fl = row.get("L") if "L" in row else row.get("floor")
        if p_op and c_op and isinstance(fl, int) and fl > 0:
            role = str(row.get("role", "")).lower()
            if role:
                role_cells[(p_op, c_op, role)] = max(role_cells.get((p_op, c_op, role), 0), fl)
            cells[(p_op, c_op)] = max(cells.get((p_op, c_op), 0), fl)
    return cells, role_cells, default_uniform


def _emit_ur_preheader_inits(
    regs_to_init: list[tuple[int, int, tuple[str, str]]],
    *,
    consumer_tier: str = "udp",
    arch: str = "sm_120",
) -> list[str]:
    """Emit legal Blackwell preheader UMOV / R2UR materialization lines respecting RD8 C11 floors."""
    cells, role_cells, default_uniform = _load_dep_tables(arch)
    if consumer_tier == "uiadd3":
        r2ur_floor = max(
            8,
            role_cells.get(("R2UR", "UIADD3", "u1"), default_uniform),
            role_cells.get(("R2UR", "UIADD3", "u2"), default_uniform),
        )
        umov_floor = max(2, cells.get(("UMOV", "UIADD3"), 2))
    elif consumer_tier == "udp":
        r2ur_floor = max(
            8,
            role_cells.get(("R2UR", "UIADD3", "u1"), default_uniform),
            role_cells.get(("R2UR", "UIADD3", "u2"), default_uniform),
            role_cells.get(("R2UR", "UIMAD", "u1"), default_uniform),
            role_cells.get(("R2UR", "UIMAD", "u2"), default_uniform),
            role_cells.get(("R2UR", "UIMAD", "u3"), default_uniform),
        )
        umov_floor = max(
            2,
            cells.get(("UMOV", "UIADD3"), 2),
            role_cells.get(("UMOV", "UIMAD", "u2"), default_uniform),
        )
    elif consumer_tier == "stage0":
        r2ur_floor = max(12, cells.get(("R2UR", "LDCU"), default_uniform))
        umov_floor = max(2, cells.get(("UMOV", "LDCU"), default_uniform))
    else:
        r2ur_floor = max(10, cells.get(("R2UR", "IMAD"), default_uniform))
        umov_floor = max(2, cells.get(("UMOV", "IMAD"), default_uniform))

    umovs = [(r, u, val) for r, u, (kind, val) in regs_to_init if kind == "umov"]
    r2urs = [(r, u, val) for r, u, (kind, val) in regs_to_init if kind == "r2ur"]
    lines: list[str] = []
    for idx, (r, u, _val) in enumerate(r2urs):
        if idx == len(r2urs) - 1 and not umovs:
            st = min(15, r2ur_floor)
            y = "-" if st >= 12 else "Y"
            lines.append(f"    [B------:R-:W-:{y}:S{st:02d}] R2UR UR{u}, R{r} ;")
        else:
            lines.append(f"    [B------:R-:W-:Y:S02] R2UR UR{u}, R{r} ;")
    for idx, (_r, u, val) in enumerate(umovs):
        if idx == len(umovs) - 1:
            need_tail = max(umov_floor, r2ur_floor - 2 * max(0, len(umovs) - 1)) if r2urs else umov_floor
            st = min(15, need_tail)
            y = "-" if st >= 12 else "Y"
            lines.append(f"    [B------:R-:W-:{y}:S{st:02d}] UMOV UR{u}, {val} ;")
        else:
            lines.append(f"    [B------:R-:W-:Y:S02] UMOV UR{u}, {val} ;")
    return lines


def _compute_inflight_sb_regs(insns: tuple[SassInsn, ...]) -> list[set[int]]:
    """Track GPRs tied to unwaited write/read scoreboards forward across basic blocks."""
    bar_regs: dict[int, set[int]] = {k: set() for k in range(6)}
    out: list[set[int]] = []
    for ins in insns:
        if ins.label_before or ins.base_op.upper() in ("BRA", "BRX", "BRXU", "JMP", "CALL", "RET", "BAR", "BSYNC"):
            for k in range(6):
                bar_regs[k].clear()
        ctrl = ins.ctrl
        if ctrl is not None and ctrl.wait_mask:
            for b in ctrl.wait_barriers():
                bar_regs[b].clear()
        if ins.base_op.upper() == "DEPBAR":
            m_sb = re.search(r"\bSB([0-5])\b", " ".join(ins.operands), re.IGNORECASE)
            if m_sb:
                bar_regs[int(m_sb.group(1))].clear()
        live: set[int] = set()
        for s in bar_regs.values():
            live |= s
        out.append(live)
        if ctrl is not None:
            if ctrl.write_bar is not None:
                bar_regs[ctrl.write_bar].update(ins.dst_gprs())
            if ctrl.read_bar is not None:
                bar_regs[ctrl.read_bar].update(ins.src_gprs())
    return out


def _get_loop_spans(kernel: KernelIR) -> list[tuple[int, int, int]]:
    """Return sorted inner loop spans ``(start, end, depth)`` preferring innermost loops."""
    spans: list[tuple[int, int, int]] = []
    insns = kernel.insns
    if kernel.loops:
        for lp in kernel.loops:
            s, e = lp.start, lp.end
            if 0 <= s < e <= len(insns) and (e - s) >= 4:
                if any(insns[i].base_op.upper() in ("EXIT", "RET") and insns[i].guard is None for i in range(s, e - 1)):
                    continue
                spans.append((s, e, lp.depth))
    if not spans:
        label_pos: dict[str, int] = {}
        for i, ins in enumerate(insns):
            for lb in ins.label_before:
                label_pos[lb] = i
        for i, ins in enumerate(insns):
            if ins.base_op.upper() == "BRA":
                tgt = ins.branch_target_label()
                if tgt and tgt in label_pos and label_pos[tgt] < i:
                    s, e = label_pos[tgt], i + 1
                    if (e - s) >= 4 and not any(
                        insns[k].base_op.upper() in ("EXIT", "RET") and insns[k].guard is None
                        for k in range(s, i)
                    ):
                        spans.append((s, e, 1))
    spans.sort(key=lambda t: (-t[2], -(t[1] - t[0]), t[0]))
    return spans


def _find_uniform_inits_before(insns: tuple[SassInsn, ...], limit_idx: int) -> dict[int, tuple[str, str]]:
    """Prove which GPRs live at ``limit_idx`` are strictly CTA-uniform."""
    inflight_sb = _compute_inflight_sb_regs(insns)
    inflight_at_limit = inflight_sb[limit_idx] if limit_idx < len(insns) else set()
    uniform_map: dict[int, tuple[str, str]] = {}
    saw_branch = False

    for ins in insns[:limit_idx]:
        b = ins.base_op.upper()
        if b in ("BRA", "BRX", "BRXU", "JMP", "CALL", "RET"):
            saw_branch = True
        dsts = ins.dst_gprs()
        if ins.guard is not None or saw_branch:
            for r in dsts:
                uniform_map.pop(r, None)
            continue
        if not dsts:
            continue
        up = ins.opcode_full.upper()
        srcs = ins.src_gprs()
        if b == "MOV" and len(dsts) == 1:
            r = dsts[0]
            if len(ins.operands) == 2:
                src = ins.operands[1].strip()
                if src == "RZ":
                    uniform_map[r] = ("umov", "URZ")
                    continue
                if _IMM_RE.match(src):
                    uniform_map[r] = ("umov", src)
                    continue
                if srcs and all(sr in uniform_map for sr in srcs):
                    uniform_map[r] = ("r2ur", f"R{r}")
                    continue
                if not srcs and ins.src_ugprs():
                    uniform_map[r] = ("r2ur", f"R{r}")
                    continue
            uniform_map.pop(r, None)
        elif b == "LDC" and "c[0x0]" in " ".join(ins.operands).lower():
            if not srcs:
                for r in dsts:
                    uniform_map[r] = ("r2ur", f"R{r}")
            else:
                for r in dsts:
                    uniform_map.pop(r, None)
        elif b == "S2R" and len(dsts) == 1:
            if len(ins.operands) >= 2 and ins.operands[1].strip().upper() in _UNIFORM_SYSREGS:
                uniform_map[dsts[0]] = ("r2ur", f"R{dsts[0]}")
            else:
                uniform_map.pop(dsts[0], None)
        elif b in _UNIFORM_PRELOOP_ALU_OPS and ".WIDE" not in up and ".HI" not in up:
            if all(sr in uniform_map for sr in srcs):
                for r in dsts:
                    uniform_map[r] = ("r2ur", f"R{r}")
            else:
                for r in dsts:
                    uniform_map.pop(r, None)
        else:
            for r in dsts:
                uniform_map.pop(r, None)

    return {
        r: info
        for r, info in uniform_map.items()
        if info[0] == "umov" or r not in inflight_at_limit
    }


def _find_uniform_pairs_before(insns: tuple[SassInsn, ...], limit_idx: int) -> dict[int, tuple[str, str]]:
    """Prove which even-aligned 64-bit GPR pairs ``(R_lo, R_lo+1)`` live at ``limit_idx`` are CTA-uniform."""
    inflight_sb = _compute_inflight_sb_regs(insns)
    inflight_at_limit = inflight_sb[limit_idx] if limit_idx < len(insns) else set()
    unif32 = _find_uniform_inits_before(insns, limit_idx)
    unif64: dict[int, tuple[str, str]] = {}
    saw_branch = False

    for ins in insns[:limit_idx]:
        b = ins.base_op.upper()
        if b in ("BRA", "BRX", "BRXU", "JMP", "CALL", "RET"):
            saw_branch = True
        dsts = ins.dst_gprs()
        if ins.guard is not None or saw_branch:
            for r in dsts:
                unif64.pop(r & ~1, None)
            continue
        if not dsts:
            continue
        up = ins.opcode_full.upper()
        srcs = ins.src_gprs()
        if b == "LDC" and ".64" in up and "c[0x0]" in " ".join(ins.operands).lower() and not srcs:
            r0 = dsts[0]
            if r0 % 2 == 0:
                m_c = re.search(r"c\[0x0\]\[0x[0-9a-fA-F]+\]", " ".join(ins.operands), re.IGNORECASE)
                unif64[r0] = ("ldcu64", m_c.group(0)) if m_c else ("r2ur64", f"R{r0}")
                continue
        elif b == "MOV" and ".64" in up and len(dsts) >= 2:
            r0 = dsts[0]
            if r0 % 2 == 0 and len(ins.operands) == 2 and ins.operands[1].strip() == "RZ":
                unif64[r0] = ("umov64", "URZ")
                continue
        elif b == "IADD" and ".64" in up and len(dsts) >= 2:
            r0 = dsts[0]
            if r0 % 2 == 0 and all((sr in unif64 or (sr in unif32 and (sr + 1) in unif32)) for sr in srcs):
                unif64[r0] = ("r2ur64", f"R{r0}")
                continue
        elif b == "IMAD" and ".WIDE" in up and len(dsts) >= 2:
            r0 = dsts[0]
            if r0 % 2 == 0 and srcs:
                # Extract direct register operand tokens for IMAD.WIDE Rd, Ra, Rb|imm, Rc
                reg_ops = [int(m.group(1)) for op in ins.operands[1:] for m in [re.match(r"^-?R(\d+)\b", op.strip())] if m]
                if reg_ops:
                    c_lo = reg_ops[-1]
                    scalars = reg_ops[:-1]
                    if all(s in unif32 for s in scalars) and (c_lo in unif64 or (c_lo in unif32 and (c_lo + 1) in unif32)):
                        unif64[r0] = ("r2ur64", f"R{r0}")
                        continue
        for r in dsts:
            unif64.pop(r & ~1, None)

    for r in sorted(unif32):
        if r % 2 == 0 and (r + 1) in unif32 and r not in unif64:
            unif64[r] = ("r2ur64", f"R{r}")

    return {
        r: info
        for r, info in unif64.items()
        if info[0] in ("umov64", "ldcu64") or (r not in inflight_at_limit and (r + 1) not in inflight_at_limit)
    }


def _find_free_upred(kernel: KernelIR) -> int | None:
    used_up: set[int] = set()
    up_re = re.compile(r"\bUP(\d+)\b")
    for ins in kernel.insns:
        for m in up_re.finditer(ins.raw_line):
            used_up.add(int(m.group(1)))
    for k in range(6):
        if k not in used_up:
            return k
    return None


def _run_udp_32(
    kernel: KernelIR,
    *,
    bridge: CubitBridge | None = None,
    ustride_only: bool = False,
) -> tuple[str | None, int]:
    """Rewrite 32-bit loop-invariant IMAD/IADD3/IADD recurrences to quad-aligned UDP (or ustride hybrid)."""
    insns = kernel.insns
    loops = _get_loop_spans(kernel)
    if not loops:
        return None, 0

    has_pc_sens = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in insns)
    used_u = used_ugprs_in_kernel(kernel, bridge)

    for ls, le, _depth in loops[:2]:
        body = insns[ls:le]
        if len(body) < 6:
            continue
        uniform_before = _find_uniform_inits_before(insns, ls)
        if not uniform_before:
            continue

        written_in_loop: set[int] = set()
        for x in body:
            written_in_loop.update(x.dst_gprs())
        read_only_unifs = {r: v for r, v in uniform_before.items() if r not in written_in_loop}

        writes_by_reg: dict[int, list[SassInsn]] = {}
        reads_by_reg: dict[int, list[SassInsn]] = {}
        for x in body:
            for r in x.dst_gprs():
                writes_by_reg.setdefault(r, []).append(x)
            for r in x.src_gprs():
                reads_by_reg.setdefault(r, []).append(x)

        candidate_accs: set[int] = set()
        for r, wlist in writes_by_reg.items():
            if r not in uniform_before:
                continue
            ok = True
            for x in wlist:
                up = x.opcode_full.upper()
                b = x.base_op.upper()
                if (
                    x.guard is not None
                    or b not in ("IMAD", "IADD3", "IADD")
                    or ".WIDE" in up
                    or ".HI" in up
                    or ".U32" in up
                    or ".S32" in up
                    or ".64" in up
                    or ".X" in up
                    or len(x.dst_gprs()) != 1
                ):
                    ok = False
                    break
            if not ok:
                continue
            for rx in reads_by_reg.get(r, ()):
                up = rx.opcode_full.upper()
                b = rx.base_op.upper()
                if (
                    rx.guard is not None
                    or b not in ("IMAD", "IADD3", "IADD")
                    or ".WIDE" in up
                    or ".HI" in up
                    or ".64" in up
                    or ".X" in up
                ):
                    ok = False
                    break
            if ok:
                candidate_accs.add(r)

        changed = True
        while changed and candidate_accs:
            changed = False
            bad: set[int] = set()
            for r in candidate_accs:
                for x in writes_by_reg[r]:
                    for sr in x.src_gprs():
                        if sr not in candidate_accs and sr not in read_only_unifs:
                            bad.add(r)
                            break
                    if r in bad:
                        break
            if bad:
                candidate_accs -= bad
                changed = True

        if not candidate_accs:
            continue

        rewrite_insns: list[SassInsn] = []
        used_unif_regs: set[int] = set()
        for x in body:
            dsts = x.dst_gprs()
            if len(dsts) == 1 and dsts[0] in candidate_accs:
                rewrite_insns.append(x)
                for sr in x.src_gprs():
                    if sr in read_only_unifs:
                        used_unif_regs.add(sr)

        if len(rewrite_insns) < 2:
            continue

        alloc_u = set(used_u)
        const_map: dict[int, int] = {}
        acc_map: dict[int, int] = {}

        # RD10 Exact 128-Bit Aligned-Quad URF Law:
        # SM120 T = max(1, #q) -> co-pack const_map + acc_map into ONE single 128b quad whenever <= 4 URs!
        # B300  T = max(2, #q) -> keeps <= 2 quads (0.466 wops/cy, +45.6% over 3Q).
        q_shared = find_free_ur_quad(kernel, bridge, min_ur=0, max_ur=56, exclude=alloc_u)
        shared_quad_idx = (q_shared // 4) if q_shared is not None else None
        for cr in sorted(used_unif_regs):
            u = find_free_ur(
                kernel, bridge, min_ur=0, max_ur=60, exclude=alloc_u,
                prefer_quad=shared_quad_idx,
            )
            if u is None:
                const_map.clear()
                break
            const_map[cr] = u
            alloc_u.add(u)
        if len(const_map) != len(used_unif_regs):
            continue

        # Try to keep acc_map inside the SAME shared quad first (unlocking 1Q SM120 1.86x pJ_tot!)
        # falling back cleanly to a second quad only when > 4 total URs are needed.
        if shared_quad_idx is not None and (len(used_unif_regs) + len(candidate_accs)) <= 4:
            acc_quad_idx: int | None = shared_quad_idx
        else:
            q_acc = find_free_ur_quad(kernel, bridge, min_ur=0, max_ur=56, exclude=alloc_u)
            acc_quad_idx = (q_acc // 4) if q_acc is not None else shared_quad_idx
        for ar in sorted(candidate_accs):
            u = find_free_ur(
                kernel, bridge, min_ur=0, max_ur=60, exclude=alloc_u,
                prefer_quad=acc_quad_idx,
            )
            if u is None:
                acc_map.clear()
                break
            acc_map[ar] = u
            alloc_u.add(u)
        if len(acc_map) != len(candidate_accs):
            continue

        reg_to_ur = {**const_map, **acc_map}
        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        had_nl = kernel.raw_text.endswith("\n")

        if ustride_only:
            if not used_unif_regs:
                continue
            stride_reg = sorted(used_unif_regs)[0]
            stride_ur = const_map[stride_reg]
            replaced_h = 0
            lines_h = list(lines)
            for x in rewrite_insns:
                if x.base_op.upper() == "IMAD":
                    toks = list(x.operands)
                    if len(toks) == 4 and re.fullmatch(rf"R{stride_reg}(?:\.reuse)?", toks[2]):
                        toks[2] = f"UR{stride_ur}"
                        ctrl = x.ctrl.format() if x.ctrl is not None else "[B------:R-:W-:Y:S01]"
                        lno = insn_lines[x.idx]
                        indent, inline_lbl, _ = split_inline_label(lines_h[lno])
                        lbl_pref = f"{inline_lbl}:  " if inline_lbl else ""
                        lines_h[lno] = f"{indent}{lbl_pref}{ctrl} {x.opcode_full} {', '.join(toks)} ;"
                        replaced_h += 1
            if replaced_h < 2:
                continue
            text_h = "\n".join(lines_h) + ("\n" if had_nl else "")
            pre_h = _emit_ur_preheader_inits(
                [(stride_reg, stride_ur, read_only_unifs[stride_reg])],
                consumer_tier="vec",
                arch=kernel.arch,
            )
            k_h = parse_frozen_sass(text_h, arch=kernel.arch)[0]
            out_h, _scav = scavenge_or_insert_before_insn(text_h, k_h, ls, pre_h, allow_insert=not has_pc_sens)
            if out_h is not None:
                return out_h, replaced_h
            continue

        read_after: set[int] = set()
        for x in insns[le:]:
            for sr in x.src_gprs():
                if sr in candidate_accs:
                    read_after.add(sr)

        if has_pc_sens and read_after:
            continue

        ok_rewrite = True
        lines_u = list(lines)
        for x in rewrite_insns:
            toks = list(x.operands)
            new_toks: list[str] = []
            for tok in toks:
                if tok in ("PT", "!PT"):
                    new_toks.append("UPT" if tok == "PT" else "!UPT")
                elif tok == "RZ":
                    new_toks.append("URZ")
                elif _IMM_RE.match(tok) or re.fullmatch(r"-?UR\d+", tok):
                    new_toks.append(tok)
                else:
                    rm = re.fullmatch(r"(-?)R(\d+)(?:\.reuse)?", tok)
                    if not rm:
                        ok_rewrite = False
                        break
                    sign, rnum = rm.group(1), int(rm.group(2))
                    if rnum not in reg_to_ur:
                        ok_rewrite = False
                        break
                    new_toks.append(f"{sign}UR{reg_to_ur[rnum]}")
            if not ok_rewrite:
                break
            if x.base_op.upper() == "IADD" and len(new_toks) == 3:
                u_op = "UIADD3"
                new_toks = [new_toks[0], "UPT", "UPT", new_toks[1], new_toks[2], "URZ"]
            else:
                u_op = "U" + x.opcode_full
            ctrl = x.ctrl.format() if x.ctrl is not None else "[B------:R-:W-:Y:S01]"
            lno = insn_lines[x.idx]
            indent, inline_lbl, _ = split_inline_label(lines_u[lno])
            lbl_pref = f"{inline_lbl}:  " if inline_lbl else ""
            lines_u[lno] = f"{indent}{lbl_pref}{ctrl} {u_op} {', '.join(new_toks)} ;"

        if not ok_rewrite:
            continue

        text_mid = "\n".join(lines_u) + ("\n" if had_nl else "")
        init_specs: list[tuple[int, int, tuple[str, str]]] = [
            (cr, const_map[cr], read_only_unifs[cr]) for cr in sorted(used_unif_regs)
        ] + [
            (ar, acc_map[ar], uniform_before[ar]) for ar in sorted(candidate_accs)
        ]
        preheader = _emit_ur_preheader_inits(init_specs, consumer_tier="udp", arch=kernel.arch)
        postloop = [
            f"    [B------:R-:W-:Y:S06] IADD3 R{ar}, PT, PT, RZ, UR{acc_map[ar]}, RZ ;"
            for ar in sorted(read_after)
        ]
        if postloop:
            lines_p = text_mid.splitlines()
            p_il = locate_insn_lines(text_mid)
            after_lno = p_il[le - 1]
            lines_p = lines_p[: after_lno + 1] + postloop + lines_p[after_lno + 1 :]
            text_mid = "\n".join(lines_p) + ("\n" if had_nl else "")

        k_mid = parse_frozen_sass(text_mid, arch=kernel.arch)[0]
        out_udp, _scav = scavenge_or_insert_before_insn(text_mid, k_mid, ls, preheader, allow_insert=not has_pc_sens)
        if out_udp is not None:
            return out_udp, len(rewrite_insns)

    return None, 0


def _run_udp_64(
    kernel: KernelIR,
    *,
    bridge: CubitBridge | None = None,
) -> tuple[str | None, int]:
    """Rewrite 64-bit CTA-uniform address recurrences (`IADD.64`, `IMAD.WIDE`) to UDP."""
    insns = kernel.insns
    loops = _get_loop_spans(kernel)
    if not loops:
        return None, 0

    has_pc_sens = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in insns)
    used_u = used_ugprs_in_kernel(kernel, bridge)
    free_up = _find_free_upred(kernel)

    for ls, le, _depth in loops[:2]:
        body = insns[ls:le]
        if len(body) < 4:
            continue
        unif32 = _find_uniform_inits_before(insns, ls)
        unif64 = _find_uniform_pairs_before(insns, ls)
        if not unif64:
            continue

        written_in_loop: set[int] = set()
        for x in body:
            written_in_loop.update(x.dst_gprs())
        ro_unif32 = {r: v for r, v in unif32.items() if r not in written_in_loop}
        ro_unif64 = {r: v for r, v in unif64.items() if r not in written_in_loop and (r + 1) not in written_in_loop}

        writes_pair: dict[int, list[SassInsn]] = {}
        reads_reg: dict[int, list[SassInsn]] = {}
        for x in body:
            dsts = x.dst_gprs()
            if len(dsts) == 2 and dsts[0] % 2 == 0 and dsts[1] == dsts[0] + 1:
                writes_pair.setdefault(dsts[0], []).append(x)
            for r in x.src_gprs():
                reads_reg.setdefault(r, []).append(x)

        cand_pairs: set[int] = set()
        for p_lo, wlist in writes_pair.items():
            if p_lo not in unif64:
                continue
            other_writes = any(
                (p_lo in x.dst_gprs() or (p_lo + 1) in x.dst_gprs()) and x not in wlist
                for x in body
            )
            if other_writes:
                continue
            ok = True
            for x in wlist:
                up = x.opcode_full.upper()
                b = x.base_op.upper()
                if x.guard is not None or not (
                    (b == "IADD" and ".64" in up and ".X" not in up)
                    or (b == "IMAD" and ".WIDE" in up and ".X" not in up)
                ):
                    ok = False
                    break
            if not ok:
                continue
            for r_half in (p_lo, p_lo + 1):
                for rx in reads_reg.get(r_half, ()):
                    up = rx.opcode_full.upper()
                    b = rx.base_op.upper()
                    if rx.guard is not None or not (
                        (b == "IADD" and ".64" in up and ".X" not in up)
                        or (b == "IMAD" and ".WIDE" in up and ".X" not in up)
                    ):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                cand_pairs.add(p_lo)

        changed = True
        while changed and cand_pairs:
            changed = False
            bad: set[int] = set()
            for p_lo in cand_pairs:
                for x in writes_pair[p_lo]:
                    b = x.base_op.upper()
                    reg_ops = [
                        int(m.group(1))
                        for op in x.operands[1:]
                        for m in [re.match(r"^-?R(\d+)\b", op.strip())]
                        if m
                    ]
                    if b == "IADD":
                        if not all(sr in cand_pairs or sr in ro_unif64 for sr in reg_ops):
                            bad.add(p_lo)
                    elif b == "IMAD":
                        if not reg_ops:
                            bad.add(p_lo)
                        else:
                            c_lo = reg_ops[-1]
                            scalars = reg_ops[:-1]
                            if (c_lo not in cand_pairs and c_lo not in ro_unif64) or not all(
                                s in ro_unif32 for s in scalars
                            ):
                                bad.add(p_lo)
            if bad:
                cand_pairs -= bad
                changed = True

        if not cand_pairs:
            continue

        rewrite_insns: list[SassInsn] = []
        used_ro64: set[int] = set()
        used_ro32: set[int] = set()
        need_carry_up = False
        for x in body:
            dsts = x.dst_gprs()
            if len(dsts) == 2 and dsts[0] in cand_pairs:
                rewrite_insns.append(x)
                b = x.base_op.upper()
                reg_ops = [
                    int(m.group(1))
                    for op in x.operands[1:]
                    for m in [re.match(r"^-?R(\d+)\b", op.strip())]
                    if m
                ]
                if b == "IADD":
                    need_carry_up = True
                    for sr in reg_ops:
                        if sr in ro_unif64:
                            used_ro64.add(sr)
                elif b == "IMAD" and reg_ops:
                    if reg_ops[-1] in ro_unif64:
                        used_ro64.add(reg_ops[-1])
                    for s in reg_ops[:-1]:
                        if s in ro_unif32:
                            used_ro32.add(s)

        if not rewrite_insns or (need_carry_up and free_up is None):
            continue
        if has_pc_sens and need_carry_up:
            continue

        alloc_u = set(used_u)
        pair_map: dict[int, int] = {}
        scalar_map: dict[int, int] = {}
        q_pref = find_free_ur_quad(kernel, bridge, min_ur=4, max_ur=56, exclude=alloc_u)
        q_id = q_pref // 4 if q_pref is not None else None
        ok_alloc = True
        for pr in sorted(cand_pairs | used_ro64):
            upair = find_free_ur_pair(kernel, bridge, min_ur=4, max_ur=60, exclude=alloc_u, prefer_quad=q_id)
            if upair is None:
                ok_alloc = False
                break
            pair_map[pr] = upair
            alloc_u.update({upair, upair + 1})
        for sr in sorted(used_ro32):
            u = find_free_ur(kernel, bridge, min_ur=4, max_ur=60, exclude=alloc_u, prefer_quad=q_id)
            if u is None:
                ok_alloc = False
                break
            scalar_map[sr] = u
            alloc_u.add(u)
        if not ok_alloc:
            continue

        read_after_pairs: set[int] = set()
        for x in insns[le:]:
            for sr in x.src_gprs():
                if (sr & ~1) in cand_pairs:
                    read_after_pairs.add(sr & ~1)
        if has_pc_sens and read_after_pairs:
            continue

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        had_nl = kernel.raw_text.endswith("\n")
        ok_rw = True
        replacements: dict[int, list[str]] = {}
        for x in rewrite_insns:
            b = x.base_op.upper()
            toks = list(x.operands)
            lno = insn_lines[x.idx]
            indent, inline_lbl, _ = split_inline_label(lines[lno])
            lbl_pref = f"{inline_lbl}:  " if inline_lbl else ""
            ctrl = x.ctrl.format() if x.ctrl is not None else "[B------:R-:W-:Y:S04]"
            cur_stall = x.ctrl.stall if x.ctrl is not None else 4
            if b == "IADD" and len(toks) == 3:
                m_d = re.fullmatch(r"R(\d+)", toks[0])
                m_a = re.fullmatch(r"R(\d+)(?:\.reuse)?", toks[1])
                if not m_d or not m_a:
                    ok_rw = False
                    break
                d_lo, a_lo = int(m_d.group(1)), int(m_a.group(1))
                if d_lo not in pair_map or a_lo not in pair_map:
                    ok_rw = False
                    break
                ud, ua = pair_map[d_lo], pair_map[a_lo]
                b_tok = toks[2]
                m_br = re.fullmatch(r"R(\d+)(?:\.reuse)?", b_tok)
                m_bu = re.fullmatch(r"UR(\d+)", b_tok)
                if m_br and int(m_br.group(1)) in pair_map:
                    ub = pair_map[int(m_br.group(1))]
                    b_lo_s, b_hi_s = f"UR{ub}", f"UR{ub + 1}"
                elif m_bu:
                    ub = int(m_bu.group(1))
                    b_lo_s, b_hi_s = f"UR{ub}", f"UR{ub + 1}"
                elif _IMM_RE.match(b_tok):
                    iv = int(b_tok, 0)
                    if iv < 0:
                        ok_rw = False
                        break
                    b_lo_s, b_hi_s = hex(iv & 0xFFFFFFFF), "URZ"
                else:
                    ok_rw = False
                    break
                c1 = _set_ctrl_stall(ctrl, max(6, cur_stall))
                replacements[x.idx] = [
                    f"{indent}{lbl_pref}{c1} UIADD3 UR{ud}, UP{free_up}, UPT, UR{ua}, {b_lo_s}, URZ ;",
                    f"{indent}{ctrl} UIADD3.X UR{ud + 1}, UPT, UPT, UR{ua + 1}, {b_hi_s}, URZ, UP{free_up}, !UPT ;",
                ]
            elif b == "IMAD" and len(toks) == 4:
                m_d = re.fullmatch(r"R(\d+)", toks[0])
                m_a = re.fullmatch(r"R(\d+)(?:\.reuse)?", toks[1])
                m_c = re.fullmatch(r"R(\d+)(?:\.reuse)?", toks[3])
                if not m_d or not m_a or not m_c:
                    ok_rw = False
                    break
                d_lo, a_r, c_lo = int(m_d.group(1)), int(m_a.group(1)), int(m_c.group(1))
                if d_lo not in pair_map or c_lo not in pair_map or a_r not in scalar_map:
                    ok_rw = False
                    break
                b_tok = toks[2]
                m_br = re.fullmatch(r"R(\d+)(?:\.reuse)?", b_tok)
                if m_br and int(m_br.group(1)) in scalar_map:
                    b_s = f"UR{scalar_map[int(m_br.group(1))]}"
                elif _IMM_RE.match(b_tok) or re.fullmatch(r"UR\d+", b_tok):
                    b_s = b_tok
                else:
                    ok_rw = False
                    break
                u_op = "U" + x.opcode_full
                c_wide = _set_ctrl_stall(ctrl, max(13, cur_stall))
                replacements[x.idx] = [
                    f"{indent}{lbl_pref}{c_wide} {u_op} UR{pair_map[d_lo]}, UR{scalar_map[a_r]}, {b_s}, UR{pair_map[c_lo]} ;"
                ]
            else:
                ok_rw = False
                break

        if not ok_rw or not replacements:
            continue

        text_mid = rewrite_insn_lines(kernel.raw_text, replacements=replacements)
        init_specs: list[tuple[int, int, tuple[str, str]]] = []
        for pr in sorted(cand_pairs | used_ro64):
            kind, _val = unif64[pr]
            u = pair_map[pr]
            if kind == "umov64":
                init_specs.append((pr, u, ("umov", "URZ")))
                init_specs.append((pr + 1, u + 1, ("umov", "URZ")))
            else:
                init_specs.append((pr, u, ("r2ur", f"R{pr}")))
                init_specs.append((pr + 1, u + 1, ("r2ur", f"R{pr + 1}")))
        for sr in sorted(used_ro32):
            init_specs.append((sr, scalar_map[sr], ro_unif32[sr]))

        preheader = _emit_ur_preheader_inits(init_specs, consumer_tier="udp", arch=kernel.arch)
        k_mid = parse_frozen_sass(text_mid, arch=kernel.arch)[0]
        mid_loops = _get_loop_spans(k_mid)
        mid_ls, mid_le = (mid_loops[0][0], mid_loops[0][1]) if mid_loops else (ls, le)
        postloop: list[str] = []
        for pr in sorted(read_after_pairs):
            u = pair_map[pr]
            postloop.append(f"    [B------:R-:W-:Y:S06] IADD3 R{pr}, PT, PT, RZ, UR{u}, RZ ;")
            postloop.append(f"    [B------:R-:W-:Y:S06] IADD3 R{pr + 1}, PT, PT, RZ, UR{u + 1}, RZ ;")
        if postloop:
            lines_p = text_mid.splitlines()
            p_il = locate_insn_lines(text_mid)
            after_lno = p_il[mid_le - 1]
            lines_p = lines_p[: after_lno + 1] + postloop + lines_p[after_lno + 1 :]
            text_mid = "\n".join(lines_p) + ("\n" if had_nl else "")
            k_mid = parse_frozen_sass(text_mid, arch=kernel.arch)[0]

        out_64, _scav = scavenge_or_insert_before_insn(text_mid, k_mid, mid_ls, preheader, allow_insert=not has_pc_sens)
        if out_64 is not None:
            return out_64, len(replacements)

    return None, 0


class UdpOffloadPass:
    """Offload CTA-uniform 32-bit or 64-bit loop ALU recurrences to Blackwell 128b-quad UDP."""

    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, mode: str = "32", bridge: CubitBridge | None = None) -> None:
        m = (mode or "32").strip().lower()
        if m not in ("32", "64", "ustride", "auto"):
            raise ValueError(f"Unknown udp-offload mode: {mode!r} (expected 32, 64, ustride, or auto)")
        self.mode = m
        self.name = "udp-offload" if m == "32" else f"udp-offload:{m}"
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if len(kernel.insns) < 6:
            return []
        out_sass: str | None = None
        count = 0
        if self.mode == "32":
            out_sass, count = _run_udp_32(kernel, bridge=self.bridge, ustride_only=False)
        elif self.mode == "ustride":
            out_sass, count = _run_udp_32(kernel, bridge=self.bridge, ustride_only=True)
        elif self.mode == "64":
            out_sass, count = _run_udp_64(kernel, bridge=self.bridge)
        else:
            out_sass, count = _run_udp_32(kernel, bridge=self.bridge, ustride_only=False)
            if out_sass is None:
                out_sass, count = _run_udp_64(kernel, bridge=self.bridge)
        if out_sass is None or out_sass == kernel.raw_text or count <= 0:
            return []
        return [
            Site(
                insn_idx=0,
                end_idx=len(kernel.insns),
                detail=f"UDP offload ({self.mode}): {count} loop op(s) offloaded to 128b-quad URF",
                metadata={"rewritten_sass": out_sass, "count": count, "mode": self.mode},
            )
        ]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No uniform UDP offload sites found.",
            )
        site = sites[0]
        new_sass = str(site.metadata.get("rewritten_sass", kernel.raw_text))
        count = int(site.metadata.get("count", 0))
        changed = new_sass != kernel.raw_text and count > 0
        return RewriteResult(
            pass_name=self.name,
            applied=changed,
            sites_found=count,
            sites_applied=count if changed else 0,
            sass_text=new_sass if changed else kernel.raw_text,
            detail=site.detail,
        )
