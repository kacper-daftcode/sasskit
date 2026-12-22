"""Track I: Zero-Offset-Shift In-Place `LDC[.64]` -> `LDCU[.64]` + Uniform Chain Offload.

Grounded in BWM #020 & #028 (`LDC -> LDCU` saves 3.5-4.7x hit / 4.7-6.6x 64K-miss energy
and relieves scalar RF pressure with ZERO instruction-count growth and 0 `.nv.info` shift!):
- Mode ``32`` (default): in-place 32-bit `LDC Rk, c[0x0][off]` -> `LDCU URu, c[0x0][off]`
  when every consumer inside the basic block accepts a single UR operand (commuting
  `Ra <-> Rb` on commutative ops when needed to satisfy SM120's GPR-only `Ra` slot rule).
- Mode ``64``: in-place 64-bit pointer prologue chain offload (`LDC` + `LDC.64` -> `LDCU` +
  `LDCU.64` + `UIMAD` + `UIMAD.WIDE` / `UIADD3.64` -> 1-for-1 vector bridge `IADD.64` /
  `MOV.64` / `IMAD.WIDE`).
- Mode ``both``: applies 32-bit offload followed by 64-bit chain offload.
"""

from __future__ import annotations

import re
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR, SassInsn, parse_frozen_sass
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    SoundRegLiveness,
    compute_sound_reg_liveness,
    diff_entry_liveness,
    find_free_ur,
    find_free_ur_pair,
    insn_reads_gprs_full,
    is_unconditional_insn,
    locate_insn_lines,
    try_encode,
    used_ugprs_in_kernel,
)

_IMM_RE = re.compile(r"^(?:-?0x[0-9a-fA-F]+|-?\d+)$")
_UR_FRIENDLY_OPS = frozenset({"IADD", "IADD3", "IMAD", "LEA", "MOV", "ISETP", "SEL", "FFMA", "FADD", "FMUL"})
_CF_STOP_OPS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "PRET", "BSYNC", "KILL",
})
_BB_SPLIT_OPS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "PRET", "EXIT", "TRAP", "BSYNC",
})
_CTRL_INLINE_RE = re.compile(r"\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d{1,2})\]")


def _extract_insn_body(ln: str) -> str:
    body = ln.strip()
    m_lbl = re.match(r"^[A-Za-z_.$][A-Za-z0-9_.$]*:\s*", body)
    if m_lbl:
        body = body[m_lbl.end() :]
    m_ctrl = re.match(r"^\[B[0-5-]{6}:R[0-5-]:W[0-5-]:[Y-]:S\d{1,2}\]\s*", body)
    if m_ctrl:
        body = body[m_ctrl.end() :]
    if "//" in body:
        body = body.split("//", 1)[0]
    return body.rstrip(" ;\t")


def _verify_offload_liveness(
    orig_kernel: KernelIR,
    orig_live: SoundRegLiveness,
    cand_text: str,
    offloaded_defs: list[tuple[int, tuple[int, ...]]],
    bridge: CubitBridge | None,
) -> bool:
    """Fail-closed CFG backward liveness proof that every offloaded GPR def is completely dead."""
    cand_kernels = parse_frozen_sass(cand_text, arch=orig_kernel.arch)
    if not cand_kernels:
        return False
    cand_k = cand_kernels[0]
    for ck in cand_kernels:
        if ck.name == orig_kernel.name:
            cand_k = ck
            break
    if len(cand_k.insns) != len(orig_kernel.insns):
        return False
    cand_live = compute_sound_reg_liveness(cand_k, bridge)
    new_r, new_u = diff_entry_liveness(orig_live, cand_live)
    if new_r or new_u:
        return False
    for def_idx, regs in offloaded_defs:
        if def_idx < 0 or def_idx >= len(cand_live.live_out):
            return False
        out_mask = cand_live.live_out[def_idx]
        for r in regs:
            if out_mask & (1 << r):
                return False
    return True


def _bump_ctrl_stall(ln: str, min_stall: int) -> str:
    cm = _CTRL_INLINE_RE.search(ln)
    if not cm:
        return ln
    cur = int(cm.group(5))
    if cur >= min_stall:
        return ln
    b_m, rb, wb, y_ch, _ = cm.groups()
    new_st = max(1, min(15, min_stall))
    eff_y = "-" if new_st >= 12 else y_ch
    new_c = f"[B{b_m}:R{rb}:W{wb}:{eff_y}:S{new_st:02d}]"
    return ln[: cm.start()] + new_c + ln[cm.end() :]


def _replace_ctrl_op(orig_ln: str, new_body: str, min_stall: int | None = None) -> str:
    indent = orig_ln[: len(orig_ln) - len(orig_ln.lstrip(" \t"))]
    body = orig_ln.lstrip(" \t")
    lbl_pref = ""
    m_lbl = re.match(r"^([A-Za-z_.$][A-Za-z0-9_.$]*:\s*)", body)
    if m_lbl:
        lbl_pref = m_lbl.group(1)
        body = body[m_lbl.end() :]
    ctrl_pref = ""
    m_ctrl = re.match(r"^(\[B[0-5-]{6}:R[0-5-]:W[0-5-]:[Y-]:S\d{2}\]\s*)", body)
    if m_ctrl:
        ctrl_pref = m_ctrl.group(1)
        if min_stall is not None:
            ctrl_pref = _bump_ctrl_stall(ctrl_pref, min_stall)
    return f"{indent}{lbl_pref}{ctrl_pref}{new_body} ;"


def _insn_reads_regs_64(ins: SassInsn) -> set[int]:
    return insn_reads_gprs_full(ins)


def _run_ldcu_32(kernel: KernelIR, *, bridge: CubitBridge | None = None) -> tuple[str | None, int]:
    insns = kernel.insns
    if not insns:
        return None, 0
    lines = kernel.raw_text.splitlines()
    insn_lines = locate_insn_lines(kernel.raw_text)
    if len(insn_lines) < len(insns):
        return None, 0
    had_nl = kernel.raw_text.endswith("\n")
    liveness = compute_sound_reg_liveness(kernel, bridge)
    alloc_u = used_ugprs_in_kernel(kernel, bridge)
    rewrites: dict[int, str] = {}
    rewritten_consumer_lines: set[int] = set()
    offloaded_defs: list[tuple[int, tuple[int, ...]]] = []
    hits = 0

    for idx, x in enumerate(insns):
        if (
            x.base_op.upper() != "LDC"
            or x.opcode_full.upper() != "LDC"
            or x.guard is not None
            or x.src_gprs()
            or x.src_ugprs()
            or len(x.dst_gprs()) != 1
        ):
            continue
        m_c = re.search(r"c\[0x0\]\[(0x[0-9a-fA-F]+)\]", " ".join(x.operands), re.IGNORECASE)
        if not m_c or m_c.group(1).lower() == "0x37c":
            continue
        r_dst = x.dst_gprs()[0]

        uses: list[SassInsn] = []
        safe = True
        redefined = False
        for y in insns[idx + 1 :]:
            yb = y.base_op.upper()
            if y.label_before:
                if not (liveness.live_in[y.idx] & (1 << r_dst)):
                    redefined = True
                else:
                    safe = False
                break
            reads_r = r_dst in liveness.uses[y.idx]
            writes_r = r_dst in liveness.defs[y.idx]
            if yb in _CF_STOP_OPS:
                if not reads_r and not (liveness.live_in[y.idx] & (1 << r_dst)):
                    redefined = True
                else:
                    safe = False
                break
            if reads_r:
                yup = y.opcode_full.upper()
                has_reuse_r = any(re.search(rf"\bR{r_dst}\.reuse\b", op) for op in y.operands)
                if (
                    y.guard is not None
                    or yb not in _UR_FRIENDLY_OPS
                    or ".WIDE" in yup
                    or ".HI" in yup
                    or ".64" in yup
                    or y.src_ugprs()
                    or has_reuse_r
                ):
                    safe = False
                    break
                uses.append(y)
            if writes_r:
                if is_unconditional_insn(y):
                    redefined = True
                else:
                    # Predicated write leaves lane-mixed value in r_dst; cannot offload safely.
                    safe = False
                break
            if yb in ("EXIT", "TRAP"):
                if is_unconditional_insn(y):
                    redefined = True
                    break
                # Guarded `@P EXIT` / `@P TRAP` falls through when guard is false!
                if not (liveness.live_out[y.idx] & (1 << r_dst)):
                    redefined = True
                    break
                continue
        if not safe or not redefined or not uses:
            continue

        u_free = find_free_ur(kernel, bridge, min_ur=4, max_ur=60, exclude=alloc_u)
        if u_free is None:
            continue

        x_lno = insn_lines[x.idx]
        if x_lno in rewrites:
            continue
        ldcu_ln = re.sub(rf"\bLDC\s+R{r_dst}\b", f"LDCU UR{u_free}", lines[x_lno], count=1)
        if ldcu_ln == lines[x_lno]:
            continue
        if not try_encode(bridge, _extract_insn_body(ldcu_ln), kernel.arch):
            continue

        use_rewrites: dict[int, str] = {}
        ok_all = True
        for y in uses:
            y_lno = insn_lines[y.idx]
            if y_lno in rewritten_consumer_lines:
                ok_all = False
                break
            orig_y = rewrites.get(y_lno, lines[y_lno])
            no_semi = orig_y.rstrip()
            if no_semi.endswith(";"):
                no_semi = no_semi[:-1].rstrip()
            parts = no_semi.split(",", 1)
            if len(parts) != 2:
                ok_all = False
                break
            rhs_toks = [t.strip() for t in parts[1].split(",")]
            non_pred_idxs = [
                ti
                for ti, t in enumerate(rhs_toks)
                if not re.fullmatch(r"!?(?:UP|P)(?:T|\d+)", t)
            ]
            if not non_pred_idxs:
                ok_all = False
                break
            r_tok_pat = re.compile(rf"^(-?)R{r_dst}$")
            matched_pos = [ti for ti in non_pred_idxs if r_tok_pat.match(rhs_toks[ti])]
            if len(matched_pos) != 1:
                ok_all = False
                break
            ti = matched_pos[0]
            yb = y.base_op.upper()
            if ti == non_pred_idxs[0] and yb != "MOV":
                if (
                    yb in ("IMAD", "IADD", "IADD3", "FADD", "FMUL", "FFMA")
                    and len(non_pred_idxs) >= 2
                    and re.fullmatch(r"R\d+", rhs_toks[non_pred_idxs[1]])
                    and not any(".reuse" in t for t in rhs_toks)
                ):
                    ti_b = non_pred_idxs[1]
                    rhs_toks[ti], rhs_toks[ti_b] = (
                        rhs_toks[ti_b],
                        r_tok_pat.sub(rf"\g<1>UR{u_free}", rhs_toks[ti]),
                    )
                else:
                    ok_all = False
                    break
            else:
                rhs_toks[ti] = r_tok_pat.sub(rf"\g<1>UR{u_free}", rhs_toks[ti])
            new_y_ln = f"{parts[0]}, {', '.join(rhs_toks)} ;"
            if not try_encode(bridge, _extract_insn_body(new_y_ln), kernel.arch):
                ok_all = False
                break
            use_rewrites[y_lno] = new_y_ln

        if ok_all:
            alloc_u.add(u_free)
            rewrites[x_lno] = ldcu_ln
            rewrites.update(use_rewrites)
            rewritten_consumer_lines.update(use_rewrites.keys())
            offloaded_defs.append((x.idx, (r_dst,)))
            hits += 1

    if hits == 0:
        return None, 0
    out_lines = [rewrites.get(i, ln) for i, ln in enumerate(lines)]
    cand_text = "\n".join(out_lines) + ("\n" if had_nl else "")
    if not _verify_offload_liveness(kernel, liveness, cand_text, offloaded_defs, bridge):
        return None, 0
    return cand_text, hits


def _run_ldcu_64(kernel: KernelIR, *, bridge: CubitBridge | None = None) -> tuple[str | None, int]:
    insns = kernel.insns
    if not insns:
        return None, 0
    lines = kernel.raw_text.splitlines()
    insn_lines = locate_insn_lines(kernel.raw_text)
    if len(insn_lines) < len(insns):
        return None, 0
    had_nl = kernel.raw_text.endswith("\n")
    liveness = compute_sound_reg_liveness(kernel, bridge)
    alloc_u = used_ugprs_in_kernel(kernel, bridge)
    rewrites: dict[int, str] = {}
    offloaded_defs: list[tuple[int, tuple[int, ...]]] = []
    hits = 0

    bb_ranges: list[tuple[int, int]] = []
    bb_start = 0
    for i, x in enumerate(insns):
        if i > bb_start and x.label_before:
            bb_ranges.append((bb_start, i))
            bb_start = i
        if x.base_op.upper() in _BB_SPLIT_OPS:
            bb_ranges.append((bb_start, i + 1))
            bb_start = i + 1
    if bb_start < len(insns):
        bb_ranges.append((bb_start, len(insns)))

    for b_lo, b_hi in bb_ranges:
        bb_insns = insns[b_lo:b_hi]
        scalar_defs_at: dict[int, tuple[int, list[int], int]] = {}
        for li, x in enumerate(bb_insns):
            if (
                x.base_op.upper() != "LDC"
                or x.opcode_full.upper() != "LDC"
                or x.guard is not None
                or x.src_gprs()
                or x.src_ugprs()
                or len(x.dst_gprs()) != 1
            ):
                continue
            m_c = re.search(r"c\[0x0\]\[(0x[0-9a-fA-F]+)\]", " ".join(x.operands), re.IGNORECASE)
            if not m_c or m_c.group(1).lower() == "0x37c":
                continue
            rs = x.dst_gprs()[0]
            chain = [li]
            cur_r = rs
            cur_pos = li
            for lj in range(li + 1, len(bb_insns)):
                y = bb_insns[lj]
                r_rd = liveness.uses[b_lo + lj]
                r_wr = liveness.defs[b_lo + lj]
                if cur_r not in r_rd and cur_r not in r_wr:
                    continue
                toks = list(y.operands)
                if (
                    y.guard is None
                    and y.base_op.upper() == "IMAD"
                    and y.opcode_full.upper() == "IMAD"
                    and len(toks) == 4
                    and toks[0] == f"R{cur_r}"
                    and toks[3] == "RZ"
                    and (
                        (re.fullmatch(rf"R{cur_r}(?:\.reuse)?", toks[1]) and (re.fullmatch(r"UR\d+", toks[2]) or _IMM_RE.match(toks[2])))
                        or (re.fullmatch(rf"R{cur_r}(?:\.reuse)?", toks[2]) and (re.fullmatch(r"UR\d+", toks[1]) or _IMM_RE.match(toks[1])))
                    )
                ):
                    chain.append(lj)
                    cur_pos = lj
                    continue
                break
            kill_j: int | None = None
            aborted_cond_write = False
            for lj in range(cur_pos + 1, len(bb_insns)):
                y = bb_insns[lj]
                yb = y.base_op.upper()
                if cur_r in liveness.defs[b_lo + lj]:
                    if is_unconditional_insn(y):
                        kill_j = lj
                    else:
                        aborted_cond_write = True
                    break
                if yb in ("EXIT", "TRAP") and is_unconditional_insn(y):
                    kill_j = lj
                    break
            if kill_j is None and not aborted_cond_write:
                if not (liveness.live_out[b_hi - 1] & (1 << cur_r)):
                    kill_j = len(bb_insns)
            if kill_j is not None:
                scalar_defs_at[cur_pos] = (cur_r, chain, kill_j)

        consumed_scalar_chains: dict[int, int] = {}
        for li, x in enumerate(bb_insns):
            if (
                x.base_op.upper() != "LDC"
                or ".64" not in x.opcode_full.upper()
                or x.guard is not None
                or x.src_gprs()
                or x.src_ugprs()
                or not x.dst_gprs()
            ):
                continue
            rp = x.dst_gprs()[0]
            if rp % 2 != 0:
                continue
            m_c = re.search(r"c\[0x0\]\[(0x[0-9a-fA-F]+)\]", " ".join(x.operands), re.IGNORECASE)
            if not m_c:
                continue

            pair_regs = {rp, rp + 1}
            killed_halves: set[int] = set()
            pair_events: list[tuple[str, int, Any]] = []
            needed_scalars: set[int] = set()
            safe = True
            exited = False
            for lj in range(li + 1, len(bb_insns)):
                y = bb_insns[lj]
                r_rd = liveness.uses[b_lo + lj]
                r_wr = liveness.defs[b_lo + lj]
                touches_rd = r_rd & pair_regs
                touches_wr = r_wr & pair_regs

                if not touches_rd and not touches_wr:
                    if y.base_op.upper() in ("EXIT", "TRAP") and is_unconditional_insn(y):
                        exited = True
                        break
                    continue

                if touches_rd:
                    has_pair_reuse = any(
                        re.search(rf"\bR(?:{rp}|{rp + 1})\.reuse\b", op) for op in y.operands
                    )
                    if y.guard is not None or has_pair_reuse:
                        safe = False
                        break
                    yup = y.opcode_full.upper()
                    yb = y.base_op.upper()
                    toks = list(y.operands)

                    if (
                        yb == "IMAD"
                        and ".WIDE" in yup
                        and len(toks) == 4
                        and toks[0] == f"R{rp}"
                        and toks[3] == f"R{rp}"
                        and (re.fullmatch(r"UR\d+", toks[2]) or _IMM_RE.match(toks[2]))
                    ):
                        m_ra = re.fullmatch(r"R(\d+)(?:\.reuse)?", toks[1])
                        if not m_ra:
                            safe = False
                            break
                        rs_num = int(m_ra.group(1))
                        s_hit = None
                        for s_def_li, (s_r, _s_chain, s_kill) in scalar_defs_at.items():
                            if s_r == rs_num and s_def_li < lj <= s_kill:
                                s_hit = s_def_li
                                break
                        if s_hit is None:
                            safe = False
                            break
                        needed_scalars.add(s_hit)
                        pair_events.append(("uimad_wide", lj, (yup, s_hit, toks[2])))
                        continue

                    if (
                        yb == "IADD"
                        and ".64" in yup
                        and len(toks) == 3
                        and toks[0] == f"R{rp}"
                        and toks[1] == f"R{rp}"
                        and (re.fullmatch(r"UR\d+", toks[2]) or _IMM_RE.match(toks[2]))
                    ):
                        pair_events.append(("uiadd3_64", lj, toks[2]))
                        continue

                    if (
                        yb == "IADD"
                        and ".64" in yup
                        and len(toks) == 3
                        and not y.src_ugprs()
                        and re.fullmatch(r"R\d+", toks[0])
                    ):
                        m1 = re.fullmatch(r"(-?)R(\d+)(?:\.reuse)?", toks[1])
                        m2 = re.fullmatch(r"(-?)R(\d+)(?:\.reuse)?", toks[2])
                        if m1 and m2:
                            r1, r2 = int(m1.group(2)), int(m2.group(2))
                            if r2 == rp and r1 not in pair_regs and not m2.group(1):
                                pair_events.append(("bridge_iadd64", lj, (toks[0], toks[1])))
                            elif r1 == rp and r2 not in pair_regs and not m1.group(1):
                                pair_events.append(("bridge_iadd64", lj, (toks[0], toks[2])))
                            else:
                                safe = False
                                break
                            if toks[0] == f"R{rp}":
                                killed_halves.update(pair_regs)
                                break
                            continue

                    if (
                        yb == "MOV"
                        and ".64" in yup
                        and len(toks) == 2
                        and re.fullmatch(r"R\d+", toks[0])
                        and toks[1] == f"R{rp}"
                    ):
                        pair_events.append(("bridge_mov64", lj, toks[0]))
                        if toks[0] == f"R{rp}":
                            killed_halves.update(pair_regs)
                            break
                        continue

                    if (
                        yb == "IMAD"
                        and ".WIDE" in yup
                        and len(toks) == 4
                        and not y.src_ugprs()
                        and re.fullmatch(r"R\d+", toks[0])
                        and re.fullmatch(r"R\d+(?:\.reuse)?", toks[1])
                        and re.fullmatch(r"R\d+(?:\.reuse)?", toks[2])
                        and toks[3] == f"R{rp}"
                    ):
                        r1_m = re.match(r"R(\d+)", toks[1])
                        r2_m = re.match(r"R(\d+)", toks[2])
                        if r1_m and r2_m and int(r1_m.group(1)) not in pair_regs and int(r2_m.group(1)) not in pair_regs:
                            pair_events.append(("bridge_imad_wide", lj, (yup, toks[0], toks[1], toks[2])))
                            if toks[0] == f"R{rp}":
                                killed_halves.update(pair_regs)
                                break
                            continue

                    safe = False
                    break

                if touches_wr:
                    if not is_unconditional_insn(y):
                        safe = False
                        break
                    killed_halves.update(touches_wr)
                    if killed_halves == pair_regs:
                        break

            dead_after_bb = not any(liveness.live_out[b_hi - 1] & (1 << r) for r in pair_regs)
            if not safe or not pair_events or (killed_halves != pair_regs and not exited and not dead_after_bb):
                continue

            scalars_ok = True
            for s_def_li in needed_scalars:
                if s_def_li in consumed_scalar_chains:
                    continue
                s_r, _s_chain, s_kill = scalar_defs_at[s_def_li]
                allowed_readers = {ev[1] for ev in pair_events if ev[0] == "uimad_wide" and ev[2][1] == s_def_li}
                for lj in range(s_def_li + 1, min(s_kill, len(bb_insns))):
                    if lj in allowed_readers:
                        continue
                    if s_r in liveness.uses[b_lo + lj]:
                        scalars_ok = False
                        break
                if not scalars_ok:
                    break
            if not scalars_ok:
                continue

            temp_alloc = set(alloc_u)
            up = find_free_ur_pair(kernel, bridge, min_ur=4, max_ur=60, exclude=temp_alloc)
            if up is None:
                continue
            temp_alloc.update({up, up + 1})

            new_scalar_urs: dict[int, int] = {}
            for s_def_li in sorted(needed_scalars):
                if s_def_li in consumed_scalar_chains:
                    new_scalar_urs[s_def_li] = consumed_scalar_chains[s_def_li]
                else:
                    us = find_free_ur(kernel, bridge, min_ur=4, max_ur=60, exclude=temp_alloc)
                    if us is None:
                        scalars_ok = False
                        break
                    temp_alloc.add(us)
                    new_scalar_urs[s_def_li] = us
            if not scalars_ok:
                continue

            cand_rw: dict[int, str] = {}
            cand_offloaded: list[tuple[int, tuple[int, ...]]] = []
            for s_def_li, us in new_scalar_urs.items():
                if s_def_li in consumed_scalar_chains:
                    continue
                s_r, s_chain, _ = scalar_defs_at[s_def_li]
                for step_idx, sc_li in enumerate(s_chain):
                    sc_ins = bb_insns[sc_li]
                    sc_lno = insn_lines[sc_ins.idx]
                    orig_ln = rewrites.get(sc_lno, lines[sc_lno])
                    if step_idx == 0:
                        cand_rw[sc_lno] = re.sub(rf"\bLDC\s+R{s_r}\b", f"LDCU UR{us}", orig_ln, count=1)
                    else:
                        toks = list(sc_ins.operands)
                        other = toks[2] if re.fullmatch(rf"R{s_r}(?:\.reuse)?", toks[1]) else toks[1]
                        cand_rw[sc_lno] = _replace_ctrl_op(
                            orig_ln, f"UIMAD UR{us}, UR{us}, {other}, URZ", min_stall=13
                        )
                    cand_offloaded.append((sc_ins.idx, (s_r,)))
                consumed_scalar_chains[s_def_li] = us

            x_lno = insn_lines[x.idx]
            orig_x = rewrites.get(x_lno, lines[x_lno])
            cand_rw[x_lno] = re.sub(rf"\bLDC\.64\s+R{rp}\b", f"LDCU.64 UR{up}", orig_x, count=1)
            cand_offloaded.append((x.idx, (rp, rp + 1)))

            for kind, lj, payload in pair_events:
                y = bb_insns[lj]
                y_lno = insn_lines[y.idx]
                orig_y = rewrites.get(y_lno, lines[y_lno])
                if kind == "uimad_wide":
                    yup, s_def_li, b_tok = payload
                    us = new_scalar_urs[s_def_li]
                    cand_rw[y_lno] = _replace_ctrl_op(
                        orig_y, f"U{yup} UR{up}, UR{us}, {b_tok}, UR{up}", min_stall=13
                    )
                elif kind == "uiadd3_64":
                    b_tok = payload
                    cand_rw[y_lno] = _replace_ctrl_op(
                        orig_y, f"UIADD3.64 UR{up}, UPT, UPT, UR{up}, {b_tok}, URZ", min_stall=13
                    )
                elif kind == "bridge_iadd64":
                    rd_tok, ra_tok = payload
                    cand_rw[y_lno] = _replace_ctrl_op(orig_y, f"IADD.64 {rd_tok}, {ra_tok}, UR{up}")
                elif kind == "bridge_mov64":
                    rd_tok = payload
                    cand_rw[y_lno] = _replace_ctrl_op(orig_y, f"MOV.64 {rd_tok}, UR{up}")
                elif kind == "bridge_imad_wide":
                    yup, rd_tok, ra_tok, rb_tok = payload
                    cand_rw[y_lno] = _replace_ctrl_op(orig_y, f"{yup} {rd_tok}, {ra_tok}, {rb_tok}, UR{up}")

            alloc_u = temp_alloc
            rewrites.update(cand_rw)
            offloaded_defs.extend(cand_offloaded)
            hits += 1

    if hits == 0:
        return None, 0
    out_lines = [rewrites.get(i, ln) for i, ln in enumerate(lines)]
    cand_text = "\n".join(out_lines) + ("\n" if had_nl else "")
    if not _verify_offload_liveness(kernel, liveness, cand_text, offloaded_defs, bridge):
        return None, 0
    return cand_text, hits


class LdcuOffloadPass:
    """In-place zero-offset-shift `LDC[.64]` -> `LDCU[.64]` (+ uniform chain) offload."""

    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, mode: str = "32", bridge: CubitBridge | None = None) -> None:
        m = (mode or "32").strip().lower()
        if m not in ("32", "64", "both"):
            raise ValueError(f"Unknown ldcu-offload mode: {mode!r} (expected 32, 64, or both)")
        self.mode = m
        self.name = "ldcu-offload" if m == "32" else f"ldcu-offload:{m}"
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []
        cur_text = kernel.raw_text
        total_hits = 0
        if self.mode in ("32", "both"):
            res32, h32 = _run_ldcu_32(kernel, bridge=self.bridge)
            if res32 is not None and h32 > 0:
                cur_text = res32
                total_hits += h32
        if self.mode in ("64", "both"):
            k_in = parse_frozen_sass(cur_text, arch=kernel.arch)[0] if cur_text != kernel.raw_text else kernel
            res64, h64 = _run_ldcu_64(k_in, bridge=self.bridge)
            if res64 is not None and h64 > 0:
                cur_text = res64
                total_hits += h64
        if total_hits <= 0 or cur_text == kernel.raw_text:
            return []
        return [
            Site(
                insn_idx=0,
                end_idx=len(kernel.insns),
                detail=f"LDCU offload ({self.mode}): {total_hits} chain(s) offloaded in-place (0 offset shift)",
                metadata={"rewritten_sass": cur_text, "hits": total_hits, "mode": self.mode},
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
                detail="No LDC->LDCU offload sites found.",
            )
        site = sites[0]
        new_sass = str(site.metadata.get("rewritten_sass", kernel.raw_text))
        hits = int(site.metadata.get("hits", 0))
        changed = new_sass != kernel.raw_text and hits > 0
        return RewriteResult(
            pass_name=self.name,
            applied=changed,
            sites_found=hits,
            sites_applied=hits if changed else 0,
            sass_text=new_sass if changed else kernel.raw_text,
            detail=site.detail,
        )
