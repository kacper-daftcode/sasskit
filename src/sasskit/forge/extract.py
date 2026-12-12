"""Auto-extraction of hot-loop contracts (`live_in`/`live_out`, TMEM, barriers, template SASS).

Uses `cubit.cfg_analyze` + `cubit.reg_liveness` + `cubit.pred_liveness` whenever
`cubit` is available, with a complete pure-Python backward dataflow fallback so
offline analysis always works deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import (
    KernelIR,
    NaturalLoop,
    _INLINE_LABEL_RE,
    _LABEL_ONLY_RE,
    _strip_comment,
    parse_frozen_sass,
    split_sass_kernels,
)

FORGE_LOOP_BEGIN = "// FORGE_LOOP_BEGIN"
FORGE_LOOP_END = "// FORGE_LOOP_END"

_TMEM_OPS = frozenset({
    "LDTM",
    "STTM",
    "UTCHMMA",
    "UTCQMMA",
    "UTCCP",
    "UTCBAR",
    "UTCATOMSWS",
    "UTMALDG",
    "UTMASTG",
})

_B300_ONLY_OPS = frozenset({
    "LDTM",
    "STTM",
    "UTCHMMA",
    "UTCQMMA",
    "UTCCP",
    "UTCBAR",
    "FFMA2",
    "FMUL2",
    "FADD2",
    "CREDUX",
})


@dataclass
class HotLoopContract:
    """Self-contained register/barrier contract and template for one hot loop."""

    kernel_name: str
    arch: str
    loop_idx: int
    header_idx: int
    body_start: int
    body_end: int
    live_in_r: list[int]
    live_out_r: list[int]
    live_in_ur: list[int]
    live_out_ur: list[int]
    live_in_p: list[int]
    live_out_p: list[int]
    clobbered_r: list[int]
    uses_tmem: bool
    active_barriers: list[int]
    template_sass: str
    original_loop_lines: list[str]
    live_in_up: list[int] = field(default_factory=list)
    live_out_up: list[int] = field(default_factory=list)
    header_label: str = ""
    backedge_indices: list[int] = field(default_factory=list)
    liveness_source: str = "cubit"

    @property
    def loop_insn_count(self) -> int:
        return max(0, self.body_end - self.body_start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "sasskit-forge-contract-1",
            "kernel_name": self.kernel_name,
            "arch": self.arch,
            "loop_idx": self.loop_idx,
            "header_idx": self.header_idx,
            "header_label": self.header_label,
            "body_start": self.body_start,
            "body_end": self.body_end,
            "backedge_indices": list(self.backedge_indices),
            "live_in_r": list(self.live_in_r),
            "live_out_r": list(self.live_out_r),
            "live_in_ur": list(self.live_in_ur),
            "live_out_ur": list(self.live_out_ur),
            "live_in_p": list(self.live_in_p),
            "live_out_p": list(self.live_out_p),
            "live_in_up": list(self.live_in_up),
            "live_out_up": list(self.live_out_up),
            "clobbered_r": list(self.clobbered_r),
            "uses_tmem": self.uses_tmem,
            "active_barriers": list(self.active_barriers),
            "liveness_source": self.liveness_source,
            "template_sass": self.template_sass,
            "original_loop_lines": list(self.original_loop_lines),
        }


def _infer_arch_from_sass(sass_text: str, kernel: KernelIR) -> str:
    canon = canonical_arch(kernel.arch)
    if canon not in ("auto", "unknown"):
        return canon
    if ";; era=sm100" in sass_text:
        return "sm_103a"
    if any(ins.base_op.upper() in _B300_ONLY_OPS for ins in kernel.insns):
        return "sm_103a"
    return "sm_120"


def _extract_top_header_lines(sass_text: str) -> list[str]:
    """Capture top-level directives before the first `.entry`/`.func` (e.g. `.target`, `;; era=`)."""
    headers: list[str] = []
    for raw_line in sass_text.splitlines():
        s = raw_line.strip()
        clean = _strip_comment(raw_line).strip()
        if clean.startswith((".entry ", ".func ")):
            break
        if s.startswith(";; era=") or clean.startswith((".version ", ".target ", ".address_size ")):
            headers.append(raw_line)
    return headers


def _locate_kernel_insn_lines(kernel_text: str) -> list[int]:
    """Map each ``SassInsn.idx`` in a single kernel's raw text to its 0-based line number."""
    lines = kernel_text.splitlines()
    insn_lines: list[int] = []
    in_kernel = False

    for lineno, raw_line in enumerate(lines):
        if raw_line.strip().startswith(";; era="):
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
            if clean.startswith("[") or clean.endswith(";"):
                in_kernel = True
            else:
                continue
        if _LABEL_ONLY_RE.match(clean):
            continue
        if not clean.startswith("["):
            m_inl = _INLINE_LABEL_RE.match(clean)
            if m_inl:
                clean = m_inl.group(2).strip()
                if not clean:
                    continue
        if clean.startswith("."):
            continue
        insn_lines.append(lineno)

    return insn_lines


def _compute_generic_liveness(
    kernel: KernelIR,
    uses_per_insn: list[set[int]],
    defs_per_insn: list[set[int]],
) -> tuple[list[set[int]], list[set[int]]]:
    """Pure-Python backward dataflow liveness over ``kernel.blocks``."""
    n = len(kernel.insns)
    if n == 0 or not kernel.blocks:
        return [set() for _ in range(n)], [set() for _ in range(n)]

    num_b = len(kernel.blocks)
    b_use: list[set[int]] = [set() for _ in range(num_b)]
    b_def: list[set[int]] = [set() for _ in range(num_b)]
    for blk in kernel.blocks:
        u_acc: set[int] = set()
        d_acc: set[int] = set()
        for i in range(blk.start, blk.end):
            u_acc |= uses_per_insn[i] - d_acc
            d_acc |= defs_per_insn[i]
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
    for blk in kernel.blocks:
        curr = set(b_out[blk.id])
        for i in range(blk.end - 1, blk.start - 1, -1):
            live_out[i] = set(curr)
            curr = uses_per_insn[i] | (curr - defs_per_insn[i])
            live_in[i] = set(curr)
    return live_in, live_out


def _is_guarded_conditional(ins: Any) -> bool:
    if ins.guard is None:
        return False
    gp = ins.guard_pred()
    return gp is not None and gp[0] not in ("PT", "UPT")


def _extract_upred_uses(ins: Any) -> set[int]:
    import re

    out: set[int] = set()
    gp = ins.guard_pred()
    if gp and gp[0].startswith("UP") and gp[0] != "UPT":
        out.add(int(gp[0][2:]))
    dsts = set(ins.dst_upreds())
    for op in ins.operands[1:]:
        for m in re.finditer(r"\bUP([0-6])\b", op):
            v = int(m.group(1))
            if v not in dsts:
                out.add(v)
    return out


def _python_gpr_uses(ins: Any) -> set[int]:
    """GPR sources of ``ins`` including 64-bit ``IMAD.WIDE`` addend pair ``Rc:Rc+1``."""
    uses = set(ins.src_gprs())
    if ins.base_op.upper() == "IMAD" and ins.has_modifier("WIDE") and ins.operands:
        import re

        last_op = ins.operands[-1].strip().lstrip("-|!")
        m = re.match(r"^R(\d+)\b", last_op)
        if m:
            rc = int(m.group(1))
            if rc + 1 < 255:
                uses.add(rc)
                uses.add(rc + 1)
    return uses


def _python_loop_liveness(
    kernel: KernelIR,
    loop: NaturalLoop,
) -> dict[str, list[int]]:
    """Pure-Python fallback computing live-in/out for R, UR, P, UP and clobbered R."""
    n = len(kernel.insns)
    body_set = set(loop.body_insns)
    header = loop.header

    # Exit target instructions from block CFG
    exit_targets: set[int] = set()
    for blk in kernel.blocks:
        if any(i in body_set for i in range(blk.start, blk.end)):
            for sbid in blk.succ:
                if 0 <= sbid < len(kernel.blocks):
                    s_start = kernel.blocks[sbid].start
                    if s_start not in body_set:
                        exit_targets.add(s_start)
    if not exit_targets and loop.end < n:
        exit_targets.add(loop.end)

    # GPR liveness (with IMAD.WIDE 64-bit addend span matching cubit.reg_liveness)
    r_uses = [_python_gpr_uses(ins) for ins in kernel.insns]
    r_defs = [set() if _is_guarded_conditional(ins) else set(ins.dst_gprs()) for ins in kernel.insns]
    r_in, _r_out = _compute_generic_liveness(kernel, r_uses, r_defs)
    live_in_r = sorted(r_in[header]) if 0 <= header < n else []
    live_out_r = sorted(set().union(*(r_in[s] for s in exit_targets if 0 <= s < n))) if exit_targets else []

    # UR liveness
    ur_uses = [set(ins.src_ugprs()) for ins in kernel.insns]
    ur_defs = [set() if _is_guarded_conditional(ins) else set(ins.dst_ugprs()) for ins in kernel.insns]
    ur_in, _ = _compute_generic_liveness(kernel, ur_uses, ur_defs)
    live_in_ur = sorted(ur_in[header]) if 0 <= header < n else []
    live_out_ur = sorted(set().union(*(ur_in[s] for s in exit_targets if 0 <= s < n))) if exit_targets else []

    # P liveness
    p_uses = [set(ins.src_preds()) for ins in kernel.insns]
    p_defs = [set() if _is_guarded_conditional(ins) else set(ins.dst_preds()) for ins in kernel.insns]
    p_in, _ = _compute_generic_liveness(kernel, p_uses, p_defs)
    live_in_p = sorted(p_in[header]) if 0 <= header < n else []
    live_out_p = sorted(set().union(*(p_in[s] for s in exit_targets if 0 <= s < n))) if exit_targets else []

    # UP liveness
    up_uses = [_extract_upred_uses(ins) for ins in kernel.insns]
    up_defs = [set() if _is_guarded_conditional(ins) else set(ins.dst_upreds()) for ins in kernel.insns]
    up_in, _ = _compute_generic_liveness(kernel, up_uses, up_defs)
    live_in_up = sorted(up_in[header]) if 0 <= header < n else []
    live_out_up = sorted(set().union(*(up_in[s] for s in exit_targets if 0 <= s < n))) if exit_targets else []

    clobbered: set[int] = set()
    for i in loop.body_insns:
        if 0 <= i < n:
            clobbered.update(kernel.insns[i].dst_gprs())

    return {
        "live_in_r": live_in_r,
        "live_out_r": live_out_r,
        "live_in_ur": live_in_ur,
        "live_out_ur": live_out_ur,
        "live_in_p": live_in_p,
        "live_out_p": live_out_p,
        "live_in_up": live_in_up,
        "live_out_up": live_out_up,
        "clobbered_r": sorted(clobbered),
    }


def _cubit_loop_liveness(
    kernel_text: str,
    kernel_name: str,
    arch: str,
    loop: NaturalLoop,
    bridge: CubitBridge,
) -> dict[str, list[int]] | None:
    """Use `cubit.reg_liveness` and `cubit.pred_liveness` for exact loop boundary liveness."""
    if not (bridge.has_func("reg_liveness") and bridge.has_func("pred_liveness")):
        return None
    try:
        reg_reports = bridge.reg_liveness(kernel_text, arch=arch)
        pred_reports = bridge.pred_liveness(kernel_text, mode="strict", arch=arch)
    except Exception:
        try:
            reg_reports = bridge.reg_liveness(kernel_text, arch=arch)
            pred_reports = bridge.pred_liveness(kernel_text, mode="compat", arch=arch)
        except Exception:
            return None

    reg_k = next((r for r in reg_reports if r.get("name") == kernel_name), reg_reports[0] if reg_reports else None)
    pred_k = next((r for r in pred_reports if r.get("name") == kernel_name), pred_reports[0] if pred_reports else None)
    if not reg_k or not pred_k:
        return None

    reg_rows: list[dict[str, Any]] = list(reg_k.get("ins", ()))
    pred_rows: list[dict[str, Any]] = list(pred_k.get("ins", ()))
    n = len(reg_rows)
    if n == 0 or len(pred_rows) != n or not (0 <= loop.header < n):
        return None

    body_set = set(loop.body_insns)
    exit_targets: set[int] = set()
    for i in body_set:
        if 0 <= i < n:
            for s in reg_rows[i].get("succ", ()):
                si = int(s)
                if si not in body_set and 0 <= si < n:
                    exit_targets.add(si)
    if not exit_targets and loop.end < n:
        exit_targets.add(loop.end)

    hdr = loop.header
    live_in_r = sorted({int(x) for x in reg_rows[hdr].get("live_in", ())})
    live_in_ur = sorted({int(x) for x in reg_rows[hdr].get("ulive_in", ())})
    live_in_p = sorted({int(x) for x in pred_rows[hdr].get("live_in", ())})
    live_in_up = sorted({int(x) for x in pred_rows[hdr].get("ulive_in", ())})

    live_out_r_set: set[int] = set()
    live_out_ur_set: set[int] = set()
    live_out_p_set: set[int] = set()
    live_out_up_set: set[int] = set()
    for s in exit_targets:
        live_out_r_set.update(int(x) for x in reg_rows[s].get("live_in", ()))
        live_out_ur_set.update(int(x) for x in reg_rows[s].get("ulive_in", ()))
        live_out_p_set.update(int(x) for x in pred_rows[s].get("live_in", ()))
        live_out_up_set.update(int(x) for x in pred_rows[s].get("ulive_in", ()))

    clobbered: set[int] = set()
    for i in body_set:
        if 0 <= i < n:
            clobbered.update(int(x) for x in reg_rows[i].get("defs", ()))

    return {
        "live_in_r": live_in_r,
        "live_out_r": sorted(live_out_r_set),
        "live_in_ur": live_in_ur,
        "live_out_ur": sorted(live_out_ur_set),
        "live_in_p": live_in_p,
        "live_out_p": sorted(live_out_p_set),
        "live_in_up": live_in_up,
        "live_out_up": sorted(live_out_up_set),
        "clobbered_r": sorted(clobbered),
    }


def _collect_loop_hardware_state(kernel: KernelIR, loop: NaturalLoop) -> tuple[bool, list[int]]:
    """Detect TMEM usage and active scoreboard barriers (0..5) inside ``loop``."""
    uses_tmem = False
    barriers: set[int] = set()
    n = len(kernel.insns)

    for i in loop.body_insns:
        if not (0 <= i < n):
            continue
        ins = kernel.insns[i]
        op = ins.base_op.upper()
        if op in _TMEM_OPS or "tmem[" in ins.raw_line.lower():
            uses_tmem = True
        if ins.ctrl is not None:
            barriers.update(ins.ctrl.wait_barriers())
            if ins.ctrl.read_bar is not None:
                barriers.add(ins.ctrl.read_bar)
            if ins.ctrl.write_bar is not None:
                barriers.add(ins.ctrl.write_bar)

    return uses_tmem, sorted(barriers)


def extract_hot_loop_contract(
    sass_text: str,
    kernel_name: str | None = None,
    loop_idx: int = 0,
    bridge: CubitBridge | None = None,
) -> HotLoopContract:
    """Extract a `HotLoopContract` + re-assemblable template for a hot loop in `sass_text`.

    Uses `cubit.cfg_analyze`, `cubit.reg_liveness`, and `cubit.pred_liveness` when
    available (with automatic pure-Python fallback). Natural loops are ranked largest
    first so ``loop_idx=0`` selects the largest hot loop.
    """
    br = bridge or CubitBridge()

    # Isolate single-kernel text when multi-kernel input is supplied
    top_headers = _extract_top_header_lines(sass_text)
    kernel_map = split_sass_kernels(sass_text)
    target_text = sass_text
    if kernel_map:
        if kernel_name is not None:
            if kernel_name in kernel_map:
                target_text = kernel_map[kernel_name]
            else:
                matches = [k for k in kernel_map if kernel_name in k]
                if not matches:
                    raise ValueError(f"Kernel {kernel_name!r} not found in SASS input.")
                target_text = kernel_map[matches[0]]
        else:
            target_text = next(iter(kernel_map.values()))

    # Preliminary parse to determine arch before invoking cubit table-sensitive functions
    pre_kernels = parse_frozen_sass(target_text)
    if not pre_kernels:
        raise ValueError("No kernels found in SASS text.")
    pre_k = pre_kernels[0]
    resolved_arch = _infer_arch_from_sass(target_text, pre_k)

    cfg_reports = None
    if br.has_func("cfg_analyze"):
        try:
            cfg_reports = br.cfg_analyze(target_text, arch=resolved_arch)
        except Exception:
            cfg_reports = None

    kernels = parse_frozen_sass(target_text, arch=resolved_arch, cfg_reports=cfg_reports)
    if not kernels:
        raise ValueError("Failed to parse kernel from SASS text.")
    k = kernels[0]
    if kernel_name is not None and k.name != kernel_name:
        for cand in kernels:
            if cand.name == kernel_name or kernel_name in cand.name:
                k = cand
                break

    if not k.loops:
        raise ValueError(f"No natural loops found in kernel {k.name!r}.")

    # Rank largest hot loop first so loop_idx=0 picks the primary hot loop
    ranked_loops = sorted(k.loops, key=lambda lp: (-lp.insn_count, -lp.depth, lp.start))
    if loop_idx < 0 or loop_idx >= len(ranked_loops):
        raise IndexError(
            f"loop_idx={loop_idx} out of range for kernel {k.name!r} (found {len(ranked_loops)} loop(s))."
        )
    loop = ranked_loops[loop_idx]

    # Exact liveness via cubit (with pure-Python fallback)
    liveness_source = "cubit"
    liv = _cubit_loop_liveness(target_text, k.name, resolved_arch, loop, br)
    if liv is None:
        liveness_source = "python"
        liv = _python_loop_liveness(k, loop)

    uses_tmem, active_barriers = _collect_loop_hardware_state(k, loop)

    # Slice the kernel lines cleanly around [loop.start, loop.end)
    kernel_lines = k.raw_text.splitlines()
    insn_line_map = _locate_kernel_insn_lines(k.raw_text)
    if len(insn_line_map) < loop.end:
        raise RuntimeError(
            f"Instruction line map mismatch for kernel {k.name!r}: "
            f"mapped {len(insn_line_map)} lines, loop ends at {loop.end}."
        )

    start_line = insn_line_map[loop.start]
    end_line = insn_line_map[loop.end - 1]

    # Pull standalone header label(s) immediately preceding body_start into the loop span
    hdr_labels = set(k.insns[loop.start].label_before) if loop.start < len(k.insns) else set()
    while start_line > 0 and hdr_labels:
        prev_clean = _strip_comment(kernel_lines[start_line - 1]).strip()
        m_lbl = _LABEL_ONLY_RE.match(prev_clean)
        if m_lbl and m_lbl.group(1) in hdr_labels:
            start_line -= 1
        else:
            break

    header_label = ""
    if 0 <= loop.header < len(k.insns) and k.insns[loop.header].label_before:
        header_label = k.insns[loop.header].label_before[0]
    elif 0 <= loop.start < len(k.insns) and k.insns[loop.start].label_before:
        header_label = k.insns[loop.start].label_before[0]

    original_loop_lines = kernel_lines[start_line : end_line + 1]
    prefix_lines = kernel_lines[:start_line]
    suffix_lines = kernel_lines[end_line + 1 :]

    # Preserve top-level `.target` / `;; era=` lines if they aren't already in prefix
    extra_top: list[str] = []
    for hl in top_headers:
        if hl not in prefix_lines:
            extra_top.append(hl)

    template_lines = (
        extra_top
        + prefix_lines
        + [FORGE_LOOP_BEGIN, FORGE_LOOP_END]
        + suffix_lines
    )
    template_sass = "\n".join(template_lines) + "\n"

    return HotLoopContract(
        kernel_name=k.name,
        arch=resolved_arch,
        loop_idx=loop_idx,
        header_idx=loop.header,
        body_start=loop.start,
        body_end=loop.end,
        live_in_r=liv["live_in_r"],
        live_out_r=liv["live_out_r"],
        live_in_ur=liv["live_in_ur"],
        live_out_ur=liv["live_out_ur"],
        live_in_p=liv["live_in_p"],
        live_out_p=liv["live_out_p"],
        clobbered_r=liv["clobbered_r"],
        uses_tmem=uses_tmem,
        active_barriers=active_barriers,
        template_sass=template_sass,
        original_loop_lines=original_loop_lines,
        live_in_up=liv["live_in_up"],
        live_out_up=liv["live_out_up"],
        header_label=header_label,
        backedge_indices=list(loop.backedges),
        liveness_source=liveness_source,
    )


def inject_loop_into_template(
    contract: HotLoopContract,
    new_loop_lines: Sequence[str] | str,
) -> str:
    """Inject ``new_loop_lines`` between ``// FORGE_LOOP_BEGIN`` and ``// FORGE_LOOP_END``.

    Automatically preserves ``contract.header_label`` if it is missing from ``new_loop_lines``,
    returning a complete re-assemblable `.sass` program.
    """
    if isinstance(new_loop_lines, str):
        body = new_loop_lines.splitlines()
    else:
        body = [str(ln).rstrip("\r\n") for ln in new_loop_lines]

    # Ensure the original loop entry label stays defined if callers omitted it
    if contract.header_label:
        lbl_prefix = f"{contract.header_label}:"
        has_hdr = any(
            _strip_comment(ln).lstrip().startswith(lbl_prefix) for ln in body
        )
        if not has_hdr:
            body = [lbl_prefix] + body

    tpl_lines = contract.template_sass.splitlines()
    begin_idx: int | None = None
    end_idx: int | None = None
    for idx, ln in enumerate(tpl_lines):
        s = ln.strip()
        if s == FORGE_LOOP_BEGIN and begin_idx is None:
            begin_idx = idx
        elif s == FORGE_LOOP_END and begin_idx is not None:
            end_idx = idx
            break

    if begin_idx is None or end_idx is None or end_idx <= begin_idx:
        raise ValueError(
            f"Template SASS for {contract.kernel_name!r} is missing "
            f"{FORGE_LOOP_BEGIN!r} / {FORGE_LOOP_END!r} markers."
        )

    out_lines = (
        tpl_lines[: begin_idx + 1]
        + body
        + tpl_lines[end_idx:]
    )
    return "\n".join(out_lines) + "\n"
