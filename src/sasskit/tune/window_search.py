"""Stage 2 Micro-Search over hot windows using `cubit` M4.7 replay (`SchedKernelPlan.orders`).

Explores legal instruction permutations inside anchor-free segments of hot loop windows via
physics-informed operators:
1. B300 `FFMA2 x {IMAD, HFMA2}` d=1 anti-pairing separation (#007).
2. SM120 Class A / Port B / Class S balancing inside 8-32 op windows (#005).
3. Load hoisting / load burst clustering.
4. Legal neighbor swaps / window rotations + targeted phase-boundary yield toggles (#011).

Every single proposed order is machine-validated by `cubit.sched_apply` under the M4.7
replay contract (``{"kernels": {name: {"windows": [[s, e]], "orders": [perm]}}}``) and
gated through Gate 0 + Gate 1 (``legality_diff == 0``) + Gate 2 (``cost_*.json``).
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from sasskit.audit.engine import SM103A_FAMILY, SM120_FAMILY, AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.certify.funnel import CandidateCert, CertificationFunnel, score_sass_cost
from sasskit.ir.model import ControlWord, KernelIR, SassInsn, parse_frozen_sass
from sasskit.ir.windows import extract_loop_windows
from sasskit.tune.portfolio import strip_control_codes

_FFMA2_OPS = frozenset({"FFMA2", "FMUL2", "FADD2"})
_B300_ANTI_PARTNERS = frozenset({"IMAD", "HFMA2", "HADD2", "HMUL2"})

_SM120_PORT_B = frozenset({"LOP3", "PRMT", "SHF"})
_SM120_CLASS_A = frozenset({
    "IADD3", "IMAD", "FFMA", "FADD", "FMUL", "HFMA2", "HADD2", "HMUL2", "LEA", "MOV",
})
_SM120_CLASS_S = frozenset({"SGXT", "SEL", "ISETP", "FSEL", "MUFU"})

_LOAD_HOIST_OPS = frozenset({"LDC", "LEA", "IMAD"})

# Anchor opcodes that cannot sit inside a cubit sched_apply window
_ANCHOR_OPS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "TRAP",
    "BSSY", "BSYNC", "WARPSYNC", "BAR", "DEPBAR", "SYNCS", "LDCU",
    "ENDCOLLECTIVE", "NANOSLEEP", "MEMBAR", "ERRBAR", "CGAERRBAR",
    "SETMAXREG", "USETMAXREG",
})

_IDX_ERR_RE = re.compile(r"\(idx\s+(\d+)")
_LABEL_ONLY_LINE_RE = re.compile(r"^\s*[A-Za-z_.][A-Za-z0-9_.$]*:\s*$")
_CTRL_TOKEN_RE = re.compile(r"\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S(\d{2})\]")


@dataclass(frozen=True)
class SubWindowInfo:
    """Validated anchor-free sub-window introspected via ``cubit.sched_pins``."""

    kernel: str
    start: int
    end: int
    movable: tuple[int, ...]
    pins: dict[int, str]
    segments: tuple[tuple[int, ...], ...]

    @property
    def n_movable(self) -> int:
        return len(self.movable)

    @property
    def has_reordable_segment(self) -> bool:
        return any(len(seg) >= 2 for seg in self.segments)


@dataclass
class WindowProposal:
    """One M4.7 replay permutation validated by ``cubit.sched_apply``."""

    window: tuple[int, int]
    order: list[int]
    operator: str
    cost_before: float
    cost_after: float
    moved: int
    sass_text: str
    full_cost: float
    phys_bank_pen: float = 0.0
    phys_serial_pen: float = 0.0
    phys_locality_hits: float = 0.0
    phys_power_burst: float = 0.0


def _score_window_physics(
    order: list[int],
    insns: tuple[SassInsn, ...],
    arch: str,
) -> tuple[float, float, float, float]:
    """Compute lightweight 4-axis physical metrics ``(bank_pen, serial_pen, locality, power_burst)``."""
    from sasskit.physics.features import classify_pipe, estimate_insn_pj_dyn

    bank_pen = 0.0
    serial_pen = 0.0
    locality = 0.0
    power_burst = 0.0
    prev_pipe = "NONE"
    prev_heavy_bank = -1
    prev_s0 = -1
    prev_s1 = -1

    for idx in order:
        ins = insns[idx]
        pipe = classify_pipe(ins.base_op)
        pj = estimate_insn_pj_dyn(ins, arch=arch)
        srcs = ins.src_gprs()
        b0 = sum(1 for r in srcs[:3] if (r & 1) == 0)
        b1 = sum(1 for r in srcs[:3] if (r & 1) == 1)
        hb = 0 if b0 > b1 else (1 if b1 > b0 else -1)
        bp = max(0.0, float(max(b0, b1) - 1))
        if bp > 0.0 and prev_heavy_bank != -1 and hb != -1 and hb != prev_heavy_bank:
            bp = max(0.0, bp - 1.35)
        bank_pen += bp

        if prev_pipe == pipe and pipe in ("CLASS_A", "CLASS_S", "PORT_B"):
            serial_pen += 1.0
        elif {prev_pipe, pipe} == {"CLASS_A", "CLASS_S"}:
            serial_pen -= 0.45
        elif prev_pipe != pipe and prev_pipe != "NONE":
            serial_pen -= 0.15

        s0 = srcs[0] if len(srcs) >= 1 else -1
        s1 = srcs[1] if len(srcs) >= 2 else -1
        if s0 != -1 and s0 == prev_s0:
            locality += 1.0
        if s1 != -1 and s1 == prev_s1:
            locality += 1.0

        power_burst += (pj / 1000.0) * (1.25 if prev_pipe == pipe and pj > 300.0 else 0.6)
        prev_pipe = pipe
        prev_heavy_bank = hb
        prev_s0 = s0
        prev_s1 = s1

    return bank_pen, serial_pen, locality, power_burst


@dataclass
class WindowSearchCandidate:
    """Certified Stage 2 candidate that passed M4.7 replay + Gate 0/1/2."""

    window: tuple[int, int]
    order: list[int]
    operator: str
    cost_before: float
    cost_after: float
    cert: CandidateCert
    cubin_bytes: bytes
    sass_text: str


@dataclass
class WindowSearchResult:
    """Aggregate summary of a Stage 2 windowed micro-search run."""

    kernel_name: str
    arch: str
    strategy: str
    windows_searched: list[tuple[int, int]]
    proposals_tried: int
    proposals_legal: int
    candidates: list[WindowSearchCandidate] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "arch": self.arch,
            "strategy": self.strategy,
            "windows_searched": [list(w) for w in self.windows_searched],
            "proposals_tried": self.proposals_tried,
            "proposals_legal": self.proposals_legal,
            "certified_count": len(self.candidates),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def _call_sched_pins(
    bridge: CubitBridge,
    sass_text: str,
    plan_json: str,
    arch: str,
) -> list[dict[str, Any]]:
    bridge.select_table(arch)
    if bridge.has_func("sched_pins"):
        return list(bridge._mod.sched_pins(sass_text, plan_json))
    raise RuntimeError("cubit.sched_pins is not available on the loaded cubit module")


def _find_label_only_insn_indices(sass_text: str, kernel_name: str) -> set[int]:
    """Identify instruction indices preceded by a standalone ``L_xxx:`` line."""
    indices: set[int] = set()
    in_target = False
    insn_idx = 0
    saw_label_only = False

    for raw_line in sass_text.splitlines():
        s = raw_line.split("//", 1)[0].split("#", 1)[0].strip()
        if s.startswith((".entry ", ".func ")):
            name = s.split(None, 1)[1].strip()
            in_target = name == kernel_name
            insn_idx = 0
            saw_label_only = False
            continue
        if s in (".endentry", ".endfunc") or s.startswith((".endentry ", ".endfunc ")):
            in_target = False
            continue
        if not in_target or not s:
            continue
        if _LABEL_ONLY_LINE_RE.match(s):
            saw_label_only = True
            continue
        if s.startswith(".") and not _CTRL_TOKEN_RE.search(s):
            continue
        if saw_label_only:
            indices.add(insn_idx)
            saw_label_only = False
        insn_idx += 1
    return indices


def _split_anchor_free_ranges(
    kernel: KernelIR,
    window: tuple[int, int],
    label_only_starts: set[int],
) -> list[tuple[int, int]]:
    """Split ``[start, end)`` into maximal contiguous anchor-free, label-only-clean sub-ranges."""
    s, e = max(0, window[0]), min(len(kernel.insns), window[1])
    ranges: list[tuple[int, int]] = []
    cur_start: int | None = None

    for i in range(s, e):
        ins = kernel.insns[i]
        is_anchor = ins.base_op.upper() in _ANCHOR_OPS
        if is_anchor:
            if cur_start is not None and i - cur_start >= 2:
                ranges.append((cur_start, i))
            cur_start = None
            continue
        if i in label_only_starts and cur_start is not None and i > cur_start:
            if i - cur_start >= 2:
                ranges.append((cur_start, i))
            cur_start = i
            continue
        if cur_start is None:
            cur_start = i

    if cur_start is not None and e - cur_start >= 2:
        ranges.append((cur_start, e))
    return ranges


def discover_schedulable_subwindows(
    bridge: CubitBridge,
    sass_text: str,
    kernel_name: str,
    arch: str,
    *,
    raw_windows: list[tuple[int, int]] | None = None,
    audit_plan: AuditPlan | None = None,
    max_windows: int = 5,
) -> list[SubWindowInfo]:
    """Discover anchor-free sub-windows validated by ``cubit.sched_pins`` with >=2 movable ops."""
    canon = canonical_arch(arch)
    bridge.select_table(canon)
    cfg_reports = None
    if bridge.has_func("cfg_analyze"):
        try:
            cfg_reports = bridge.cfg_analyze(sass_text, arch=canon)
        except Exception:
            cfg_reports = None

    kernels = parse_frozen_sass(sass_text, arch=canon, cfg_reports=cfg_reports)
    target = next((k for k in kernels if k.name == kernel_name), kernels[0] if kernels else None)
    if target is None or not target.insns:
        return []

    cand_windows: list[tuple[int, int]] = []
    if raw_windows:
        cand_windows.extend(raw_windows)
    elif audit_plan is not None and audit_plan.target_windows:
        cand_windows.extend(audit_plan.target_windows)
    else:
        loop_wins = extract_loop_windows(target, policy="merged", min_insns=2, fallback_whole_kernel=True)
        cand_windows.extend((w.start, w.end) for w in loop_wins)

    if not cand_windows:
        tail = target.tail if target.tail > 0 else len(target.insns)
        if tail >= 2:
            cand_windows.append((0, tail))

    label_only = _find_label_only_insn_indices(sass_text, target.name)
    queue: list[tuple[int, int]] = []
    for w in cand_windows:
        queue.extend(_split_anchor_free_ranges(target, w, label_only))

    validated: list[SubWindowInfo] = []
    seen_ranges: set[tuple[int, int]] = set()
    budget = 64

    while queue and len(validated) < max_windows and budget > 0:
        budget -= 1
        s, e = queue.pop(0)
        if e - s < 2 or (s, e) in seen_ranges:
            continue
        seen_ranges.add((s, e))

        plan_json = json.dumps({"kernels": {target.name: {"windows": [[s, e]]}}})
        try:
            reps = _call_sched_pins(bridge, sass_text, plan_json, canon)
        except Exception as exc:
            # If cubit reports a specific offending anchor index inside [s, e), split around it
            m = _IDX_ERR_RE.search(str(exc))
            if m:
                bad_idx = int(m.group(1))
                if s <= bad_idx < e:
                    if bad_idx - s >= 2:
                        queue.insert(0, (s, bad_idx))
                    if e - (bad_idx + 1) >= 2:
                        queue.insert(0, (bad_idx + 1, e))
            continue

        if not reps:
            continue
        wrep = reps[0]
        segs = tuple(tuple(int(x) for x in seg) for seg in wrep.get("segments", ()))
        info = SubWindowInfo(
            kernel=str(wrep.get("kernel", target.name)),
            start=int(wrep["start"]),
            end=int(wrep["end"]),
            movable=tuple(int(x) for x in wrep.get("movable", ())),
            pins={int(k): str(v) for k, v in wrep.get("pins", {}).items()},
            segments=segs,
        )
        if info.has_reordable_segment:
            validated.append(info)

    # Prefer sub-windows with the largest movable segments first
    validated.sort(key=lambda w: (-max(len(s) for s in w.segments), -w.n_movable, w.start))
    return validated[:max_windows]


def validate_replay_order(
    bridge: CubitBridge,
    sass_text: str,
    kernel_name: str,
    window: tuple[int, int],
    order: list[int],
    cost_json: str,
    *,
    arch: str,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Validate and materialize one M4.7 replay permutation via ``cubit.sched_apply``."""
    plan = {
        "kernels": {
            kernel_name: {
                "windows": [[window[0], window[1]]],
                "orders": [order],
            }
        }
    }
    try:
        out_text, reports = bridge.sched_apply(
            sass_text,
            json.dumps(plan),
            cost_json,
            arch=arch,
        )
    except Exception as exc:
        return False, None, {"error": str(exc)}

    win_rep: dict[str, Any] = {}
    for krep in reports:
        if krep.get("name") == kernel_name and krep.get("windows"):
            win_rep = dict(krep["windows"][0])
            break
    if not win_rep and reports and reports[0].get("windows"):
        win_rep = dict(reports[0]["windows"][0])

    return True, out_text, win_rep


def _apply_segment_order(
    base_order: list[int],
    win_start: int,
    seg: tuple[int, ...],
    new_seg_values: list[int],
) -> list[int]:
    out = list(base_order)
    for pos, val in zip(seg, new_seg_values):
        out[pos - win_start] = val
    return out


def _generate_physics_neighbors(
    current_order: list[int],
    subwin: SubWindowInfo,
    insns: tuple[SassInsn, ...],
    arch: str,
    *,
    max_neighbors: int = 24,
    rng: random.Random | None = None,
) -> list[tuple[str, list[int]]]:
    """Generate targeted physics-informed + local-swap permutations inside movable segments."""
    canon = canonical_arch(arch)
    ws = subwin.start
    neighbors: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = {tuple(current_order)}

    def add(op_name: str, cand_order: list[int]) -> None:
        key = tuple(cand_order)
        if key not in seen:
            seen.add(key)
            neighbors.append((op_name, cand_order))

    for seg in subwin.segments:
        if len(seg) < 2:
            continue
        seg_vals = [current_order[p - ws] for p in seg]
        seg_ops = [insns[idx].base_op.upper() for idx in seg_vals]
        m = len(seg_vals)

        # Operator 1 (B300 SM103a): separate adjacent FFMA2 x {IMAD, HFMA2} d=1 anti-pairs
        if canon in SM103A_FAMILY or any(op in _FFMA2_OPS for op in seg_ops):
            for j in range(m - 1):
                a_op, b_op = seg_ops[j], seg_ops[j + 1]
                is_anti = (a_op in _FFMA2_OPS and b_op in _B300_ANTI_PARTNERS) or (
                    b_op in _FFMA2_OPS and a_op in _B300_ANTI_PARTNERS
                )
                if not is_anti:
                    continue
                # Find neutral filler to insert between j and j+1
                for k in range(m):
                    if k in (j, j + 1):
                        continue
                    if seg_ops[k] not in _FFMA2_OPS and seg_ops[k] not in _B300_ANTI_PARTNERS:
                        new_seg = list(seg_vals)
                        filler = new_seg.pop(k)
                        ins_pos = j + 1 if k > j else j
                        new_seg.insert(ins_pos, filler)
                        add("separate_ffma2_anti_pair", _apply_segment_order(current_order, ws, seg, new_seg))
                        # Also try direct swap of j+1 with k
                        swapped = list(seg_vals)
                        swapped[j + 1], swapped[k] = swapped[k], swapped[j + 1]
                        add("swap_ffma2_anti_pair", _apply_segment_order(current_order, ws, seg, swapped))

        # Operator 2 (SM120): balance Class A / Port B / Class S inside 8-32 op windows
        if canon in SM120_FAMILY:
            for j in range(m - 1):
                if seg_ops[j] in _SM120_PORT_B and seg_ops[j + 1] in _SM120_PORT_B:
                    for k in range(m):
                        if k in (j, j + 1):
                            continue
                        if seg_ops[k] in _SM120_CLASS_A or seg_ops[k] in _SM120_CLASS_S:
                            new_seg = list(seg_vals)
                            bal = new_seg.pop(k)
                            ins_pos = j + 1 if k > j else j
                            new_seg.insert(ins_pos, bal)
                            add("balance_sm120_ports", _apply_segment_order(current_order, ws, seg, new_seg))
                            break

        # Operator 3: hoist loads / address ops & cluster load bursts
        load_positions = [j for j, op in enumerate(seg_ops) if op in _LOAD_HOIST_OPS]
        for lp in load_positions[:4]:
            if lp > 0:
                hoisted = list(seg_vals)
                item = hoisted.pop(lp)
                hoisted.insert(max(0, lp - 2), item)
                add("hoist_load", _apply_segment_order(current_order, ws, seg, hoisted))
            if lp > 1:
                hoisted_top = list(seg_vals)
                item = hoisted_top.pop(lp)
                hoisted_top.insert(0, item)
                add("hoist_load_top", _apply_segment_order(current_order, ws, seg, hoisted_top))

        # Operator 4: legal adjacent swaps & short window rotations
        swap_indices = list(range(m - 1))
        if rng is not None:
            rng.shuffle(swap_indices)
        for j in swap_indices:
            if len(neighbors) >= max_neighbors:
                break
            swapped = list(seg_vals)
            swapped[j], swapped[j + 1] = swapped[j + 1], swapped[j]
            add("adjacent_swap", _apply_segment_order(current_order, ws, seg, swapped))

        # Short rotations (stride 2..3) to hide fixed-latency RAW chains
        for stride in (2, 3):
            for j in range(0, max(0, m - stride)):
                if len(neighbors) >= max_neighbors:
                    break
                rot = list(seg_vals)
                item = rot.pop(j + stride)
                rot.insert(j, item)
                add(f"rotate_stride_{stride}", _apply_segment_order(current_order, ws, seg, rot))

    return neighbors[:max_neighbors]


def _propose_boundary_yield_toggles(
    frozen_sass: str,
    window: tuple[int, int],
    *,
    max_variants: int = 4,
) -> list[tuple[str, str]]:
    """Generate targeted Y=1 <-> Y=0 boundary toggle variants respecting OPEX and .reuse (#011)."""
    lines = frozen_sass.splitlines()
    insn_line_indices: list[tuple[int, int, str]] = []
    in_kernel = False
    insn_idx = 0
    for lno, line in enumerate(lines):
        s = line.strip()
        if s.startswith((".entry ", ".func ")):
            in_kernel = True
            insn_idx = 0
            continue
        if s in (".endentry", ".endfunc"):
            in_kernel = False
            continue
        if not in_kernel or not s or s.startswith(("//", "#", ";;")):
            continue
        m = _CTRL_TOKEN_RE.search(line)
        if m is not None:
            if window[0] <= insn_idx < window[1]:
                insn_line_indices.append((insn_idx, lno, line))
            insn_idx += 1

    if not insn_line_indices:
        return []

    variants: list[tuple[str, str]] = []
    # Target boundary indices: window start, window end-1, and wait-barrier boundaries
    boundary_candidates: list[tuple[int, int, str]] = []
    boundary_candidates.append(insn_line_indices[0])
    if len(insn_line_indices) > 1:
        boundary_candidates.append(insn_line_indices[-1])
    for item in insn_line_indices[1:-1]:
        m = _CTRL_TOKEN_RE.search(item[2])
        if m and m.group(1) != "------":
            boundary_candidates.append(item)

    seen_lines: set[int] = set()
    for idx, lno, line in boundary_candidates:
        if lno in seen_lines or len(variants) >= max_variants:
            continue
        seen_lines.add(lno)
        m = _CTRL_TOKEN_RE.search(line)
        if m is None:
            continue
        b_str, r_str, w_str, y_str, s_str = m.groups()
        stall = int(s_str)
        has_reuse = ".reuse" in line
        if y_str == "Y":
            # Never turn off Y=1 on .reuse words (Note #011: Y=0 kills .reuse!)
            if has_reuse:
                continue
            new_y = "-"
            tag = f"yield_off_idx{idx}"
        else:
            # Never set Y=1 with stall >= 12 (OPEX hazard!)
            if stall >= 12:
                continue
            new_y = "Y"
            tag = f"yield_on_idx{idx}"

        new_ctrl = f"[B{b_str}:R{r_str}:W{w_str}:{new_y}:S{stall:02d}]"
        new_lines = list(lines)
        new_lines[lno] = line[: m.start()] + new_ctrl + line[m.end() :]
        trailing = "\n" if frozen_sass.endswith("\n") else ""
        variants.append((tag, "\n".join(new_lines) + trailing))

    return variants


def _infer_order_from_list_sched(
    orig_insns: tuple[SassInsn, ...],
    new_insns: tuple[SassInsn, ...],
    window: tuple[int, int],
) -> list[int] | None:
    """Recover the exact window permutation produced by M4.6 list scheduling."""
    s, e = window
    if len(orig_insns) != len(new_insns) or e > len(orig_insns):
        return None
    buckets: dict[str, list[int]] = {}
    for idx in range(s, e):
        key = orig_insns[idx].raw_line.strip()
        buckets.setdefault(key, []).append(idx)
    order: list[int] = []
    for pos in range(s, e):
        key = new_insns[pos].raw_line.strip()
        q = buckets.get(key)
        if not q:
            return None
        order.append(q.pop(0))
    return order


def search_window_orders(
    bridge: CubitBridge,
    sass_text: str,
    kernel_name: str,
    subwin: SubWindowInfo,
    cost_table: dict[str, Any],
    *,
    arch: str,
    strategy: str = "beam",
    beam_width: int = 6,
    max_steps: int = 12,
    max_evals: int = 120,
    time_budget_s: float = 30.0,
    seed: int = 42,
) -> tuple[list[WindowProposal], int, int]:
    """Run Beam Search or Simulated Annealing over M4.7 replay orders for one sub-window."""
    t_start = time.perf_counter()
    canon = canonical_arch(arch)
    cost_json = json.dumps(cost_table)
    window = (subwin.start, subwin.end)
    identity = list(range(subwin.start, subwin.end))

    kernels = parse_frozen_sass(sass_text, arch=canon)
    target = next((k for k in kernels if k.name == kernel_name), kernels[0])
    insns = target.insns

    # Verify baseline identity via M4.7 replay
    ok_id, text_id, rep_id = validate_replay_order(
        bridge, sass_text, kernel_name, window, identity, cost_json, arch=canon
    )
    if not ok_id or text_id is None:
        return [], 1, 0

    base_win_cost = float(rep_id.get("cost_before", 0.0))
    base_full_cost, _ = score_sass_cost(text_id, cost_table, arch=canon, kernel_name=kernel_name)
    b_bp, b_sp, b_loc, b_pb = _score_window_physics(identity, insns, canon)
    id_prop = WindowProposal(
        window=window,
        order=identity,
        operator="identity",
        cost_before=base_win_cost,
        cost_after=float(rep_id.get("cost_after", base_win_cost)),
        moved=0,
        sass_text=text_id,
        full_cost=base_full_cost,
        phys_bank_pen=b_bp,
        phys_serial_pen=b_sp,
        phys_locality_hits=b_loc,
        phys_power_burst=b_pb,
    )

    tried = 1
    legal = 1
    evaluated: dict[tuple[int, ...], WindowProposal] = {tuple(identity): id_prop}

    def eval_order(order: list[int], op_name: str) -> WindowProposal | None:
        nonlocal tried, legal
        key = tuple(order)
        if key in evaluated:
            return evaluated[key]
        if tried >= max_evals or (time.perf_counter() - t_start) >= time_budget_s:
            return None
        tried += 1
        ok, out_txt, rep = validate_replay_order(
            bridge, sass_text, kernel_name, window, order, cost_json, arch=canon
        )
        if not ok or out_txt is None:
            return None
        legal += 1
        f_cost, _ = score_sass_cost(out_txt, cost_table, arch=canon, kernel_name=kernel_name)
        bp, sp, loc, pb = _score_window_physics(order, insns, canon)
        prop = WindowProposal(
            window=window,
            order=list(order),
            operator=op_name,
            cost_before=float(rep.get("cost_before", base_win_cost)),
            cost_after=float(rep.get("cost_after", base_win_cost)),
            moved=int(rep.get("moved", 0)),
            sass_text=out_txt,
            full_cost=f_cost,
            phys_bank_pen=bp,
            phys_serial_pen=sp,
            phys_locality_hits=loc,
            phys_power_burst=pb,
        )
        evaluated[key] = prop
        return prop

    # Seed with M4.6 built-in list scheduler proposal if it produces a distinct order
    try:
        list_plan = json.dumps({"kernels": {kernel_name: {"windows": [[window[0], window[1]]]}}})
        list_txt, _list_rep = bridge.sched_apply(sass_text, list_plan, cost_json, arch=canon)
        list_kernels = parse_frozen_sass(list_txt, arch=canon)
        list_target = next((k for k in list_kernels if k.name == kernel_name), list_kernels[0])
        inferred = _infer_order_from_list_sched(insns, list_target.insns, window)
        if inferred is not None and inferred != identity:
            eval_order(inferred, "cubit_m46_list")
    except Exception:
        pass

    rng = random.Random(seed)

    def prop_score(p: WindowProposal) -> tuple[float, float, int]:
        # Primary: cubit M4.7 ready-time + anti-pairing window cost; secondary: full-kernel cost
        return (round(p.cost_after, 6), round(p.full_cost, 6), p.moved)

    if strategy.lower() == "sa":
        current = min(evaluated.values(), key=prop_score)
        best = current
        temp = max(1.0, base_win_cost * 0.05)
        cooling = 0.90
        total_iters = max(4, max_steps * max(2, beam_width))
        for _ in range(total_iters):
            if tried >= max_evals or (time.perf_counter() - t_start) >= time_budget_s:
                break
            cands = _generate_physics_neighbors(
                current.order, subwin, insns, canon, max_neighbors=8, rng=rng
            )
            if not cands:
                break
            op_name, cand_ord = rng.choice(cands)
            prop = eval_order(cand_ord, op_name)
            if prop is None:
                continue
            delta = (prop.cost_after - current.cost_after) + 0.01 * (prop.full_cost - current.full_cost)
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
                current = prop
                if prop_score(prop) < prop_score(best):
                    best = prop
            temp *= cooling
    else:
        # Default: Beam Search
        beam: list[WindowProposal] = sorted(evaluated.values(), key=prop_score)[:beam_width]
        for _step in range(max_steps):
            if tried >= max_evals or (time.perf_counter() - t_start) >= time_budget_s:
                break
            next_pool: dict[tuple[int, ...], WindowProposal] = {
                tuple(p.order): p for p in beam
            }
            expanded_any = False
            for state in beam:
                neighbors = _generate_physics_neighbors(
                    state.order, subwin, insns, canon, max_neighbors=max(12, beam_width * 3), rng=rng
                )
                for op_name, cand_ord in neighbors:
                    if tried >= max_evals or (time.perf_counter() - t_start) >= time_budget_s:
                        break
                    prop = eval_order(cand_ord, op_name)
                    if prop is not None:
                        key = tuple(prop.order)
                        if key not in next_pool:
                            next_pool[key] = prop
                            expanded_any = True
            # 5-bucket diversity-preserving beam pruning (preserves cycle-equal / TDP-faster orders
            # with better RF-bank alternation, pipe interleaving, operand locality, or power spread!)
            pool_vals = list(next_pool.values())
            q = max(1, beam_width // 5)
            selected: dict[tuple[int, ...], WindowProposal] = {}
            for bucket in (
                sorted(pool_vals, key=prop_score)[: max(q, beam_width - 4 * q)],
                sorted(pool_vals, key=lambda p: (p.phys_bank_pen, p.cost_after))[:q],
                sorted(pool_vals, key=lambda p: (p.phys_serial_pen, p.cost_after))[:q],
                sorted(pool_vals, key=lambda p: (-p.phys_locality_hits, p.cost_after))[:q],
                sorted(pool_vals, key=lambda p: (p.phys_power_burst, p.phys_bank_pen))[:q],
            ):
                for item in bucket:
                    selected[tuple(item.order)] = item
            new_beam = list(selected.values())[:beam_width]
            if not expanded_any and [p.order for p in new_beam] == [p.order for p in beam]:
                break
            beam = new_beam

    # Return diverse top proposals: cycle-best first, plus top physics-bucket champions so
    # Gate 2 (sasskit.physics TDP/DVFS triage) and Gate 3 see non-cycle-only winners!
    all_vals = list(evaluated.values())
    ranked: list[WindowProposal] = []
    seen_out: set[tuple[int, ...]] = set()
    for p in sorted(all_vals, key=prop_score):
        k = tuple(p.order)
        if k not in seen_out:
            seen_out.add(k)
            ranked.append(p)
            if len(ranked) >= max(4, beam_width):
                break
    for bucket in (
        sorted(all_vals, key=lambda p: (p.phys_bank_pen, p.cost_after))[:2],
        sorted(all_vals, key=lambda p: (p.phys_serial_pen, p.cost_after))[:2],
        sorted(all_vals, key=lambda p: (-p.phys_locality_hits, p.cost_after))[:2],
        sorted(all_vals, key=lambda p: (p.phys_power_burst, p.phys_bank_pen))[:2],
    ):
        for p in bucket:
            k = tuple(p.order)
            if k not in seen_out:
                seen_out.add(k)
                ranked.append(p)
    for p in sorted(all_vals, key=prop_score):
        k = tuple(p.order)
        if k not in seen_out:
            seen_out.add(k)
            ranked.append(p)
    return ranked, tried, legal


def run_window_search(
    funnel: CertificationFunnel,
    base_sass: str,
    arch: str,
    *,
    audit_plan: AuditPlan | None = None,
    raw_windows: list[tuple[int, int]] | None = None,
    strategy: str = "beam",
    beam_width: int = 6,
    max_steps: int = 12,
    max_windows: int = 5,
    max_evals_per_window: int = 80,
    top_k: int = 4,
    time_budget_s: float = 90.0,
    seed: int = 42,
    reschedule_config: dict[str, Any] | None = None,
    enable_yield_toggles: bool = True,
    standalone: bool = False,
    allow_regcount_change: bool = False,
    allow_stale_metadata: bool = False,
    max_regression_pct: float = 5.0,
    cell_rows_path: str | None = None,
) -> WindowSearchResult:
    """Run Stage 2 windowed micro-search over hot loops, gated by Gate 0 + Gate 1 + Gate 2."""
    t0 = time.perf_counter()
    canon = canonical_arch(arch)
    funnel.bridge.select_table(canon)

    cost_table = funnel.cost_table or funnel.bridge.load_cost_table(canon)
    if cost_table is None:
        cost_table = {
            "arch": canon,
            "quantum_cy": 7.9,
            "dep_link_latency_slots": 8.0,
            "credits_default": 1.0,
            "credits": {},
            "anti_pairing": [],
        }

    # Verify dependency graph via cubit.sched_run("identity") before mutating windows
    if funnel.bridge.has_func("sched_run"):
        try:
            funnel.bridge.sched_run(base_sass, mode="identity", arch=canon)
        except Exception:
            pass

    subwindows = discover_schedulable_subwindows(
        funnel.bridge,
        base_sass,
        funnel.kernel_name,
        canon,
        raw_windows=raw_windows,
        audit_plan=audit_plan,
        max_windows=max_windows,
    )

    if not subwindows:
        return WindowSearchResult(
            kernel_name=funnel.kernel_name,
            arch=canon,
            strategy=strategy,
            windows_searched=[],
            proposals_tried=0,
            proposals_legal=0,
            candidates=[],
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    total_tried = 0
    total_legal = 0
    certified: list[WindowSearchCandidate] = []
    searched_wins: list[tuple[int, int]] = []

    per_win_budget = max(5.0, time_budget_s / max(1, len(subwindows)))

    for w_idx, subwin in enumerate(subwindows):
        rem = time_budget_s - (time.perf_counter() - t0)
        if rem <= 0.5:
            break
        searched_wins.append((subwin.start, subwin.end))
        proposals, n_tried, n_legal = search_window_orders(
            funnel.bridge,
            base_sass,
            funnel.kernel_name,
            subwin,
            cost_table,
            arch=canon,
            strategy=strategy,
            beam_width=beam_width,
            max_steps=max_steps,
            max_evals=max_evals_per_window,
            time_budget_s=min(per_win_budget, rem),
            seed=seed + w_idx * 97,
        )
        total_tried += n_tried
        total_legal += n_legal

        # Certify top non-identity (plus best overall) reordered proposals via Gates 0-2
        to_certify = [p for p in proposals if p.moved > 0][: max(4, top_k * 2)]
        if not to_certify and proposals:
            to_certify = proposals[:1]

        for p_idx, prop in enumerate(to_certify):
            # Evaluate reordered frozen SASS directly
            eval_targets: list[tuple[str, str, dict[str, Any] | None]] = [
                (f"win_{subwin.start}_{subwin.end}_{prop.operator}_{p_idx}", prop.sass_text, None)
            ]
            # Optionally also evaluate with Stage 1's winning SchedConfig (re-legalizing stalls)
            if reschedule_config is not None:
                rcfg = dict(reschedule_config)
                if cell_rows_path:
                    rcfg["cell_rows"] = cell_rows_path
                eval_targets.append((
                    f"win_{subwin.start}_{subwin.end}_{prop.operator}_{p_idx}_resched",
                    strip_control_codes(prop.sass_text),
                    rcfg,
                ))
            # Optionally propose phase-boundary yield toggles on the best reordered variant
            if enable_yield_toggles and p_idx == 0:
                for ytag, ysass in _propose_boundary_yield_toggles(
                    prop.sass_text, (subwin.start, subwin.end), max_variants=2
                ):
                    eval_targets.append((f"win_{subwin.start}_{subwin.end}_{ytag}", ysass, None))

            for cid, cand_sass, cfg in eval_targets:
                cert, cubin_bytes = funnel.evaluate_cpu_gates(
                    cand_sass,
                    config=cfg,
                    candidate_id=cid,
                    allow_regcount_change=allow_regcount_change,
                    allow_stale_metadata=allow_stale_metadata,
                    standalone=standalone,
                    max_regression_pct=max_regression_pct,
                    deduplicate=True,
                )
                if cert.accepted and cubin_bytes is not None:
                    certified.append(
                        WindowSearchCandidate(
                            window=prop.window,
                            order=prop.order,
                            operator=prop.operator,
                            cost_before=prop.cost_before,
                            cost_after=prop.cost_after,
                            cert=cert,
                            cubin_bytes=cubin_bytes,
                            sass_text=cand_sass,
                        )
                    )

    certified.sort(
        key=lambda c: (
            c.cert.cost_cand if c.cert.cost_cand is not None else float("inf"),
            c.cost_after,
            c.cert.candidate_id,
        )
    )

    return WindowSearchResult(
        kernel_name=funnel.kernel_name,
        arch=canon,
        strategy=strategy,
        windows_searched=searched_wins,
        proposals_tried=total_tried,
        proposals_legal=total_legal,
        candidates=certified[: max(1, int(top_k))],
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
