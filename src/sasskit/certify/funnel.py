"""4-Gate Certification Funnel (Gates 0 -> 1 -> 2 -> 3) for `sasskit` v2.

Gate 0: Assemble & Silicon Guards (cubit asm_template / asm_standalone; 0 OPEX, 0 bugs).
Gate 1: Formal Legality Oracle (legality_report(flow=True) + legality_diff == 0 + roundtrip_strict).
Gate 2: Cost-Model Triage & SHA-256(.text) Dedup (cost_{sm120,sm103a}.json + KernelIR / prof_cubin).
Gate 3: Silicon Verification & AB/BA (via pluggable BenchExecutor: local CUDA or NVL-os Zone B).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.certify.bench_local import AbbaResult, BenchExecutor
from sasskit.ir.model import KernelIR, SassInsn, parse_frozen_sass

_SM120_PORT_B_OPS = frozenset({"LOP3", "PRMT"})
_SM120_ALU_OPS = frozenset({
    "IADD3", "IMAD", "LOP3", "SHF", "PRMT", "LEA", "SGXT", "SEL", "ISETP",
    "FFMA", "FMUL", "FADD", "HFMA2", "HADD2", "HMUL2", "MOV", "FSEL",
})
_REUSE_MOD_RE = re.compile(r"\.reuse\b", re.IGNORECASE)
_BRANCH_TARGET_OPS = frozenset({"BRA", "JMP", "CALL", "BSSY", "WARPSYNC"})
_CFG_OR_SYNC_OPS = frozenset({
    "BRA",
    "JMP",
    "CALL",
    "RET",
    "PRET",
    "BRX",
    "BRXU",
    "JMX",
    "JMXU",
    "EXIT",
    "TRAP",
    "BSSY",
    "BSYNC",
    "WARPSYNC",
    "BAR",
    "SYNCS",
    "DEPBAR",
    "LDGDEPBAR",
    "MEMBAR",
    "FENCE",
    "SETMAXREG",
    "USETMAXREG",
})
_SURGICAL_NOP_SCAVENGE_OPS = frozenset({"UMOV", "R2UR", "NOP"})


def _contains_opaque_raw(text: str | None) -> bool:
    return bool(text) and ("__raw__" in text.lower())


def _is_opaque_raw_insn(ins: SassInsn) -> bool:
    return ins.base_op.lower().startswith("__raw__") or "__raw__0x" in ins.raw_line.lower()


def _pick_parsed_kernel(kernels: list[KernelIR], kernel_name: str) -> KernelIR | None:
    for k in kernels:
        if k.name == kernel_name:
            return k
    return kernels[0] if kernels else None


def _normalize_operand_for_raw_guard(
    op: str,
    base_op_upper: str,
    labels: dict[str, int],
) -> str:
    norm = _REUSE_MOD_RE.sub("", op).strip()
    if base_op_upper in _BRANCH_TARGET_OPS and labels:
        tokens = norm.split()
        if tokens and tokens[-1] in labels:
            tokens[-1] = f"@IDX{labels[tokens[-1]]}"
            norm = " ".join(tokens)
    return " ".join(norm.upper().split())


def _insn_signature_for_raw_guard(
    ins: SassInsn,
    labels: dict[str, int],
) -> tuple[str | None, str, tuple[str, ...]]:
    guard = ins.guard.upper() if ins.guard else None
    base_u = ins.base_op.upper()
    norm_ops = tuple(_normalize_operand_for_raw_guard(op, base_u, labels) for op in ins.operands)
    return (guard, ins.opcode_full.upper(), norm_ops)


def _barrier_tuple(ins: SassInsn) -> tuple[int, int | None, int | None] | None:
    if ins.ctrl is None:
        return None
    return (ins.ctrl.wait_mask, ins.ctrl.read_bar, ins.ctrl.write_bar)


def _is_allowed_surgical_in_place_edit(s_ins: SassInsn, c_ins: SassInsn) -> bool:
    """True iff ``s_ins -> c_ins`` is a barrier-invariant in-place surgical rewrite (not reordering)."""
    s_op = s_ins.base_op.upper()
    c_op = c_ins.base_op.upper()
    if s_op in _CFG_OR_SYNC_OPS or c_op in _CFG_OR_SYNC_OPS:
        return False
    s_guard = s_ins.guard.upper() if s_ins.guard else None
    c_guard = c_ins.guard.upper() if c_ins.guard else None
    if s_guard != c_guard:
        return False

    # 1. In-place NOP scavenging for uniform setup (e.g. UMOV L2 policy / R2UR hoist)
    if s_op == "NOP" and s_guard is None and c_op in _SURGICAL_NOP_SCAVENGE_OPS and c_guard is None:
        return True

    s_dg = s_ins.dst_gprs()
    c_dg = c_ins.dst_gprs()
    s_du = s_ins.dst_ugprs()
    c_du = c_ins.dst_ugprs()

    # 2. Same base opcode in-place surgical edit (e.g. UMOV immediate, desc[UR] policy,
    #    FFMA2 UR hoist, STG/LDG cache modifier, LDTM.MAX.STAT)
    if s_op == c_op:
        if s_dg or c_dg:
            if s_dg == c_dg:
                return True
            # LDTM ... -> LDTM...MAX.STAT appends a stat destination register while keeping primary dst
            if s_op == "LDTM" and bool(s_dg) and bool(c_dg) and s_dg[0] == c_dg[0]:
                return True
            return False
        if s_du or c_du:
            return s_du == c_du
        # Memory stores / TMA ops without GPR/UR dst (e.g. STG, STS, LDGSTS, UTMALDG, UTMASTG, UTMAREDG):
        # require identical target address operand[0] so swapping two TMA/store ops is rejected.
        if s_ins.operands and c_ins.operands:
            s0 = " ".join(_REUSE_MOD_RE.sub("", s_ins.operands[0]).upper().split())
            c0 = " ".join(_REUSE_MOD_RE.sub("", c_ins.operands[0]).upper().split())
            return s0 == c0
        return False

    # 3. Same-slot opcode substitution preserving exact GPR/UR destination (e.g. LOP3 -> SGXT)
    if (s_dg or s_du) and s_dg == c_dg and s_du == c_du:
        return True
    return False


def _verify_opaque_raw_barrier_invariance(
    seed_sass: str,
    cand_sass: str,
    *,
    kernel_name: str,
    arch: str,
) -> tuple[bool, str, list[int]]:
    """Fail-closed invariance check for kernels containing opaque ``__raw__`` words.

    Preserves every silicon safety invariant around opaque ``__raw__`` instructions while
    unblocking barrier-invariant, CFG-preserving, in-place surgical rewrites disjoint from
    ``__raw__`` (e.g. ``.reuse``, yield polarization, ``UMOV``/``UTMALDG`` L2 policy,
    NOP-scavenged ``b300-ffma2-ur``, ``LDTM.MAX.STAT``):
    1. Exact instruction count and CFG/label structure preserved.
    2. All ``__raw__`` words remain 100% byte-identical at identical indices & control words.
    3. Every instruction's barrier fields ``(wait_mask, read_bar, write_bar)`` remain 100% identical.
    4. Within the 16-insn pre-``__raw__`` window (same basic block), NO stall lowering and NO
       non-``.reuse`` instruction edits are permitted.
    5. Outside the pre-``__raw__`` window, instruction reordering/permutation is STILL forbidden;
       only in-place surgical edits preserving destination & non-permutation invariants pass.
    """
    seed_k = _pick_parsed_kernel(parse_frozen_sass(seed_sass, arch=arch), kernel_name)
    cand_k = _pick_parsed_kernel(parse_frozen_sass(cand_sass, arch=arch), kernel_name)
    if seed_k is None or cand_k is None:
        return False, "parse_failed", []

    if len(seed_k.insns) != len(cand_k.insns):
        return False, "insn_count_changed", []

    # Verify CFG / label structure is 100% preserved
    seed_cfg = [(b.start, b.end, b.succ) for b in seed_k.blocks]
    cand_cfg = [(b.start, b.end, b.succ) for b in cand_k.blocks]
    if seed_cfg != cand_cfg or sorted(seed_k.labels.values()) != sorted(cand_k.labels.values()):
        return False, "cfg_changed", []

    barrier_diffs: list[int] = []
    raw_mod_diffs: list[int] = []
    pre_raw_mod_diffs: list[int] = []
    surgical_mod_idxs: list[int] = []
    illegal_mod_diffs: list[int] = []
    raw_stall_drops: list[int] = []

    raw_indices = [i for i, ins in enumerate(seed_k.insns) if _is_opaque_raw_insn(ins)]
    raw_index_set = set(raw_indices)
    cand_raw_index_set = {i for i, ins in enumerate(cand_k.insns) if _is_opaque_raw_insn(ins)}
    if raw_index_set != cand_raw_index_set:
        return False, "opaque_raw_modified", sorted(raw_index_set ^ cand_raw_index_set)

    pre_raw_guarded: set[int] = set()
    for ri in raw_indices:
        r_blk = seed_k.block_of(ri)
        lo = max(0, ri - 16)
        if r_blk is not None:
            lo = max(lo, r_blk.start)
        for pi in range(lo, ri):
            pre_raw_guarded.add(pi)

    seed_sigs = [_insn_signature_for_raw_guard(ins, seed_k.labels) for ins in seed_k.insns]
    cand_sigs = [_insn_signature_for_raw_guard(ins, cand_k.labels) for ins in cand_k.insns]

    for idx, (s_ins, c_ins) in enumerate(zip(seed_k.insns, cand_k.insns)):
        if _barrier_tuple(s_ins) != _barrier_tuple(c_ins):
            barrier_diffs.append(idx)

        if idx in raw_index_set:
            if (
                s_ins.opcode_full.upper() != c_ins.opcode_full.upper()
                or (s_ins.guard or "").upper() != (c_ins.guard or "").upper()
                or s_ins.ctrl != c_ins.ctrl
            ):
                raw_mod_diffs.append(idx)
            continue

        if (
            idx in pre_raw_guarded
            and s_ins.ctrl is not None
            and c_ins.ctrl is not None
            and (c_ins.ctrl.stall < s_ins.ctrl.stall or c_ins.ctrl.hw_stall() < s_ins.ctrl.hw_stall())
        ):
            raw_stall_drops.append(idx)

        if seed_sigs[idx] != cand_sigs[idx]:
            if idx in pre_raw_guarded:
                pre_raw_mod_diffs.append(idx)
            elif _is_allowed_surgical_in_place_edit(s_ins, c_ins):
                surgical_mod_idxs.append(idx)
            else:
                illegal_mod_diffs.append(idx)

    if barrier_diffs:
        return False, "barrier_changed", barrier_diffs
    if raw_mod_diffs:
        return False, "opaque_raw_modified", raw_mod_diffs
    if pre_raw_mod_diffs or illegal_mod_diffs:
        return False, "insn_reordered_or_modified", sorted(set(pre_raw_mod_diffs) | set(illegal_mod_diffs))

    # Reject any reordering / permutation among modified sites (e.g., swapping two instructions)
    if len(surgical_mod_idxs) >= 2:
        reordered: list[int] = []
        for idx in surgical_mod_idxs:
            c_sig = cand_sigs[idx]
            if any(seed_sigs[other] == c_sig for other in surgical_mod_idxs if other != idx):
                reordered.append(idx)
        if reordered:
            return False, "insn_reordered_or_modified", reordered

    if raw_stall_drops:
        return False, "stall_lowered_before_opaque_raw", raw_stall_drops
    return True, "ok", []


@dataclass
class GateResult:
    """Result from a single certification gate (Gate 0, 1, 2, or 3)."""

    gate: str
    ok: bool
    elapsed_ms: float
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "ok": self.ok,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass
class CandidateCert:
    """Full certification certificate for one candidate schedule/kernel."""

    candidate_id: str
    kernel_name: str
    arch: str
    text_sha256: str
    config: dict[str, Any]
    gates: list[GateResult]
    accepted: bool
    cost_seed: float | None
    cost_cand: float | None
    abba: AbbaResult | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "sasskit-cert-1",
            "candidate_id": self.candidate_id,
            "kernel_name": self.kernel_name,
            "arch": self.arch,
            "text_sha256": self.text_sha256,
            "config": dict(self.config),
            "gates": [g.to_dict() for g in self.gates],
            "accepted": self.accepted,
            "cost_seed": self.cost_seed,
            "cost_cand": self.cost_cand,
            "abba": self.abba.to_dict() if self.abba is not None else None,
        }


def _lookup_credit(ins: SassInsn, credits: dict[str, float], default_credit: float) -> float:
    """Look up instruction resource credit in ``cost_*.json`` (most-specific opcode first)."""
    full = ins.opcode_full.upper()
    if full in credits:
        return float(credits[full])
    # Check opcode + first modifier combinations (e.g. IMAD.WIDE, LDTM.16x256b, MOV.64)
    if ins.modifiers:
        base = ins.base_op.upper()
        for m in ins.modifiers:
            key = f"{base}.{m}"
            if key in credits:
                return float(credits[key])
            key_u = f"{base}.{m.upper()}"
            if key_u in credits:
                return float(credits[key_u])
        prefix = f"{base}.{ins.modifiers[0]}"
        if prefix in credits:
            return float(credits[prefix])
    base = ins.base_op.upper()
    if base in credits:
        return float(credits[base])
    return default_credit


def score_kernel_ir_cost(
    kernel: KernelIR,
    cost_table: dict[str, Any] | None,
    *,
    arch: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Score a parsed ``KernelIR`` using ``cost_{sm120,sm103a}.json`` physics.

    Combines:
    - Weighted hardware stall cycles (``max(hw_stall, credit)``; loop bodies weighted by depth).
    - Barrier wait overhead (``wait_mask`` popcount).
    - B300 / table-driven ``anti_pairing`` d=1 serialization penalties (e.g. ``FFMA2 x IMAD``).
    - SM120 Port B local saturation penalty (``(LOP3+PRMT)/ALU > 0.33`` in 8-32 op loop windows).
    - Blackwell dead ``.reuse`` on ``Y=0`` penalty (Note #011).
    """
    resolved_arch = canonical_arch(arch or kernel.arch)
    credits_raw = (cost_table or {}).get("credits", {})
    credits = {str(k).upper(): float(v) for k, v in credits_raw.items()}
    # Preserve case-sensitive keys like LDTM.16dp256bit / LDTM.16x256b too
    for k, v in credits_raw.items():
        credits[str(k)] = float(v)
    default_credit = float((cost_table or {}).get("credits_default", 1.0))

    anti_rules: list[tuple[frozenset[str], frozenset[str], float]] = []
    for rule in (cost_table or {}).get("anti_pairing", ()):
        a_set = frozenset(str(x).upper() for x in rule.get("a", ()))
        b_set = frozenset(str(x).upper() for x in rule.get("b", ()))
        pen = float(rule.get("penalty_cy", 0.0))
        if a_set and b_set and pen > 0.0:
            anti_rules.append((a_set, b_set, pen))

    tail = kernel.tail if kernel.tail > 0 else len(kernel.insns)
    insns = kernel.insns[:tail]
    if not insns:
        return 0.0, {"n_insns": 0, "hw_cycles": 0, "total_stall": 0}

    # Build per-instruction loop-depth weights (hot loops dominate runtime)
    depth_of = [0] * tail
    for lp in kernel.loops:
        for idx in lp.body_insns:
            if 0 <= idx < tail and lp.depth > depth_of[idx]:
                depth_of[idx] = lp.depth

    weights = [1.0 + 9.0 * float(d) for d in depth_of]

    total_cost = 0.0
    raw_hw_cycles = 0
    raw_stalls = 0
    raw_credits = 0.0
    wait_bits = 0
    anti_pair_hits = 0
    anti_pair_penalty = 0.0
    dead_reuse_count = 0

    for i, ins in enumerate(insns):
        w = weights[i]
        credit = _lookup_credit(ins, credits, default_credit)
        raw_credits += credit
        if ins.ctrl is not None:
            hw_st = ins.ctrl.hw_stall()
            raw_hw_cycles += hw_st
            raw_stalls += ins.ctrl.stall
            wb = bin(ins.ctrl.wait_mask).count("1")
            wait_bits += wb
            op_cost = max(float(hw_st), credit) + 0.35 * float(wb)
            if ins.has_reuse and not ins.ctrl.yield_flag:
                dead_reuse_count += 1
                op_cost += 0.5
        else:
            raw_hw_cycles += int(round(credit))
            raw_stalls += 1
            op_cost = credit
        total_cost += w * op_cost

    # Adjacent d=1 anti-pairing penalties within basic blocks
    if anti_rules:
        for blk in kernel.blocks:
            b_end = min(blk.end, tail)
            for i in range(blk.start, max(blk.start, b_end - 1)):
                op_a = insns[i].base_op.upper()
                op_b = insns[i + 1].base_op.upper()
                for set_a, set_b, pen in anti_rules:
                    if (op_a in set_a and op_b in set_b) or (op_a in set_b and op_b in set_a):
                        anti_pair_hits += 1
                        w_pair = 0.5 * (weights[i] + weights[i + 1])
                        anti_pair_penalty += w_pair * pen
                        total_cost += w_pair * pen

    # SM120 Port B saturation check over sliding 16-op windows inside hot loops
    port_b_penalty = 0.0
    if resolved_arch in ("sm_120", "sm_121a"):
        win_sz = 16
        for lp in kernel.loops:
            body = [idx for idx in lp.body_insns if 0 <= idx < tail]
            if len(body) < 8:
                continue
            step = max(4, win_sz // 2)
            for pos in range(0, len(body), step):
                chunk = body[pos : pos + win_sz]
                if len(chunk) < 8:
                    continue
                alu = 0
                port_b = 0
                for idx in chunk:
                    op = insns[idx].base_op.upper()
                    if op in _SM120_ALU_OPS:
                        alu += 1
                        if op in _SM120_PORT_B_OPS:
                            port_b += 1
                if alu >= 6:
                    ratio = port_b / alu
                    if ratio > 0.33:
                        excess = (ratio - 0.33) * float(alu)
                        pen = excess * 0.5 * (1.0 + 9.0 * float(lp.depth))
                        port_b_penalty += pen
                        total_cost += pen

    return total_cost, {
        "n_insns": tail,
        "hw_cycles": raw_hw_cycles,
        "total_stall": raw_stalls,
        "total_credits": round(raw_credits, 3),
        "wait_bits": wait_bits,
        "anti_pair_hits": anti_pair_hits,
        "anti_pair_penalty": round(anti_pair_penalty, 3),
        "port_b_penalty": round(port_b_penalty, 3),
        "dead_reuse_count": dead_reuse_count,
    }


def score_sass_cost(
    sass_text: str,
    cost_table: dict[str, Any] | None,
    *,
    arch: str = "sm_120",
    kernel_name: str | None = None,
    cubin_bytes: bytes | None = None,
    bridge: CubitBridge | None = None,
    use_prof_cubin: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Score SASS text (and optionally enrich with ``cubit.prof_cubin``)."""
    cfg_reports = None
    if bridge is not None and bridge.has_func("cfg_analyze"):
        try:
            cfg_reports = bridge.cfg_analyze(sass_text, arch=arch)
        except Exception:
            cfg_reports = None

    kernels = parse_frozen_sass(sass_text, arch=arch, cfg_reports=cfg_reports)
    if not kernels:
        return 0.0, {"n_insns": 0}
    target = kernels[0]
    if kernel_name:
        for k in kernels:
            if k.name == kernel_name:
                target = k
                break

    cost, metrics = score_kernel_ir_cost(target, cost_table, arch=arch)

    if use_prof_cubin and cubin_bytes and bridge is not None and bridge.has_func("prof_cubin"):
        try:
            with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                tf.write(cubin_bytes)
                tmp_path = Path(tf.name)
            try:
                profs = bridge.prof_cubin(tmp_path, arch=arch)
                for p in profs:
                    if not kernel_name or p.get("name") == kernel_name:
                        metrics["prof_n_unknown"] = int(p.get("n_unknown", 0))
                        metrics["prof_credits_defaulted"] = int(p.get("credits_defaulted", 0))
                        break
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    return cost, metrics


def _pick_kernel_entry(entries: list[dict[str, Any]], kernel_name: str, key: str = "kernel") -> dict[str, Any]:
    for entry in entries:
        if entry.get(key) == kernel_name:
            return entry
    if entries:
        return entries[0]
    raise ValueError(f"Kernel {kernel_name!r} not found in cubit report")


class CertificationFunnel:
    """4-Gate fail-closed certification funnel for post-compilation SASS candidates."""

    def __init__(
        self,
        bridge: CubitBridge,
        seed_cubin: bytes,
        seed_sass: str,
        kernel_name: str,
        arch: str,
        executor: BenchExecutor | None = None,
        *,
        physics_model: str | None = None,
        power_mode: str = "iso-clock",
        power_cap_w: float = 400.0,
    ) -> None:
        self.bridge = bridge
        self.seed_cubin = seed_cubin
        self.seed_sass = seed_sass
        self.kernel_name = kernel_name
        self.arch = canonical_arch(arch)
        self.executor = executor
        self.physics_model = physics_model if physics_model not in (None, "", "none") else None
        self.power_mode = power_mode
        self.power_cap_w = float(power_cap_w)
        self._phys_predictor: Any = None
        self._phys_extract: Any = None
        self._phys_history: Any = None
        self._phys_seed_feats: dict[str, float] | None = None

        if self.bridge.available and self.arch not in ("auto", "unknown"):
            self.bridge.select_table(self.arch)

        self.cost_table = self.bridge.load_cost_table(self.arch)

        # Cache disassembled frozen SASS of seed_cubin so post-ELF padding matches cand_cubin.
        # Reuse `seed_sass` directly when it already came from frozen disassembly (has control codes).
        self._seed_cubin_frozen_sass: str | None = None
        if self.seed_cubin and self.bridge.has_func("disassemble_frozen"):
            if "[B" in self.seed_sass and ":S" in self.seed_sass:
                self._seed_cubin_frozen_sass = self.seed_sass
            else:
                try:
                    kmap = self.bridge.disassemble_frozen(
                        self.seed_cubin, kernel=self.kernel_name, arch=self.arch
                    )
                    self._seed_cubin_frozen_sass = kmap.get(self.kernel_name) or next(iter(kmap.values()), None)
                except Exception:
                    self._seed_cubin_frozen_sass = None

        # Precompute PC-sensitive op check & instruction count once (avoids re-parsing in Gate 1)
        _PC_SENSITIVE = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})
        _seed_parsed_once = _pick_parsed_kernel(
            parse_frozen_sass(self._seed_cubin_frozen_sass or self.seed_sass, arch=self.arch),
            self.kernel_name,
        )
        self._seed_insn_count: int = len(_seed_parsed_once.insns) if _seed_parsed_once is not None else 0
        self._seed_has_pc_sensitive: bool = bool(
            _seed_parsed_once is not None
            and any(ins.base_op.upper() in _PC_SENSITIVE for ins in _seed_parsed_once.insns)
        )
        from sasskit.audit.rules_common import count_rd8_p0_soundness_violations
        from sasskit.rewrite.pipeline import compute_sound_reg_liveness

        self._seed_rd8_p0_counts: dict[str, int] = (
            count_rd8_p0_soundness_violations(_seed_parsed_once, self.arch)
            if _seed_parsed_once is not None
            else {}
        )
        self._seed_sound_liveness = (
            compute_sound_reg_liveness(_seed_parsed_once, self.bridge)
            if _seed_parsed_once is not None
            else None
        )

        # Precompute seed legality reports lazily keyed by (use_cubin_frozen, sync_classes)
        # and eagerly populate the default seed_legality attribute.
        self._legality_lock = threading.Lock()
        self._seed_legality_cache: dict[tuple[bool, bool], dict[str, Any]] = {}
        self.seed_legality: dict[str, Any] = self._get_seed_legality(
            use_cubin_frozen=False, sync_classes=False
        )
        if self._seed_cubin_frozen_sass is not None:
            if self._seed_cubin_frozen_sass == self.seed_sass:
                self._seed_legality_cache[(True, False)] = self.seed_legality
            else:
                self._get_seed_legality(use_cubin_frozen=True, sync_classes=False)

        # Precompute seed cost once
        scored_seed_sass = self._seed_cubin_frozen_sass or self.seed_sass
        self.seed_cost, self.seed_cost_metrics = score_sass_cost(
            scored_seed_sass,
            self.cost_table,
            arch=self.arch,
            kernel_name=self.kernel_name,
            bridge=self.bridge,
        )

        # Thread-safe dedup & frozen-SASS caches across candidates
        self._seen_lock = threading.Lock()
        self._seen_text_sha256: dict[str, dict[str, Any]] = {}
        self._frozen_cache: dict[str, str] = {}
        self._cand_counter = 0

        # Built-in sasskit.physics TDP/DVFS/RF-bank physics triage predictor (pure Python stdlib)
        if self.physics_model is not None:
            self._init_physics_predictor(scored_seed_sass)

    def _init_physics_predictor(self, scored_seed_sass: str) -> None:
        try:
            from sasskit.physics.features import HistoryContext, extract_features
            from sasskit.physics.model import load_default_predictor

            steady = 0.0 if self.power_mode == "iso-clock" else 1.0
            is_b300 = "103" in self.arch.lower() or "100" in self.arch.lower()
            eff_cap_w = self.power_cap_w
            if is_b300 and abs(eff_cap_w - 400.0) < 1e-6:
                eff_cap_w = 1100.0
            warps_per_cta = 4.0
            if self.executor is not None and hasattr(self.executor, "block"):
                try:
                    bx, by, bz = getattr(self.executor, "block")
                    threads = max(32, int(bx) * int(by) * int(bz))
                    warps_per_cta = float(max(1, min(32, (threads + 31) // 32)))
                except Exception:
                    warps_per_cta = 4.0
            self._phys_history = HistoryContext(
                regime_steady_state=steady,
                governor_state_fast=0.8 if steady > 0.5 else 0.05,
                power_cap_w=eff_cap_w,
                active_warps_per_cta=warps_per_cta,
            )
            self._phys_extract = extract_features
            self._phys_predictor = load_default_predictor(
                kind=self.physics_model or "hybrid",
                arch=self.arch,
            )
            self._phys_seed_feats = extract_features(
                scored_seed_sass,
                history=self._phys_history,
                arch=self.arch,
                kernel_name=self.kernel_name,
            )
        except Exception:
            self._phys_predictor = None
            self._phys_extract = None
            self._phys_seed_feats = None

    def _next_candidate_id(self) -> str:
        with self._seen_lock:
            self._cand_counter += 1
            return f"cand_{self._cand_counter:04d}"

    def reset_seen(self) -> None:
        """Clear Gate 2 SHA-256 deduplication table."""
        with self._seen_lock:
            self._seen_text_sha256.clear()

    def mark_seen(self, text_sha256: str, info: dict[str, Any] | None = None) -> None:
        """Mark a ``text_sha256`` digest as already seen for Gate 2 dedup."""
        with self._seen_lock:
            self._seen_text_sha256[text_sha256] = dict(info or {})

    def get_cached_frozen_sass(self, text_sha256: str) -> str | None:
        """Return cached post-assembly frozen SASS for ``text_sha256`` if available."""
        with self._seen_lock:
            return self._frozen_cache.get(text_sha256)

    def _get_seed_legality(
        self,
        *,
        use_cubin_frozen: bool,
        sync_classes: bool,
    ) -> dict[str, Any]:
        key = (use_cubin_frozen, sync_classes)
        with self._legality_lock:
            cached = self._seed_legality_cache.get(key)
            if cached is not None:
                return cached
        src = (
            self._seed_cubin_frozen_sass
            if (use_cubin_frozen and self._seed_cubin_frozen_sass is not None)
            else self.seed_sass
        )
        cfg = {"sync_classes": True} if sync_classes else None
        reps = self.bridge.legality_report(src, config=cfg, flow=True, arch=self.arch)
        rep = _pick_kernel_entry(reps, self.kernel_name, key="kernel")
        with self._legality_lock:
            self._seed_legality_cache[key] = rep
        return rep

    # ─────────────────────────── Gate 0: Assemble ───────────────────────────

    def gate0_assemble(
        self,
        cand_sass: str,
        config: dict[str, Any] | None = None,
        *,
        allow_regcount_change: bool = False,
        allow_stale_metadata: bool = False,
        relocate_metadata: bool = True,
        standalone: bool = False,
        driver_abi: int = 13,
        template_override: bytes | None = None,
    ) -> tuple[GateResult, bytes | None, dict[str, Any] | None]:
        """Gate 0: Assemble candidate via ``cubit`` fail-closed guards (0 OPEX, 0 bugs)."""
        t0 = time.perf_counter()
        tmpl_bytes = template_override if template_override is not None else self.seed_cubin
        use_standalone = standalone or not tmpl_bytes
        try:
            if use_standalone:
                cubin_bytes, meta = self.bridge.asm_standalone(
                    cand_sass,
                    config=config,
                    driver_abi=driver_abi,
                    arch=self.arch,
                )
            else:
                cubin_bytes, meta = self.bridge.asm_template(
                    cand_sass,
                    tmpl_bytes,
                    config=config,
                    kernel=self.kernel_name,
                    allow_regcount_change=allow_regcount_change,
                    allow_stale_metadata=allow_stale_metadata,
                    relocate_metadata=relocate_metadata,
                    driver_abi=driver_abi,
                    arch=self.arch,
                )
            kmeta = _pick_kernel_entry(meta.get("kernels", []), self.kernel_name, key="name")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            metrics = {
                "arch": meta.get("arch", self.arch),
                "n_insns": int(kmeta.get("n_insns", 0)),
                "regcount": int(kmeta.get("regcount", 0)),
                "text_sha256": str(kmeta.get("text_sha256", "")),
                "cubin_bytes": len(cubin_bytes),
                "standalone": use_standalone,
            }
            return (
                GateResult(
                    gate="gate0_assemble",
                    ok=True,
                    elapsed_ms=elapsed_ms,
                    detail=(
                        f"assembled OK ({metrics['n_insns']} insns, "
                        f"regs={metrics['regcount']}, sha={metrics['text_sha256'][:12]})"
                    ),
                    metrics=metrics,
                ),
                cubin_bytes,
                meta,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return (
                GateResult(
                    gate="gate0_assemble",
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    detail=f"assemble failed: {exc}",
                    metrics={"standalone": use_standalone},
                ),
                None,
                None,
            )

    # ─────────────────────────── Gate 1: Legality ───────────────────────────

    def gate1_legality(
        self,
        cand_sass: str,
        cand_cubin: bytes | None,
        config: dict[str, Any] | None = None,
        *,
        nvl_verify_bin: str | Path | None = None,
    ) -> GateResult:
        """Gate 1: Formal legality oracle (flow=True, legality_diff==0, roundtrip_strict)."""
        t0 = time.perf_counter()
        metrics: dict[str, Any] = {}
        try:
            cand_frozen_sass: str | None = None
            roundtrip_ok = True
            text_sha256 = ""

            # Step A: roundtrip_strict check on assembled cubin (and extract exact frozen SASS)
            if cand_cubin is not None:
                kmap = self.bridge.disassemble_frozen(
                    cand_cubin, kernel=self.kernel_name, arch=self.arch
                )
                cand_frozen_sass = kmap.get(self.kernel_name)
                if cand_frozen_sass is None:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate1_legality",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=f"roundtrip_strict failed: kernel {self.kernel_name!r} missing from cubin",
                        metrics={"roundtrip_strict": False},
                    )
                rt_bytes, rt_meta = self.bridge.asm_template(
                    cand_frozen_sass,
                    cand_cubin,
                    kernel=self.kernel_name,
                    arch=self.arch,
                )
                rt_kmeta = _pick_kernel_entry(rt_meta.get("kernels", []), self.kernel_name, key="name")
                text_sha256 = str(rt_kmeta.get("text_sha256", ""))
                # Fast-path: when re-assembled cubin matches cand_cubin byte-for-byte, roundtrip is
                # proven exact without a redundant third full cubin disassembly!
                if rt_bytes == cand_cubin:
                    roundtrip_ok = True
                else:
                    rt_kmap = self.bridge.disassemble_frozen(
                        rt_bytes, kernel=self.kernel_name, arch=self.arch
                    )
                    roundtrip_ok = rt_kmap.get(self.kernel_name) == cand_frozen_sass
                metrics["roundtrip_strict"] = roundtrip_ok
                metrics["text_sha256"] = text_sha256
                if text_sha256:
                    with self._seen_lock:
                        self._frozen_cache[text_sha256] = cand_frozen_sass
                if not roundtrip_ok:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate1_legality",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail="roundtrip_strict failed: re-assembled cubin differs from candidate",
                        metrics=metrics,
                    )

            # Step A.5: Fail-closed protection for opaque __raw__ instruction words
            has_opaque_raw = (
                _contains_opaque_raw(self.seed_sass)
                or _contains_opaque_raw(self._seed_cubin_frozen_sass)
                or _contains_opaque_raw(cand_sass)
                or _contains_opaque_raw(cand_frozen_sass)
            )
            if has_opaque_raw:
                seed_cmp_src = (
                    self._seed_cubin_frozen_sass
                    if (cand_frozen_sass is not None and self._seed_cubin_frozen_sass is not None)
                    else self.seed_sass
                )
                cand_cmp_src = cand_frozen_sass if cand_frozen_sass is not None else cand_sass
                raw_ok, raw_reason, raw_diff_idxs = _verify_opaque_raw_barrier_invariance(
                    seed_cmp_src,
                    cand_cmp_src,
                    kernel_name=self.kernel_name,
                    arch=self.arch,
                )
                metrics["opaque_raw_present"] = True
                metrics["opaque_raw_barrier_change"] = not raw_ok
                if not raw_ok:
                    metrics["opaque_raw_violation_reason"] = raw_reason
                    if raw_diff_idxs:
                        metrics["opaque_raw_diff_indices"] = raw_diff_idxs[:16]
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate1_legality",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=(
                            "opaque __raw__ instructions present: scoreboard/barrier reallocation "
                            "forbidden (only non-barrier rewrites like reuse-inject are safe)"
                        ),
                        metrics=metrics,
                    )

            # Step A.6: Fail-closed protection against shifting instruction offsets in kernels
            # with hardcoded PC immediates / jump tables (CALL/RET/PRET/BRX/BRXU/JMX/JMXU/LEPC).
            # Inserting prologue instructions (e.g. UMOVs) shifts CALL return addresses (`MOV Rn, 0x...`)
            # backwards into the CALL itself -> infinite hardware loop on silicon!
            if self._seed_has_pc_sensitive:
                cand_cmp_pc = cand_frozen_sass if cand_frozen_sass is not None else cand_sass
                cand_k_pc = _pick_parsed_kernel(parse_frozen_sass(cand_cmp_pc, arch=self.arch), self.kernel_name)
                if cand_k_pc is not None and len(cand_k_pc.insns) != self._seed_insn_count:
                    metrics["pc_sensitive_offset_shift"] = True
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate1_legality",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=(
                            f"instruction count shifted ({self._seed_insn_count} -> {len(cand_k_pc.insns)}) "
                            "in kernel with CALL/RET/BRX/JMX/LEPC: hardcoded return-PC / jump-table offsets "
                            "cannot be safely shifted"
                        ),
                        metrics=metrics,
                    )

            # Step B: cubit.legality_report(flow=True) + legality_diff(seed, cand)
            use_cubin_frozen = cand_frozen_sass is not None and self._seed_cubin_frozen_sass is not None
            report_src = cand_frozen_sass if use_cubin_frozen else cand_sass
            cand_reps = self.bridge.legality_report(
                report_src, config=config, flow=True, arch=self.arch
            )
            cand_rep = _pick_kernel_entry(cand_reps, self.kernel_name, key="kernel")
            sc_flag = bool(cand_rep.get("sync_classes", False))
            seed_rep = self._get_seed_legality(
                use_cubin_frozen=use_cubin_frozen,
                sync_classes=sc_flag,
            )

            diff = self.bridge.legality_diff(seed_rep, cand_rep)
            diff_ok = bool(diff.get("ok", False))
            new_findings = diff.get("new", [])
            closer_findings = diff.get("closer", [])
            not_comp = diff.get("not_comparable")

            # Support legitimate instruction-count changes (e.g. Track I l2-policy/UDP
            # prologue insertions) with strict fail-closed zero-regression invariants.
            lc_reason = ""
            if not diff_ok and diff.get("verdict") == "not-comparable" and (
                int(seed_rep.get("instructions", 0)) != int(cand_rep.get("instructions", 0))
            ):
                from sasskit.rewrite.pipeline import _validate_length_changed_legality

                diff_ok, lc_reason = _validate_length_changed_legality(
                    seed_rep, cand_rep, strict_reuse_zero=False
                )

            # When seed itself already uses hardware counter-based scoreboard sharing
            # (recycle_stale > 0, e.g. >5 concurrent LDSMs on SM120 with SB0 reserved for
            # LDGDEPBAR), recoloring scoreboards across instructions moves the recycle-stale
            # key indices without introducing any RAW/WAR/WAW/dep/store/reuse hazard. Accept
            # fail-closed ONLY when every new finding is exclusively `recycle-stale`, zero
            # closer findings exist, and all scoreboard/flow counts are <= seed.
            if (
                not diff_ok
                and not not_comp
                and not closer_findings
                and new_findings
                and all(
                    f.get("list") == "scoreboard"
                    and str(f.get("key", "")).startswith("recycle-stale ")
                    for f in new_findings
                )
            ):
                s_sb = seed_rep.get("scoreboard", {})
                c_sb = cand_rep.get("scoreboard", {})
                s_fl = seed_rep.get("flow", {})
                c_fl = cand_rep.get("flow", {})
                if (
                    int(s_sb.get("recycle_stale", 0)) > 0
                    and int(c_sb.get("recycle_stale", 0)) <= int(s_sb.get("recycle_stale", 0))
                    and int(c_fl.get("recycle_stale", 0)) <= int(s_fl.get("recycle_stale", 0))
                    and int(c_sb.get("raw", 0)) <= int(s_sb.get("raw", 0))
                    and int(c_sb.get("war", 0)) <= int(s_sb.get("war", 0))
                    and int(c_sb.get("waw", 0)) <= int(s_sb.get("waw", 0))
                    and int(c_sb.get("wrap_raw", 0)) <= int(s_sb.get("wrap_raw", 0))
                    and int(c_sb.get("wrap_war", 0)) <= int(s_sb.get("wrap_war", 0))
                    and int(c_fl.get("raw", 0)) <= int(s_fl.get("raw", 0))
                    and int(c_fl.get("war", 0)) <= int(s_fl.get("war", 0))
                    and int(c_fl.get("ends", 0)) <= int(s_fl.get("ends", 0))
                ):
                    diff_ok = True
                    metrics["recycle_stale_recolored_ok"] = True

            sb = cand_rep.get("scoreboard", {})
            fl = cand_rep.get("flow", {})
            dep = cand_rep.get("dep", {})
            reuse = cand_rep.get("reuse", {})
            metrics.update({
                "legality_ok": diff_ok,
                "verdict": diff.get("verdict", "unknown"),
                "not_comparable": not_comp,
                "new_count": len(new_findings),
                "closer_count": len(closer_findings),
                "sync_classes": sc_flag,
                "scoreboard_raw": int(sb.get("raw", 0)),
                "flow_raw": int(fl.get("raw", 0)),
                "dep_below_cell": int(dep.get("below_cell", 0)),
                "reuse_flags": int(reuse.get("flags", 0)),
                "roundtrip_strict": roundtrip_ok,
            })

            if not diff_ok:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                sample = (new_findings + closer_findings)[:2]
                sample_txt = "; ".join(str(x.get("text", x.get("key", ""))) for x in sample)
                reason = (
                    f"length-changed legality failed: {lc_reason}"
                    if lc_reason
                    else (
                        f"not-comparable ({not_comp})"
                        if not_comp
                        else f"verdict={diff.get('verdict')} new={len(new_findings)} closer={len(closer_findings)}"
                    )
                )
                detail = f"legality_diff REJECTED: {reason}" + (f" [{sample_txt}]" if sample_txt else "")
                return GateResult(
                    gate="gate1_legality",
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    detail=detail,
                    metrics=metrics,
                )

            # Step B.5: Fail-closed RD8 Wave 4 P0 silicon soundness check
            # (blocks newly introduced [Wx:Y:S01]->[Bx], DEPBAR.LE S<4, unbarriered/non-uniform
            # S2UR, R2UR Tier-3 Stage-0 12c(Y=0), and single-buffered LDGSTS.E.BYPASS SMEM WAW).
            from sasskit.audit.rules_common import (
                count_rd8_p0_soundness_violations,
                diff_rd8_p0_soundness,
            )
            from sasskit.rewrite.pipeline import (
                compute_sound_reg_liveness,
                diff_entry_liveness,
            )

            cand_k_rd8 = _pick_parsed_kernel(parse_frozen_sass(report_src, arch=self.arch), self.kernel_name)
            if cand_k_rd8 is not None:
                cand_rd8_counts = count_rd8_p0_soundness_violations(cand_k_rd8, self.arch)
                rd8_regs = diff_rd8_p0_soundness(self._seed_rd8_p0_counts, cand_rd8_counts)
                metrics["rd8_p0_soundness_ok"] = not rd8_regs
                if rd8_regs:
                    metrics["rd8_p0_regressions"] = rd8_regs
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate1_legality",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=f"RD8 P0 silicon soundness REJECTED: {', '.join(rd8_regs)}",
                        metrics=metrics,
                    )

                if self._seed_sound_liveness is not None:
                    cand_live = compute_sound_reg_liveness(cand_k_rd8, self.bridge)
                    new_entry_r, new_entry_u = diff_entry_liveness(self._seed_sound_liveness, cand_live)
                    metrics["entry_liveness_ok"] = not (new_entry_r or new_entry_u)
                    if new_entry_r or new_entry_u:
                        bad_parts: list[str] = []
                        if new_entry_r:
                            bad_parts.append("GPRs=" + ",".join(f"R{r}" for r in new_entry_r[:8]))
                        if new_entry_u:
                            bad_parts.append("UGPRs=" + ",".join(f"UR{u}" for u in new_entry_u[:8]))
                        metrics["new_entry_live_in_gprs"] = new_entry_r
                        metrics["new_entry_live_in_ugprs"] = new_entry_u
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return GateResult(
                            gate="gate1_legality",
                            ok=False,
                            elapsed_ms=elapsed_ms,
                            detail=(
                                "Entry-liveness soundness REJECTED: newly uninitialized "
                                + " ".join(bad_parts)
                            ),
                            metrics=metrics,
                        )

            # Step C: optional nvl-verify V1-V6 check
            if nvl_verify_bin is not None and cand_cubin is not None:
                nvl_bin = Path(nvl_verify_bin)
                if not nvl_bin.is_file():
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate1_legality",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=f"nvl-verify binary not found: {nvl_bin}",
                        metrics={**metrics, "nvl_verify_ok": False},
                    )
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                    tf.write(cand_cubin)
                    tmp_cubin = Path(tf.name)
                try:
                    proc = subprocess.run(
                        [str(nvl_bin), str(tmp_cubin)],
                        capture_output=True,
                        text=True,
                        timeout=30.0,
                        check=False,
                    )
                    nvl_ok = proc.returncode == 0
                    metrics["nvl_verify_ok"] = nvl_ok
                    if not nvl_ok:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return GateResult(
                            gate="gate1_legality",
                            ok=False,
                            elapsed_ms=elapsed_ms,
                            detail=f"nvl-verify REJECTED (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}",
                            metrics=metrics,
                        )
                finally:
                    tmp_cubin.unlink(missing_ok=True)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return GateResult(
                gate="gate1_legality",
                ok=True,
                elapsed_ms=elapsed_ms,
                detail=(
                    f"legality PASS (verdict=clean, new=0, closer=0, "
                    f"flow_raw={metrics['flow_raw']}, roundtrip_strict={roundtrip_ok})"
                ),
                metrics=metrics,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return GateResult(
                gate="gate1_legality",
                ok=False,
                elapsed_ms=elapsed_ms,
                detail=f"legality check error: {exc}",
                metrics=metrics,
            )

    # ─────────────────────────── Gate 2: Cost Triage & Dedup ───────────────────────────

    def gate2_cost_triage(
        self,
        cand_sass: str,
        cand_cubin: bytes | None,
        text_sha256: str,
        *,
        max_regression_pct: float = 5.0,
        deduplicate: bool = True,
    ) -> GateResult:
        """Gate 2: SHA-256(.text) deduplication and ``cost_*.json`` regression filter."""
        t0 = time.perf_counter()
        digest = text_sha256 or hashlib.sha256(cand_cubin or cand_sass.encode("utf-8")).hexdigest()

        if deduplicate:
            with self._seen_lock:
                if digest in self._seen_text_sha256:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    prev = self._seen_text_sha256[digest]
                    return GateResult(
                        gate="gate2_cost_triage",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=f"duplicate text_sha256={digest[:12]} (already evaluated)",
                        metrics={
                            "duplicate": True,
                            "text_sha256": digest,
                            "cost_seed": self.seed_cost,
                            "cost_cand": prev.get("cost_cand"),
                        },
                    )

        scored_sass = self.get_cached_frozen_sass(digest)
        if scored_sass is None and cand_cubin is not None and self.bridge.has_func("disassemble_frozen"):
            try:
                kmap = self.bridge.disassemble_frozen(
                    cand_cubin, kernel=self.kernel_name, arch=self.arch
                )
                scored_sass = kmap.get(self.kernel_name) or next(iter(kmap.values()), None)
                if scored_sass is not None:
                    with self._seen_lock:
                        self._frozen_cache[digest] = scored_sass
            except Exception:
                scored_sass = None
        if scored_sass is None:
            scored_sass = cand_sass

        cand_cost, cost_metrics = score_sass_cost(
            scored_sass,
            self.cost_table,
            arch=self.arch,
            kernel_name=self.kernel_name,
            cubin_bytes=cand_cubin,
            bridge=self.bridge,
        )

        if self.seed_cost > 0.0:
            regression_pct = (cand_cost - self.seed_cost) / self.seed_cost * 100.0
        else:
            regression_pct = 0.0
        improvement_pct = -regression_pct
        ok = regression_pct <= max_regression_pct

        # Built-in sasskit.physics TDP/DVFS/RF-bank triage: preserves cycle-slower / TDP-faster winners!
        phys_metrics: dict[str, Any] = {}
        eff_cost = cand_cost
        if (
            self._phys_predictor is not None
            and self._phys_extract is not None
            and self._phys_seed_feats is not None
        ):
            try:
                cand_feats = self._phys_extract(
                    scored_sass,
                    history=self._phys_history,
                    arch=self.arch,
                    kernel_name=self.kernel_name,
                )
                pr = self._phys_predictor.predict_pair(cand_feats, self._phys_seed_feats)
                phys_pred_pct = float(pr.pred_pct_change)
                phys_metrics = {
                    "physics_model": str(pr.model_name),
                    "physics_pred_pct": round(phys_pred_pct, 3),
                    "physics_unc_log": round(float(pr.uncertainty_log), 4),
                    "physics_abstain": bool(pr.abstain_to_base),
                    "cost_table_cand": round(cand_cost, 3),
                    "cost_table_regression_pct": round(regression_pct, 3),
                }
                eff_cost = max(0.001, self.seed_cost * (1.0 + phys_pred_pct / 100.0))
                if not pr.abstain_to_base:
                    ok = ok or (phys_pred_pct <= max_regression_pct)
                    regression_pct = phys_pred_pct
                    improvement_pct = -phys_pred_pct
            except Exception:
                pass
        cand_cost = eff_cost

        # Atomic check-and-insert under lock for thread safety
        if deduplicate:
            with self._seen_lock:
                if digest in self._seen_text_sha256:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return GateResult(
                        gate="gate2_cost_triage",
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail=f"duplicate text_sha256={digest[:12]} (concurrently evaluated)",
                        metrics={
                            "duplicate": True,
                            "text_sha256": digest,
                            "cost_seed": self.seed_cost,
                            "cost_cand": cand_cost,
                        },
                    )
                self._seen_text_sha256[digest] = {
                    "cost_cand": cand_cost,
                    "regression_pct": regression_pct,
                }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = {
            "duplicate": False,
            "text_sha256": digest,
            "cost_seed": round(self.seed_cost, 3),
            "cost_cand": round(cand_cost, 3),
            "regression_pct": round(regression_pct, 3),
            "improvement_pct": round(improvement_pct, 3),
            **cost_metrics,
            **phys_metrics,
        }
        if ok:
            detail = (
                f"cost PASS: {self.seed_cost:.1f} -> {cand_cost:.1f} "
                f"({improvement_pct:+.2f}%, max_reg={max_regression_pct:.1f}%)"
            )
        else:
            detail = (
                f"cost REJECTED: regression {regression_pct:+.2f}% > {max_regression_pct:.1f}% "
                f"({self.seed_cost:.1f} -> {cand_cost:.1f})"
            )
        return GateResult(
            gate="gate2_cost_triage",
            ok=ok,
            elapsed_ms=elapsed_ms,
            detail=detail,
            metrics=metrics,
        )

    # ─────────────────────────── Gate 3: Silicon AB/BA ───────────────────────────

    def gate3_silicon(
        self,
        cand_cubin: bytes,
        *,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "iso-clock",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
    ) -> tuple[GateResult, AbbaResult | None]:
        """Gate 3: Run silicon verification and counter-ordered AB/BA measurement."""
        t0 = time.perf_counter()
        if self.executor is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return (
                GateResult(
                    gate="gate3_silicon",
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    detail="no BenchExecutor configured for Gate 3 silicon certification",
                    metrics={},
                ),
                None,
            )

        try:
            abba = self.executor.run_abba(
                self.seed_cubin,
                cand_cubin,
                self.kernel_name,
                reps=reps,
                min_wins=min_wins,
                min_gain_pct=min_gain_pct,
                power_mode=power_mode,
                warmup_us=warmup_us,
                l2_flush_mb=l2_flush_mb,
                determinism_runs=determinism_runs,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            metrics: dict[str, Any] = {
                "wins": abba.wins,
                "reps": abba.reps,
                "seed_median_us": round(abba.seed_median_us, 3),
                "cand_median_us": round(abba.cand_median_us, 3),
                "speedup": round(abba.speedup, 4),
                "gain_pct": round(abba.gain_pct, 3),
                "power_mode": abba.power_mode,
                "bit_exact": abba.correctness.bit_exact if abba.correctness else None,
                "deterministic_runs": abba.correctness.deterministic_runs if abba.correctness else 0,
            }
            return (
                GateResult(
                    gate="gate3_silicon",
                    ok=abba.accepted,
                    elapsed_ms=elapsed_ms,
                    detail=abba.detail,
                    metrics=metrics,
                ),
                abba,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return (
                GateResult(
                    gate="gate3_silicon",
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    detail=f"silicon execution failed: {exc}",
                    metrics={},
                ),
                None,
            )

    # ─────────────────────────── Combined Entrypoints ───────────────────────────

    def evaluate_cpu_gates(
        self,
        cand_sass: str,
        config: dict[str, Any] | None = None,
        *,
        candidate_id: str | None = None,
        allow_regcount_change: bool = False,
        allow_stale_metadata: bool = False,
        relocate_metadata: bool = True,
        standalone: bool = False,
        driver_abi: int = 13,
        nvl_verify_bin: str | Path | None = None,
        max_regression_pct: float = 5.0,
        deduplicate: bool = True,
        template_override: bytes | None = None,
    ) -> tuple[CandidateCert, bytes | None]:
        """Run CPU Gates 0 -> 1 -> 2 fail-closed; never touches the GPU."""
        cid = candidate_id or self._next_candidate_id()
        cfg = dict(config or {})
        gates: list[GateResult] = []

        # Gate 0
        g0, cubin_bytes, meta = self.gate0_assemble(
            cand_sass,
            config=cfg or None,
            allow_regcount_change=allow_regcount_change,
            allow_stale_metadata=allow_stale_metadata,
            relocate_metadata=relocate_metadata,
            standalone=standalone,
            driver_abi=driver_abi,
            template_override=template_override,
        )
        gates.append(g0)
        if not g0.ok or cubin_bytes is None:
            return (
                CandidateCert(
                    candidate_id=cid,
                    kernel_name=self.kernel_name,
                    arch=self.arch,
                    text_sha256="",
                    config=cfg,
                    gates=gates,
                    accepted=False,
                    cost_seed=self.seed_cost,
                    cost_cand=None,
                    abba=None,
                ),
                None,
            )

        text_sha256 = str(g0.metrics.get("text_sha256", ""))
        if not text_sha256 and meta:
            kmeta = _pick_kernel_entry(meta.get("kernels", []), self.kernel_name, key="name")
            text_sha256 = str(kmeta.get("text_sha256", ""))

        # Gate 1
        g1 = self.gate1_legality(
            cand_sass,
            cubin_bytes,
            config=cfg or None,
            nvl_verify_bin=nvl_verify_bin,
        )
        gates.append(g1)
        if not g1.ok:
            return (
                CandidateCert(
                    candidate_id=cid,
                    kernel_name=self.kernel_name,
                    arch=self.arch,
                    text_sha256=text_sha256,
                    config=cfg,
                    gates=gates,
                    accepted=False,
                    cost_seed=self.seed_cost,
                    cost_cand=None,
                    abba=None,
                ),
                None,
            )

        # Gate 2
        g2 = self.gate2_cost_triage(
            cand_sass,
            cubin_bytes,
            text_sha256,
            max_regression_pct=max_regression_pct,
            deduplicate=deduplicate,
        )
        gates.append(g2)
        cost_cand = g2.metrics.get("cost_cand")
        return (
            CandidateCert(
                candidate_id=cid,
                kernel_name=self.kernel_name,
                arch=self.arch,
                text_sha256=text_sha256,
                config=cfg,
                gates=gates,
                accepted=g2.ok,
                cost_seed=self.seed_cost,
                cost_cand=float(cost_cand) if cost_cand is not None else None,
                abba=None,
            ),
            cubin_bytes if g2.ok else None,
        )

    def certify(
        self,
        cand_sass: str,
        config: dict[str, Any] | None = None,
        *,
        candidate_id: str | None = None,
        allow_regcount_change: bool = False,
        allow_stale_metadata: bool = False,
        standalone: bool = False,
        driver_abi: int = 13,
        nvl_verify_bin: str | Path | None = None,
        max_regression_pct: float = 5.0,
        deduplicate: bool = True,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "iso-clock",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
    ) -> tuple[CandidateCert, bytes | None]:
        """Run full 4-Gate Certification Funnel (Gates 0 -> 1 -> 2 -> 3)."""
        cert, cubin_bytes = self.evaluate_cpu_gates(
            cand_sass,
            config=config,
            candidate_id=candidate_id,
            allow_regcount_change=allow_regcount_change,
            allow_stale_metadata=allow_stale_metadata,
            standalone=standalone,
            driver_abi=driver_abi,
            nvl_verify_bin=nvl_verify_bin,
            max_regression_pct=max_regression_pct,
            deduplicate=deduplicate,
        )
        if not cert.accepted or cubin_bytes is None:
            return cert, None

        g3, abba = self.gate3_silicon(
            cubin_bytes,
            reps=reps,
            min_wins=min_wins,
            min_gain_pct=min_gain_pct,
            power_mode=power_mode,
            warmup_us=warmup_us,
            l2_flush_mb=l2_flush_mb,
            determinism_runs=determinism_runs,
        )
        cert.gates.append(g3)
        cert.abba = abba
        cert.accepted = g3.ok
        return cert, (cubin_bytes if cert.accepted else None)
