"""Iterative `nvl-verify` V1–V6 Repair Loop (`NvlopFixer`) for MegaVM `.nvlop` Tasklets (`T14`).

Feeds raw 128-bit Blackwell SASS bytes to a live :class:`NvlVerifyDaemon` in up to
``max_rounds`` iterations (default 5):

- **Fail-closed immediately** (never deletes semantic instructions!) on:
  ``V5_TMEM_LEAK``, ``V6_TMA_SFI_*``, ``V3_FORBIDDEN_OP`` (``TRAP``/``KILL``/``EXIT``),
  ``V3_INDIRECT_CTRL_FLOW``, ``V3_BRANCH_OOB``, ``V2_CONST_BANK_VIOLATION``, ``V1_*``.
- **`V3_RET_WAIT_MASK`**: patches ``RET`` word's ``wait_mask`` to ``0x3F`` (``word_hi |= 0x3F << 52``).
- **`V4_OPEX_STALL_YIELD`**: clears ``yield_flag`` on any ``stall >= 12`` word (``word_hi &= ~(1 << 45)``).
- **`V4_SILICON_STALL_FLOOR` / `V4_GUARDED_ATOMIC_FLOOR` / `V4_SILICON_GUARD_FLOOR`**:
  raises producer stall to satisfy the ``dep_latency_sm103a.json`` / A88 silicon floor
  (clearing ``Y`` whenever stall ``>= 12``, and on A88 guard-hold words at stall ``>= 3``),
  with ``cubit`` ``stallfix`` / scheduler fallback when needed.
- **`V4_UNBARRIERED_VAR_LAT` / `V4_SCOREBOARD_RAW_CFG`**: re-schedules through ``cubit``
  with ``sync_classes=True, wait_policy=True, sched2=True, sched2_lat="sm103a"``.
- **`V2_REG_ENVELOPE`**: invokes zero-trampoline :class:`RegRescuePass` targeting ``max_regs``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Any

from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.backend.nvl_bridge import BLACKWELL_MAX_UREGS, NvlVerifyDaemon
from sasskit.ir.model import ControlWord, parse_frozen_sass
from sasskit.nvlop.builder import (
    WAIT_MASK_ALL,
    WAIT_MASK_SHIFT,
    YIELD_SHIFT,
    assemble_tasklet_sass_text,
    disassemble_raw_tasklet,
    pack_ctrl_hi,
    pack_word_u64,
    unpack_ctrl_hi,
    unpack_word_u64,
)
from sasskit.rewrite.reg_rescue import RegRescuePass

_HAVE_NEED_RE = re.compile(r"have\s*=\s*(\d+)\s*<\s*need\s*=\s*(\d+)")
_DIST_RE = re.compile(r"distance\s+(\d+)\s*<\s*(\d+)")
_DESC_PROD_CONS_RE = re.compile(r"\[(\d+)\].*?->\s*\[(\d+)\]")
_AT_PC_RE = re.compile(r"@\s*0x([0-9a-fA-F]+)")

# Rules that MUST fail closed immediately — never silently delete semantic instructions
FAIL_CLOSED_EXACT_RULES = frozenset({
    "V5_TMEM_LEAK",
    "V5_ASYNC_UNSYNCED",
    "V3_FORBIDDEN_OP",
    "V3_INDIRECT_CTRL_FLOW",
    "V3_BRANCH_OOB",
    "V3_MISSING_RET",
    "V3_FALLTHROUGH_END",
    "V3_RET_MODE",
    "V3_GUARDED_ATOMIC_BUG080",
    "V3_GUARDED_ATOMIC_UNIFORM_GUARD",
    "V2_CONST_BANK_VIOLATION",
    "V2_UREG_ENVELOPE",
})

_RESCHED_RULES = frozenset({
    "V4_UNBARRIERED_VAR_LAT",
    "V4_SCOREBOARD_RAW_CFG",
})

_STALL_FLOOR_RULES = frozenset({
    "V4_SILICON_STALL_FLOOR",
    "V4_GUARDED_ATOMIC_FLOOR",
    "V4_SILICON_GUARD_FLOOR",
})


def is_fail_closed_rule(rule: str) -> bool:
    """Return True if ``rule`` must abort repair immediately without altering semantics."""
    if rule in FAIL_CLOSED_EXACT_RULES:
        return True
    if rule.startswith("V6_TMA_SFI_"):
        return True
    if rule.startswith("V1_"):
        return True
    return False


@dataclass(frozen=True)
class FixStep:
    """One atomic repair action recorded by :class:`NvlopFixer`."""

    round_idx: int
    rule: str
    insn_idx: int
    pc: str
    action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "rule": self.rule,
            "insn_idx": self.insn_idx,
            "pc": self.pc,
            "action": self.action,
        }


@dataclass
class FixResult:
    """Structured outcome of running :class:`NvlopFixer` over raw 128-bit tasklet bytes."""

    ok: bool
    raw_sass: bytes
    rounds: int
    steps: list[FixStep] = field(default_factory=list)
    initial_verdict: dict[str, Any] = field(default_factory=dict)
    final_verdict: dict[str, Any] = field(default_factory=dict)
    aborted_fail_closed: bool = False
    fail_closed_findings: list[dict[str, Any]] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "code_bytes": len(self.raw_sass),
            "rounds": self.rounds,
            "steps": [s.to_dict() for s in self.steps],
            "initial_error_count": int(self.initial_verdict.get("error_count", 0)),
            "final_error_count": int(self.final_verdict.get("error_count", 0)),
            "aborted_fail_closed": self.aborted_fail_closed,
            "fail_closed_findings": list(self.fail_closed_findings),
            "detail": self.detail,
        }


def _granule_up(n: int, granule: int = 8) -> int:
    val = max(granule, int(n))
    return ((val + granule - 1) // granule) * granule


def _parse_floor_finding(
    finding: dict[str, Any],
    n_insns: int,
    dep_table: dict[str, Any] | None,
) -> tuple[int, int, int, int]:
    """Extract ``(prod_idx, cons_idx, have, need)`` from a V4 stall-floor finding."""
    detail = str(finding.get("detail", ""))
    rule = str(finding.get("rule", ""))
    cons_idx = int(finding.get("insn_idx", 0))
    prod_idx = max(0, cons_idx - 1)

    m_pc_desc = _DESC_PROD_CONS_RE.search(detail)
    if m_pc_desc:
        prod_idx = int(m_pc_desc.group(1))
        cons_idx = int(m_pc_desc.group(2))
    else:
        m_at = _AT_PC_RE.search(detail)
        if m_at:
            prod_pc = int(m_at.group(1), 16)
            if prod_pc % 16 == 0:
                prod_idx = prod_pc // 16

    prod_idx = max(0, min(prod_idx, n_insns - 1))
    cons_idx = max(0, min(cons_idx, n_insns - 1))

    m_hn = _HAVE_NEED_RE.search(detail) or _DIST_RE.search(detail)
    if m_hn:
        have = int(m_hn.group(1))
        need = int(m_hn.group(2))
    else:
        defaults = (dep_table or {}).get("defaults", {})
        if rule in ("V4_GUARDED_ATOMIC_FLOOR", "V4_SILICON_GUARD_FLOOR"):
            need = int(defaults.get("guard", 13))
        else:
            need = int(defaults.get("data", 5))
        have = max(0, need - 1)

    return prod_idx, cons_idx, have, need


class NvlopFixer:
    """Iterative V1–V6 verifier-guided tasklet repair engine backed by ``nvl-verify --daemon``."""

    def __init__(
        self,
        *,
        daemon: NvlVerifyDaemon | None = None,
        bridge: CubitBridge | None = None,
        max_rounds: int = 5,
        arch: str = "sm_103a",
    ) -> None:
        self.daemon = daemon
        self.bridge = bridge or CubitBridge()
        self.max_rounds = max(1, int(max_rounds))
        self.arch = canonical_arch(arch)
        self._dep_table = self.bridge.load_dep_latency_table(self.arch)

    def _run_reg_rescue(
        self,
        raw_sass: bytes,
        *,
        max_regs: int,
        max_reg_used: int,
        require_ret_drain_all: bool,
    ) -> tuple[bytes, str] | None:
        """Attempt zero-trampoline register compaction via ``RegRescuePass`` targeting ``max_regs``."""
        orig_rc = _granule_up(max(max_reg_used + 1, max_regs + 1), granule=8)
        sass_text = disassemble_raw_tasklet(
            raw_sass,
            arch=self.arch,
            name="tasklet",
            include_ctrl=True,
            regcount=orig_rc,
            bridge=self.bridge,
        )
        kernels = parse_frozen_sass(sass_text, arch=self.arch)
        if not kernels:
            return None
        kernel = kernels[0]

        reg_pass = RegRescuePass(bridge=self.bridge)
        sites = reg_pass.analyze(kernel)
        repaired_sass: str | None = None
        action_detail = ""

        if sites:
            res = reg_pass.apply(kernel, sites)
            if res.applied and res.sass_text != sass_text:
                repaired_sass = res.sass_text
                action_detail = res.detail

        # If target `max_regs` is not 8-granule aligned (so granule pass declined) but
        # cubit.ra_full itself fits strictly within `max_regs`, adopt its allocation cleanly.
        if repaired_sass is None and self.bridge.has_func("ra_full"):
            try:
                out_text, reports = self.bridge.ra_full(sass_text, arch=self.arch)
                for rep in reports:
                    full = rep.get("full")
                    if isinstance(full, dict) and full.get("r_watermark") is not None:
                        wm = int(full["r_watermark"])
                        if wm <= max_regs and out_text != sass_text:
                            repaired_sass = out_text
                            action_detail = (
                                f"RegRescuePass / cubit.ra_full compacted registers "
                                f"(max_reg_used={max_reg_used} -> watermark={wm} <= max_regs={max_regs})"
                            )
                            break
            except Exception:
                repaired_sass = None

        if repaired_sass is None:
            return None

        rebuilt = assemble_tasklet_sass_text(
            repaired_sass,
            arch=self.arch,
            kernel_name="tasklet",
            max_regs=max_regs,
            config=None,
            bridge=self.bridge,
            force_ret_wait_mask=require_ret_drain_all,
        )
        if rebuilt == raw_sass:
            return None
        return rebuilt, action_detail

    def _run_cubit_reschedule(
        self,
        raw_sass: bytes,
        *,
        max_regs: int,
        require_ret_drain_all: bool,
    ) -> tuple[bytes, str] | None:
        """Re-schedule raw tasklet via ``cubit`` with ``sync_classes/wait_policy/sched2/sm103a``."""
        unfrozen_sass = disassemble_raw_tasklet(
            raw_sass,
            arch=self.arch,
            name="tasklet",
            include_ctrl=False,
            bridge=self.bridge,
        )
        cfg = {
            "sync_classes": True,
            "wait_policy": True,
            "sched2": True,
            "sched2_lat": "sm103a",
        }
        rebuilt = assemble_tasklet_sass_text(
            unfrozen_sass,
            arch=self.arch,
            kernel_name="tasklet",
            max_regs=max_regs,
            config=cfg,
            bridge=self.bridge,
            force_ret_wait_mask=require_ret_drain_all,
        )
        if rebuilt == raw_sass:
            return None
        return (
            rebuilt,
            "re-scheduled via cubit (sync_classes=True, wait_policy=True, sched2=True, sched2_lat='sm103a')",
        )

    def _try_cubit_stallfix(
        self,
        raw_sass: bytes,
        *,
        max_regs: int,
        require_ret_drain_all: bool,
    ) -> tuple[bytes, str] | None:
        """Fallback: invoke ``cubit.stallfix_run`` when available and table provides stallfix rules."""
        if not self.bridge.has_func("stallfix_run"):
            return None
        n_insns = len(raw_sass) // 16
        if n_insns == 0:
            return None
        frozen_sass = disassemble_raw_tasklet(
            raw_sass,
            arch=self.arch,
            name="tasklet",
            include_ctrl=True,
            bridge=self.bridge,
        )
        # Attempt stallfix using dep_latency_sm103a defaults if rules JSON is available
        if not self._dep_table or "stallfix" not in self._dep_table:
            return None
        plan_json = json.dumps({
            "arch": self.arch,
            "kernels": {"tasklet": {"windows": [[0, n_insns]]}},
        })
        rules_json = json.dumps(self._dep_table["stallfix"])
        try:
            fixed_sass, reports = self.bridge.stallfix_run(
                frozen_sass, plan_json, rules_json, arch=self.arch
            )
            if fixed_sass == frozen_sass:
                return None
            rebuilt = assemble_tasklet_sass_text(
                fixed_sass,
                arch=self.arch,
                kernel_name="tasklet",
                max_regs=max_regs,
                config=None,
                bridge=self.bridge,
                force_ret_wait_mask=require_ret_drain_all,
            )
            n_raises = sum(int(r.get("n_raises", 0)) for r in reports)
            return rebuilt, f"cubit stallfix_run raised {n_raises} stall(s)"
        except Exception:
            return None

    def fix(
        self,
        raw_sass: bytes,
        *,
        max_regs: int = 128,
        max_uregs: int = BLACKWELL_MAX_UREGS,
        ret_mode: str = "abs",
        strict_dep_floors: bool = True,
        require_ret_drain_all: bool = True,
        strict_tma_sfi: bool = False,
        legacy_ban_guarded_atomics: bool = False,
    ) -> FixResult:
        """Iteratively verify and repair ``raw_sass`` until V1–V6 PASS or fail-closed abort."""
        if self.daemon is not None:
            return self._fix_with_daemon(
                self.daemon,
                bytes(raw_sass),
                max_regs=max_regs,
                max_uregs=max_uregs,
                ret_mode=ret_mode,
                strict_dep_floors=strict_dep_floors,
                require_ret_drain_all=require_ret_drain_all,
                strict_tma_sfi=strict_tma_sfi,
                legacy_ban_guarded_atomics=legacy_ban_guarded_atomics,
            )

        with NvlVerifyDaemon() as owned_daemon:
            return self._fix_with_daemon(
                owned_daemon,
                bytes(raw_sass),
                max_regs=max_regs,
                max_uregs=max_uregs,
                ret_mode=ret_mode,
                strict_dep_floors=strict_dep_floors,
                require_ret_drain_all=require_ret_drain_all,
                strict_tma_sfi=strict_tma_sfi,
                legacy_ban_guarded_atomics=legacy_ban_guarded_atomics,
            )

    def _fix_with_daemon(
        self,
        daemon: NvlVerifyDaemon,
        raw_sass: bytes,
        *,
        max_regs: int,
        max_uregs: int,
        ret_mode: str,
        strict_dep_floors: bool,
        require_ret_drain_all: bool,
        strict_tma_sfi: bool,
        legacy_ban_guarded_atomics: bool,
    ) -> FixResult:
        current = bytes(raw_sass)
        steps: list[FixStep] = []
        initial_verdict: dict[str, Any] = {}
        verdict: dict[str, Any] = {}

        def verify_now(buf: bytes) -> dict[str, Any]:
            return daemon.verify_bytes(
                buf,
                max_regs=max_regs,
                max_uregs=max_uregs,
                ret_mode=ret_mode,
                strict_dep_floors=strict_dep_floors,
                require_ret_drain_all=require_ret_drain_all,
                strict_tma_sfi=strict_tma_sfi,
                legacy_ban_guarded_atomics=legacy_ban_guarded_atomics,
            )

        verdict = verify_now(current)
        initial_verdict = verdict
        if verdict.get("ok"):
            return FixResult(
                ok=True,
                raw_sass=current,
                rounds=0,
                steps=steps,
                initial_verdict=initial_verdict,
                final_verdict=verdict,
                detail="Tasklet already passes nvl-verify V1–V6 (0 repairs needed).",
            )

        for round_idx in range(1, self.max_rounds + 1):
            errors: list[dict[str, Any]] = list(verdict.get("errors", []))

            # 1. Fail-closed gate FIRST — NEVER delete semantic instructions!
            fc_findings = [e for e in errors if is_fail_closed_rule(str(e.get("rule", "")))]
            if fc_findings:
                summary = "; ".join(
                    f"{f.get('rule')} @ {f.get('pc')}: {f.get('detail')}"
                    for f in fc_findings[:3]
                )
                return FixResult(
                    ok=False,
                    raw_sass=current,
                    rounds=round_idx,
                    steps=steps,
                    initial_verdict=initial_verdict,
                    final_verdict=verdict,
                    aborted_fail_closed=True,
                    fail_closed_findings=fc_findings,
                    detail=f"FAIL-CLOSED abort (unrepairable semantic/safety violation): {summary}",
                )

            rules_present = {str(e.get("rule", "")) for e in errors}
            n_insns = len(current) // 16
            mutated = False

            # 2. V2_REG_ENVELOPE -> invoke RegRescuePass targeting max_regs
            if "V2_REG_ENVELOPE" in rules_present:
                max_reg_used = int(verdict.get("max_reg_used", max_regs))
                rescued = self._run_reg_rescue(
                    current,
                    max_regs=max_regs,
                    max_reg_used=max_reg_used,
                    require_ret_drain_all=require_ret_drain_all,
                )
                if rescued is not None:
                    new_bytes, action_desc = rescued
                    first_v2 = next(e for e in errors if e.get("rule") == "V2_REG_ENVELOPE")
                    steps.append(
                        FixStep(
                            round_idx=round_idx,
                            rule="V2_REG_ENVELOPE",
                            insn_idx=int(first_v2.get("insn_idx", 0)),
                            pc=str(first_v2.get("pc", "0x0")),
                            action=action_desc,
                        )
                    )
                    current = new_bytes
                    verdict = verify_now(current)
                    if verdict.get("ok"):
                        return FixResult(
                            ok=True,
                            raw_sass=current,
                            rounds=round_idx,
                            steps=steps,
                            initial_verdict=initial_verdict,
                            final_verdict=verdict,
                            detail=f"PASS after {round_idx} repair round(s) ({len(steps)} step(s)).",
                        )
                    continue

            # 3. V4_UNBARRIERED_VAR_LAT / V4_SCOREBOARD_RAW_CFG -> re-schedule via cubit
            if rules_present & _RESCHED_RULES:
                resched = self._run_cubit_reschedule(
                    current,
                    max_regs=max_regs,
                    require_ret_drain_all=require_ret_drain_all,
                )
                if resched is not None:
                    new_bytes, action_desc = resched
                    first_sb = next(e for e in errors if str(e.get("rule", "")) in _RESCHED_RULES)
                    steps.append(
                        FixStep(
                            round_idx=round_idx,
                            rule=str(first_sb.get("rule", "")),
                            insn_idx=int(first_sb.get("insn_idx", 0)),
                            pc=str(first_sb.get("pc", "0x0")),
                            action=action_desc,
                        )
                    )
                    current = new_bytes
                    verdict = verify_now(current)
                    if verdict.get("ok"):
                        return FixResult(
                            ok=True,
                            raw_sass=current,
                            rounds=round_idx,
                            steps=steps,
                            initial_verdict=initial_verdict,
                            final_verdict=verdict,
                            detail=f"PASS after {round_idx} repair round(s) ({len(steps)} step(s)).",
                        )
                    continue

            # 4. Surgical 128-bit word-level repairs (V3_RET_WAIT_MASK, V4_OPEX_STALL_YIELD, V4_*_FLOOR)
            buf = bytearray(current)
            need_stallfix_fallback = False

            for err in errors:
                rule = str(err.get("rule", ""))
                idx = int(err.get("insn_idx", 0))
                pc = str(err.get("pc", f"0x{idx * 16:x}"))
                detail_str = str(err.get("detail", ""))

                if not (0 <= idx < n_insns):
                    continue

                if rule == "V3_RET_WAIT_MASK":
                    lo, hi = unpack_word_u64(buf, idx)
                    old_wait = (hi >> WAIT_MASK_SHIFT) & 0x3F
                    new_hi = hi | (WAIT_MASK_ALL << WAIT_MASK_SHIFT)
                    if new_hi != hi:
                        pack_word_u64(buf, idx, lo, new_hi)
                        mutated = True
                        steps.append(
                            FixStep(
                                round_idx=round_idx,
                                rule=rule,
                                insn_idx=idx,
                                pc=pc,
                                action=f"patched RET wait_mask 0x{old_wait:02x} -> 0x3f (word_hi |= 0x3F << 52)",
                            )
                        )

                elif rule == "V4_OPEX_STALL_YIELD":
                    lo, hi = unpack_word_u64(buf, idx)
                    ctrl = unpack_ctrl_hi(hi)
                    new_hi = hi & ~(1 << YIELD_SHIFT)
                    if new_hi != hi:
                        pack_word_u64(buf, idx, lo, new_hi)
                        mutated = True
                        steps.append(
                            FixStep(
                                round_idx=round_idx,
                                rule=rule,
                                insn_idx=idx,
                                pc=pc,
                                action=(
                                    f"cleared OPEX yield_flag on stall={ctrl.stall} >= 12 "
                                    f"(word_hi &= ~(1 << 45))"
                                ),
                            )
                        )

                elif rule in _STALL_FLOOR_RULES:
                    # Case A: A88 intermediate guard-hold Y=1 at stall 3..11
                    if "sets Y=1 at stall=" in detail_str:
                        lo, hi = unpack_word_u64(buf, idx)
                        ctrl = unpack_ctrl_hi(hi)
                        new_hi = hi & ~(1 << YIELD_SHIFT)
                        if new_hi != hi:
                            pack_word_u64(buf, idx, lo, new_hi)
                            mutated = True
                            steps.append(
                                FixStep(
                                    round_idx=round_idx,
                                    rule=rule,
                                    insn_idx=idx,
                                    pc=pc,
                                    action=(
                                        f"cleared A88 guard-hold yield_flag on stall={ctrl.stall} "
                                        f"(word_hi &= ~(1 << 45))"
                                    ),
                                )
                            )
                        continue

                    # Case B: Producer/path stall under silicon floor (`have < need`)
                    prod_idx, cons_idx, have, need = _parse_floor_finding(
                        err, n_insns, self._dep_table
                    )
                    deficit = max(1, need - have)
                    is_guarded_atomic = rule == "V4_GUARDED_ATOMIC_FLOOR"

                    # Distribute stall raise starting at producer, then intervening words
                    span_indices = (
                        list(range(prod_idx, cons_idx))
                        if prod_idx < cons_idx
                        else [prod_idx]
                    )
                    for k in span_indices:
                        if deficit <= 0:
                            break
                        lo, hi = unpack_word_u64(buf, k)
                        ctrl = unpack_ctrl_hi(hi)
                        cur_eff = max(1, ctrl.stall)
                        # Account for Y=1 -> Y=0 clearing when crossing threshold
                        target_stall = min(15, cur_eff + deficit)
                        new_yield = ctrl.yield_flag
                        if target_stall >= 12 or (is_guarded_atomic and target_stall >= 3):
                            new_yield = False
                        new_ctrl = replace(ctrl, stall=target_stall, yield_flag=new_yield)
                        new_hi = pack_ctrl_hi(hi, new_ctrl)
                        if new_hi != hi:
                            pack_word_u64(buf, k, lo, new_hi)
                            mutated = True
                            gain = max(0, target_stall - cur_eff)
                            deficit = max(0, deficit - gain)
                            y_note = ", cleared Y=0" if (ctrl.yield_flag and not new_yield) else ""
                            steps.append(
                                FixStep(
                                    round_idx=round_idx,
                                    rule=rule,
                                    insn_idx=k,
                                    pc=f"0x{k * 16:x}",
                                    action=(
                                        f"raised stall S{ctrl.stall:02d} -> S{target_stall:02d}{y_note} "
                                        f"(floor have={have} < need={need} for consumer @ 0x{cons_idx * 16:x})"
                                    ),
                                )
                            )

                    if deficit > 0:
                        need_stallfix_fallback = True

            if mutated:
                current = bytes(buf)
            elif need_stallfix_fallback:
                sf = self._try_cubit_stallfix(
                    current,
                    max_regs=max_regs,
                    require_ret_drain_all=require_ret_drain_all,
                )
                if sf is None:
                    sf = self._run_cubit_reschedule(
                        current,
                        max_regs=max_regs,
                        require_ret_drain_all=require_ret_drain_all,
                    )
                if sf is not None:
                    current, action_desc = sf
                    steps.append(
                        FixStep(
                            round_idx=round_idx,
                            rule="V4_SILICON_STALL_FLOOR",
                            insn_idx=0,
                            pc="0x0",
                            action=action_desc,
                        )
                    )
                    mutated = True

            if not mutated:
                remaining = "; ".join(
                    f"{e.get('rule')} @ {e.get('pc')}" for e in errors[:4]
                )
                return FixResult(
                    ok=False,
                    raw_sass=current,
                    rounds=round_idx,
                    steps=steps,
                    initial_verdict=initial_verdict,
                    final_verdict=verdict,
                    detail=f"Repair stopped with no further applicable fix after round {round_idx}: {remaining}",
                )

            verdict = verify_now(current)
            if verdict.get("ok"):
                return FixResult(
                    ok=True,
                    raw_sass=current,
                    rounds=round_idx,
                    steps=steps,
                    initial_verdict=initial_verdict,
                    final_verdict=verdict,
                    detail=f"PASS after {round_idx} repair round(s) ({len(steps)} step(s)).",
                )

        # Max rounds exhausted
        rem_errors = verdict.get("errors", [])
        summary = "; ".join(f"{e.get('rule')} @ {e.get('pc')}" for e in rem_errors[:4])
        return FixResult(
            ok=False,
            raw_sass=current,
            rounds=self.max_rounds,
            steps=steps,
            initial_verdict=initial_verdict,
            final_verdict=verdict,
            detail=(
                f"Exhausted max_rounds={self.max_rounds} with "
                f"{len(rem_errors)} remaining error(s): {summary}"
            ),
        )


__all__ = [
    "FAIL_CLOSED_EXACT_RULES",
    "FixResult",
    "FixStep",
    "NvlopFixer",
    "is_fail_closed_rule",
]
