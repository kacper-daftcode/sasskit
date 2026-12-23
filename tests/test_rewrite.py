"""End-to-end tests for Milestone M3 rewrite passes and fail-closed RewritePipeline.

Every pass is verified with the live `cubit` PyO3 v2 engine:
- `cubit.encode`
- `cubit.asm_standalone` (and `cubit.asm_template` with `allow_regcount_change`)
- `cubit.legality_report(flow=True)` & `cubit.legality_diff`
- `sasskit.audit.AuditEngine` confirming target silicon-law findings drop to 0
"""

from __future__ import annotations

import re

import pytest

from sasskit.audit.engine import AuditEngine, AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR, parse_frozen_sass
from sasskit.rewrite import (
    PASS_REGISTRY,
    RewritePipeline,
    RewriteResult,
    Site,
    get_pass,
)


def _live_bridge() -> CubitBridge:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    return bridge


def _assert_legality_clean(bridge: CubitBridge, sass_text: str, arch: str) -> dict:
    """Assert candidate SASS assembles and has zero dep/sb/flow/reuse violations."""
    cubin, asm_rep = bridge.asm_standalone(sass_text, arch=arch)
    assert len(cubin) > 0
    assert asm_rep["kernels"]
    legs = bridge.legality_report(sass_text, flow=True, arch=arch)
    assert len(legs) == 1
    leg = legs[0]
    assert leg["dep"]["findings"] == [], f"Unexpected dep findings: {leg['dep']['findings']}"
    assert leg["scoreboard"]["findings"] == [], f"Unexpected sb findings: {leg['scoreboard']['findings']}"
    assert leg["flow"]["findings"] == [], f"Unexpected flow findings: {leg['flow']['findings']}"
    assert leg["reuse"]["findings"] == [], f"Unexpected reuse findings: {leg['reuse']['findings']}"
    assert leg["reuse"]["flags_rewritten"] == 0
    assert leg["reuse"]["without_yield"] == 0
    return leg


# ---------------------------------------------------------------------------
# 1. Registry & Parameterized Pass Spec Resolution
# ---------------------------------------------------------------------------


def test_pass_registry_and_spec_parsing() -> None:
    bridge = _live_bridge()
    specs = [
        ("reuse-inject", "reuse-inject"),
        ("ws-yield-polarize", "ws-yield-polarize"),
        ("sm120-shfl-ffma-y0", "sm120-shfl-ffma-y0"),
        ("sm120-shfl-ffma-y0:s2", "sm120-shfl-ffma-y0"),
        ("l2-policy:evict-first", "l2-policy"),
        ("l2-policy:evict-normal", "l2-policy"),
        ("l2-policy:evict-last", "l2-policy"),
        ("l2-policy:evict-unchanged", "l2-policy"),
        ("l2-policy:fix-enl2", "l2-policy"),
        ("rewrite:l2-policy --fix-enl2", "l2-policy"),
        ("rewrite:l2-policy --evict-first", "l2-policy"),
        ("rewrite:l2-policy --evict-normal", "l2-policy"),
        ("rewrite:l2-policy --evict-last", "l2-policy"),
        ("sm120-port-balance", "sm120-port-balance"),
        ("b300-ffma2-ur", "b300-ffma2-ur"),
        ("b300-credux", "b300-credux"),
        ("reg-rescue", "reg-rescue"),
        ("coexec-polite", "coexec-polite"),
    ]
    for spec, expected_name in specs:
        p = get_pass(spec, bridge=bridge)
        assert p.name == expected_name
    assert "l2-policy" in PASS_REGISTRY
    assert "sm120-shfl-ffma-y0" in PASS_REGISTRY
    assert get_pass("l2-policy:fix-enl2").mode == "fix-enl2"  # type: ignore[attr-defined]
    assert get_pass("l2-policy:evict-first").mode == "evict-first"  # type: ignore[attr-defined]
    assert get_pass("l2-policy:evict-normal").desc_val == 0x16F00000  # type: ignore[attr-defined]
    assert get_pass("l2-policy:evict-last").desc_val == 0x14F00000  # type: ignore[attr-defined]
    assert get_pass("sm120-shfl-ffma-y0:s2").set_stall_2 is True  # type: ignore[attr-defined]

    with pytest.raises(KeyError):
        get_pass("nonexistent-pass")


# ---------------------------------------------------------------------------
# 2. RewritePipeline Atomic Rollback (Gate 0, Gate 1 RAW/stall, OPEX, REUSE)
# ---------------------------------------------------------------------------


class _FaultyStallFloorPass:
    """Synthetic buggy pass that lowers a RAW stall floor S06 -> S01."""

    name = "faulty-stall-floor"
    supported_archs = frozenset({"sm_120", "sm_103a"})

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        return [Site(insn_idx=0, end_idx=1, detail="break MOV->IADD3 stall floor")]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        broken = kernel.raw_text.replace("[B------:R-:W-:Y:S06] MOV R4, 0x1 ;", "[B------:R-:W-:Y:S01] MOV R4, 0x1 ;")
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=1,
            sites_applied=1,
            sass_text=broken,
            detail="Intentionally broke stall floor S06->S01",
        )


class _FaultyOpexPass:
    """Synthetic buggy pass that sets Y=1 on S13 (OPEX violation)."""

    name = "faulty-opex"
    supported_archs = frozenset({"sm_120", "sm_103a"})

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        return [Site(insn_idx=0, end_idx=1, detail="inject OPEX")]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        broken = kernel.raw_text.replace("[B------:R-:W-:-:S13]", "[B------:R-:W-:Y:S13]")
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=1,
            sites_applied=1,
            sass_text=broken,
            detail="Intentionally injected OPEX",
        )


class _FaultyEncodePass:
    """Synthetic buggy pass that emits an illegal un-encodable opcode."""

    name = "faulty-encode"
    supported_archs = frozenset({"sm_120", "sm_103a"})

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        return [Site(insn_idx=0, end_idx=1, detail="emit illegal opcode")]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        broken = kernel.raw_text.replace("MOV R4, 0x1 ;", "BOGUS_ILLEGAL_OP R4, 0x1 ;")
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=1,
            sites_applied=1,
            sass_text=broken,
            detail="Intentionally emitted invalid opcode",
        )


class _FaultyReuseSelfOverwritePass:
    """Synthetic buggy pass that injects .reuse on a self-overwritten register."""

    name = "faulty-reuse-flag"
    supported_archs = frozenset({"sm_120", "sm_103a"})

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        return [Site(insn_idx=2, end_idx=3, detail="inject illegal self-overwritten .reuse")]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        broken = kernel.raw_text.replace("FFMA R4, R4, R5, RZ ;", "FFMA R4, R4.reuse, R5, RZ ;")
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=1,
            sites_applied=1,
            sass_text=broken,
            detail="Intentionally broke REUSE FLAG invariant",
        )


def test_pipeline_atomic_rollback_on_stall_opex_encode_and_reuse() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    seed = """.entry rollback_k
    .regcount 32
    [B------:R-:W-:Y:S06] MOV R4, 0x1 ;
    [B------:R-:W-:Y:S06] IADD3 R5, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:Y:S06] FFMA R4, R4, R5, RZ ;
    [B------:R-:W-:Y:S06] FFMA R6, R4, R5, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R7, PT, PT, R4, R6, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R7, RZ, PT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, seed, "sm_120")

    res = pipe.run(
        seed,
        [
            _FaultyStallFloorPass(),
            _FaultyOpexPass(),
            _FaultyEncodePass(),
            _FaultyReuseSelfOverwritePass(),
        ],
        arch="sm_120",
    )

    assert res.final_sass == seed
    assert res.final_cubin is not None
    assert len(res.pass_results) == 4
    for r in res.pass_results:
        assert r.applied is False
        assert r.rolled_back is True
        assert r.rollback_reason
        assert r.sass_text == seed

    assert "Gate 1" in res.pass_results[0].rollback_reason
    assert "OPEX" in res.pass_results[1].rollback_reason
    assert "Gate 0" in res.pass_results[2].rollback_reason
    assert "REUSE FLAG" in res.pass_results[3].rollback_reason

    # Verify pipeline continues cleanly to a valid pass right AFTER a rolled-back pass!
    seed_then_good = """.entry rollback_then_good
    .regcount 32
    [B------:R-:W-:Y:S06] MOV R4, 0x1 ;
    [B------:R-:W-:Y:S06] IADD3 R5, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:Y:S06] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S06] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S06] FFMA R12, R4, R7, R12 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res2 = pipe.run(seed_then_good, [_FaultyStallFloorPass(), "reuse-inject"], arch="sm_120")
    assert res2.pass_results[0].rolled_back is True
    assert res2.pass_results[1].applied is True
    assert res2.pass_results[1].rolled_back is False
    assert "R4.reuse" in res2.final_sass
    _assert_legality_clean(bridge, res2.final_sass, "sm_120")


# ---------------------------------------------------------------------------
# 3. T10: reuse-inject (SM120 + SM103a)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_reuse_inject_dead_repair_opex_strip_and_injection(arch: str) -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = """.entry reuse_demo
    .regcount 32
    [B------:R-:W-:-:S06] FFMA R10, R4.reuse, R5, R10 ;
    [B------:R-:W-:Y:S06] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S06] FFMA R12, R4, R7, R12 ;
    [B------:R-:W-:Y:S06] FFMA R13, R4, R8, R13 ;
    [B------:R-:W-:-:S13] FFMA R14, R9.reuse, R8, R14 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["reuse-inject"], arch=arch)
    assert len(res.pass_results) == 1
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert res.final_cubin is not None

    k_out = parse_frozen_sass(res.final_sass, arch=arch)[0]
    # insn 0: dead .reuse with Y=0 & S06 -> Y=1 enabled!
    assert k_out.insns[0].ctrl is not None and k_out.insns[0].ctrl.yield_flag is True
    assert k_out.insns[0].has_reuse is True
    # insn 1, 2: missing .reuse on R4 -> injected with Y=1!
    assert "R4.reuse" in k_out.insns[1].operands
    assert "R4.reuse" in k_out.insns[2].operands
    # insn 4: dead .reuse with S13 -> stripped (Y stays 0 -> 0 OPEX!)
    assert k_out.insns[4].ctrl is not None and k_out.insns[4].ctrl.yield_flag is False
    assert k_out.insns[4].has_reuse is False

    leg = _assert_legality_clean(bridge, res.final_sass, arch)
    assert leg["reuse"]["clean"] >= 3


# ---------------------------------------------------------------------------
# 4. T10: ws-yield-polarize (SM120)
# ---------------------------------------------------------------------------


def test_ws_yield_polarize_sm120() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Warp-spec CTA: HMMA loop with Y=0 (stall=8 < 12, spaced by ALU so >=16 cy between HMMAs)
    # plus co-resident ALU loop with Y=1 and .reuse
    sass = """.entry ws_cta_opt
    .regcount 64
    [B------:R-:W-:-:S05] @P1 BRA L_alu ;
L_mma:
    [B------:R-:W-:-:S08] HMMA.16816.F32 R16, R4, R8, R16 ;
    [B------:R-:W-:-:S08] MOV R2, 0x1 ;
    [B------:R-:W-:-:S08] HMMA.16816.F32 R20, R4, R10, R20 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_mma ;
    [B------:R-:W-:-:S05] NOP ;
    [B------:R-:W-:-:S05] EXIT ;
L_alu:
    [B------:R-:W-:Y:S06] IADD3 R25, PT, PT, R24.reuse, 0x1, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R26, PT, PT, R24, 0x2, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R27, PT, PT, R25, 0x3, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R28, PT, PT, R26, 0x4, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R28, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_alu ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_120")

    res = pipe.run(sass, ["ws-yield-polarize"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert res.final_cubin is not None

    k_out = parse_frozen_sass(res.final_sass, arch="sm_120")[0]
    hmmas = [ins for ins in k_out.insns if ins.base_op == "HMMA"]
    assert len(hmmas) == 2
    assert all(ins.ctrl is not None and ins.ctrl.yield_flag is True for ins in hmmas)

    # Co-resident ALU loop instructions now have Y=0 and stripped .reuse
    alu_loop_insns = [ins for ins in k_out.insns if ins.base_op == "IADD3"]
    assert len(alu_loop_insns) == 4
    assert all(ins.ctrl is not None and ins.ctrl.yield_flag is False and not ins.has_reuse for ins in alu_loop_insns)

    _assert_legality_clean(bridge, res.final_sass, "sm_120")

    # Audit S120-004 now reports 0 findings!
    rep_after = AuditEngine(bridge=bridge, enabled_rules={"S120-004"}).audit_sass(res.final_sass, arch="sm_120")
    assert rep_after.findings == []


# ---------------------------------------------------------------------------
# 5. T11: l2-policy (fix-enl2 and evict-first) on SM120
# ---------------------------------------------------------------------------


def test_l2_policy_fix_enl2_sm120() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Case A: LDG.E.EF.128 & LDG.E.EF.64 (ptxas 13.3 bug, Note #014)
    sass_64_128 = """.entry gemv_enl2_fix
    .regcount 32
    [B------:R-:W0:Y:S04] LDG.E.EF.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S04] LDG.E.EF.64 R8, desc[UR4][R2.64+0x10] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass_64_128, "sm_120")
    rep_before = AuditEngine(bridge=bridge, enabled_rules={"S120-002"}).audit_sass(sass_64_128, arch="sm_120")
    assert len(rep_before.findings) == 1

    res = pipe.run(sass_64_128, ["l2-policy:fix-enl2"], arch="sm_120")
    assert res.pass_results[0].applied is True
    assert res.pass_results[0].rolled_back is False
    assert res.pass_results[0].sites_applied == 2
    _assert_legality_clean(bridge, res.final_sass, "sm_120")

    rep_after = AuditEngine(bridge=bridge, enabled_rules={"S120-002"}).audit_sass(res.final_sass, arch="sm_120")
    assert rep_after.findings == []

    # Case B: 256-bit LDG.E.EF.EFL2.256 -> LDG.E.EF.ENL2.256 (direct .ENL2 in sm120 table)
    sass_256 = """.entry gemv_256_enl2
    .regcount 32
    [B------:R-:W0:Y:S02] LDG.E.EF.EFL2.256 R4, R8, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    res256 = pipe.run(sass_256, ["l2-policy:fix-enl2"], arch="sm_120")
    assert res256.pass_results[0].applied is True
    assert res256.pass_results[0].rolled_back is False
    assert "LDG.E.EF.ENL2.256" in res256.final_sass
    _assert_legality_clean(bridge, res256.final_sass, "sm_120")


def test_l2_policy_evict_first_sm120() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Note UR4 (desc) and UR6 (already in use!) -> pass MUST allocate UR8:UR9!
    sass = """.entry decode_stream
    .regcount 32
    [B------:R-:W-:Y:S06] UMOV UR6, 0x1 ;
L_w:
    [B------:R-:W0:Y:S04] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S04] LDG.E.128 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W0:Y:S04] LDGSTS.E.BYPASS.128 [R20], desc[UR4][R2.64+0x20], PT ;
    [B------:R-:W0:Y:S04] LDG.E.128 R12, desc[UR4][R2.64+0x30] ;
    [B0-----:R-:W-:Y:S06] IADD3 R2, PT, PT, R2, 0x40, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_w ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_120")
    rep_before = AuditEngine(bridge=bridge, enabled_rules={"S120-003"}).audit_sass(sass, arch="sm_120")
    assert len(rep_before.findings) == 1

    res = pipe.run(sass, ["l2-policy:evict-first"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert r.sites_applied == 4
    # Verified 64-bit little-endian Blackwell desc[URk] layout (Notes #008, #021):
    #   even UR8 (bits[31:0])  = URZ (0x00000000)
    #   odd  UR9 (bits[63:32]) = 0x12f00000 (L2::evict_first, bits[63:52] = 0x12f)
    assert "UMOV UR8, URZ ;" in res.final_sass
    assert "UMOV UR9, 0x12f00000 ;" in res.final_sass
    assert "UMOV UR8, 0x12f00000 ;" not in res.final_sass
    assert "desc[UR8]" in res.final_sass
    assert "desc[UR4]" not in res.final_sass
    # UMOV setup must appear BEFORE the loop label L_w:
    assert res.final_sass.index("UMOV UR8, URZ") < res.final_sass.index("L_w:")
    assert res.final_sass.index("UMOV UR9, 0x12f00000") < res.final_sass.index("L_w:")

    _assert_legality_clean(bridge, res.final_sass, "sm_120")
    rep_after = AuditEngine(bridge=bridge, enabled_rules={"S120-003"}).audit_sass(res.final_sass, arch="sm_120")
    assert rep_after.findings == []

    # Also verify evict-normal (0x16f00000) and evict-last (0x14f00000) modes emit exact HI/LO words
    res_en = pipe.run(sass, ["l2-policy:evict-normal"], arch="sm_120")
    assert res_en.pass_results[0].applied is True
    assert "UMOV UR8, URZ ;" in res_en.final_sass
    assert "UMOV UR9, 0x16f00000 ;" in res_en.final_sass
    _assert_legality_clean(bridge, res_en.final_sass, "sm_120")

    res_el = pipe.run(sass, ["l2-policy:evict-last"], arch="sm_120")
    assert res_el.pass_results[0].applied is True
    assert "UMOV UR8, URZ ;" in res_el.final_sass
    assert "UMOV UR9, 0x14f00000 ;" in res_el.final_sass
    _assert_legality_clean(bridge, res_el.final_sass, "sm_120")

    # Verify B300 l2-policy:evict-normal rescues bare LDG.E.LU.128 (Note #021, S103-009 1->0)
    b300_lu = """.entry b300_lu_rescue
    .regcount 32
    [B------:R-:W0:Y:S02] LDG.E.LU.128 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    eng_s103 = AuditEngine(bridge=bridge, enabled_rules={"S103-009"})
    assert len(eng_s103.audit_sass(b300_lu, arch="sm_103a").findings) == 1
    res_b300_en = pipe.run(b300_lu, ["l2-policy:evict-normal"], arch="sm_103a")
    assert res_b300_en.pass_results[0].applied is True
    assert res_b300_en.pass_results[0].rolled_back is False
    assert "UMOV UR6, URZ ;" in res_b300_en.final_sass
    assert "UMOV UR7, 0x16f00000 ;" in res_b300_en.final_sass
    _assert_legality_clean(bridge, res_b300_en.final_sass, "sm_103a")
    assert eng_s103.audit_sass(res_b300_en.final_sass, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# 6. T12: sm120-port-balance (LOP3->SGXT.U32 + PRMT+HADD2->HADD2.H1H1A)
# ---------------------------------------------------------------------------


def test_sm120_port_balance_sgxt_and_hadd2_h1h1a() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Port-B heavy loop: 5 Port-B ops out of 10 = 50% > 33%
    sass = """.entry port_b_heavy
    .regcount 32
L_loop:
    [B------:R-:W-:Y:S06] LOP3.LUT R4, R10, 0xff, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S06] LOP3.LUT R5, R11, 0xffff, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S06] PRMT R6, R12, 0x5432, RZ ;
    [B------:R-:W-:Y:S06] HADD2 R7, R12, R6 ;
    [B------:R-:W-:Y:S06] LOP3.LUT R8, R14, R15, RZ, 0x96, !PT ;
    [B------:R-:W-:Y:S06] LOP3.LUT R9, R18, 0x1f, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S06] IADD3 R20, PT, PT, R4, R5, R7 ;
    [B------:R-:W-:Y:S06] IADD3 R21, PT, PT, R8, R9, R20 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R21, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_120")

    res = pipe.run(sass, ["sm120-port-balance"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert r.sites_applied == 4  # 3 LOP3->SGXT.U32 + 1 PRMT+HADD2->HADD2.H1H1A

    assert "SGXT.U32 R4, R10, 0x8 ;" in res.final_sass
    assert "SGXT.U32 R5, R11, 0x10 ;" in res.final_sass
    assert "SGXT.U32 R9, R18, 0x5 ;" in res.final_sass
    assert "HADD2.H1H1A R7, R12, R12 ;" in res.final_sass
    assert "PRMT R6, R12, 0x5432, RZ" not in res.final_sass
    # Non-mask XOR LOP3 (0x96) must remain intact
    assert "LOP3.LUT R8, R14, R15, RZ, 0x96, !PT ;" in res.final_sass

    _assert_legality_clean(bridge, res.final_sass, "sm_120")


# ---------------------------------------------------------------------------
# 7. T12: b300-ffma2-ur (R2UR preheader hoist -> FFMA2_R_R_UR_R)
# ---------------------------------------------------------------------------


def test_b300_ffma2_ur_hoist_sm103a() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = """.entry ffma2_loop_k
    .regcount 32
    [B------:R-:W-:Y:S05] MOV R8, 0x3f800000 ;
    [B------:R-:W-:Y:S05] MOV R9, 0x3f800000 ;
L_k:
    [B------:R-:W0:Y:S02] LDG.E.64 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S05] FFMA2 R16, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S05] FFMA2 R18, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R18.F32x2.HI_LO ;
    [B------:R-:W-:Y:S05] IADD3 R2, PT, PT, R2, 0x8, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_103a")

    res = pipe.run(sass, ["b300-ffma2-ur"], arch="sm_103a")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert r.sites_applied == 2

    # Free even UR pair (UR6:UR7 since UR4:UR5 used by desc[UR4])
    assert "R2UR UR6, R8 ;" in res.final_sass
    assert "R2UR UR7, R9 ;" in res.final_sass
    # R2UR hoisted into preheader strictly BEFORE L_k:
    assert res.final_sass.index("R2UR UR6, R8 ;") < res.final_sass.index("L_k:")
    assert "FFMA2 R16, R4, UR6, R16 ;" in res.final_sass
    assert "FFMA2 R18, R4, UR6, R18 ;" in res.final_sass

    _assert_legality_clean(bridge, res.final_sass, "sm_103a")


# ---------------------------------------------------------------------------
# 8. T12: b300-credux (5-stage SHFL.BFLY + FMNMX -> CREDUX.{MAX,MIN}.F32 + MOV)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmnmx_pred", "expected_credux"),
    [("!PT", "CREDUX.MAX.F32"), ("PT", "CREDUX.MIN.F32")],
)
def test_b300_credux_collapse_max_and_min(fmnmx_pred: str, expected_credux: str) -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = f""".entry warp_red_k
    .regcount 32
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x10, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, {fmnmx_pred} ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x8, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, {fmnmx_pred} ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x4, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, {fmnmx_pred} ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x2, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, {fmnmx_pred} ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
    [B0-----:R-:W-:Y:S06] FMNMX R4, R4, R5, {fmnmx_pred} ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["b300-credux"], arch="sm_103a")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert r.sites_applied == 1

    assert f"{expected_credux} UR4, R4 ;" in res.final_sass
    assert "MOV R4, UR4 ;" in res.final_sass
    assert "SHFL.BFLY" not in res.final_sass
    assert "FMNMX" not in res.final_sass

    k_out = parse_frozen_sass(res.final_sass, arch="sm_103a")[0]
    assert len(k_out.insns) == 3  # CREDUX + MOV + EXIT

    _assert_legality_clean(bridge, res.final_sass, "sm_103a")

    rep_after = AuditEngine(bridge=bridge, enabled_rules={"S103-005"}).audit_sass(res.final_sass, arch="sm_103a")
    assert rep_after.findings == []


# ---------------------------------------------------------------------------
# 9. T13: reg-rescue (Step A ra_full, Step B remat + ra_full, honest refusal)
# ---------------------------------------------------------------------------


def test_reg_rescue_step_a_and_template_allow_regcount_change() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = """.entry reg_sparse_k
    .regcount 64
    [B------:R-:W-:Y:S06] MOV R20, 0x1 ;
    [B------:R-:W-:Y:S06] MOV R40, 0x2 ;
    [B------:R-:W-:Y:S06] IADD3 R50, PT, PT, R20, R40, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    orig_cubin, _ = bridge.asm_standalone(sass, arch="sm_120")

    # Standalone run
    res = pipe.run(sass, ["reg-rescue"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert ".regcount 8" in res.final_sass
    assert "LDL" not in res.final_sass and "STL" not in res.final_sass
    _assert_legality_clean(bridge, res.final_sass, "sm_120")

    # Template run (exercises allow_regcount_change=True strictly for reg-rescue!)
    res_tmpl = pipe.run(sass, ["reg-rescue"], arch="sm_120", template_bytes=orig_cubin)
    assert res_tmpl.pass_results[0].applied is True
    assert res_tmpl.pass_results[0].rolled_back is False
    assert res_tmpl.final_cubin is not None


def test_reg_rescue_step_b_rematerialization_drops_granule() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # 7 registers simultaneously live (watermark=7, +2 SM120 BUG-040 shadow regs = 9 -> granule 16!).
    # R10 is a cheap constant defined early and only used at the very end after R0..R5 are reduced.
    # Step A alone sees watermark=7 (+2 shadow -> granule 16).
    # Step B sinks `MOV R10, 0x42 ;` right before its single use -> watermark drops to 6 (+2 shadow = 8 -> granule 8!).
    sass = """.entry reg_remat_k
    .regcount 16
    [B------:R-:W-:Y:S06] MOV R10, 0x42 ;
    [B------:R-:W-:Y:S06] MOV R0, 0x1 ;
    [B------:R-:W-:Y:S06] MOV R1, 0x2 ;
    [B------:R-:W-:Y:S06] MOV R2, 0x3 ;
    [B------:R-:W-:Y:S06] MOV R3, 0x4 ;
    [B------:R-:W-:Y:S06] MOV R4, 0x5 ;
    [B------:R-:W-:Y:S06] MOV R5, 0x6 ;
    [B------:R-:W-:Y:S06] IADD3 R0, PT, PT, R0, R1, R2 ;
    [B------:R-:W-:Y:S06] IADD3 R3, PT, PT, R3, R4, R5 ;
    [B------:R-:W-:Y:S06] IADD3 R0, PT, PT, R0, R3, R10 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_120")

    # Confirm Step A alone truly hits watermark == 7 (+2 shadow = 9 -> still granule 16 without Step B!)
    _ra_out, ra_reps = bridge.ra_full(sass, arch="sm_120", target="sm120")
    assert ra_reps[0]["full"]["r_watermark"] == 7

    res = pipe.run(sass, ["reg-rescue"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert "Step B" in r.detail
    assert ".regcount 8" in res.final_sass
    assert ".reg R0-R5" in res.final_sass
    assert "LDL" not in res.final_sass and "STL" not in res.final_sass
    _assert_legality_clean(bridge, res.final_sass, "sm_120")


def test_reg_rescue_refuses_shadow_violation_and_opaque_raw() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # 8 non-rematerializable regs simultaneously live -> watermark=8; with +2 SM120 BUG-040 shadow regs (8+2=10),
    # cannot legally fit in granule 8 -> must honestly refuse!
    shadow_bound = """.entry reg_shadow_k
    .regcount 16
    [B------:R-:W0:Y:S06] S2R R0, SR_TID.X ;
    [B0-----:R-:W-:Y:S06] IADD3 R1, PT, PT, R0, 0x1, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R0, 0x2, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R3, PT, PT, R0, 0x3, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R4, PT, PT, R0, 0x4, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R5, PT, PT, R0, 0x5, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R6, PT, PT, R0, 0x6, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R7, PT, PT, R0, 0x7, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R0, PT, PT, R0, R1, R2 ;
    [B------:R-:W-:Y:S06] IADD3 R3, PT, PT, R3, R4, R5 ;
    [B------:R-:W-:Y:S06] IADD3 R0, PT, PT, R0, R3, R6 ;
    [B------:R-:W-:Y:S06] IADD3 R0, PT, PT, R0, R7, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_shadow = pipe.run(shadow_bound, ["reg-rescue"], arch="sm_120")
    assert res_shadow.pass_results[0].applied is False
    assert res_shadow.pass_results[0].rolled_back is False

    # Opaque __raw__ words must also cause reg-rescue to refuse fail-closed
    raw_k = """.entry reg_raw_k
    .regcount 64
    [B------:R-:W-:Y:S06] MOV R20, 0x1 ;
    __raw__0x000fc8000006000b00000004040a7223 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_raw = pipe.run(raw_k, ["reg-rescue"], arch="sm_120")
    assert res_raw.pass_results[0].applied is False


def test_reg_rescue_honest_refusal_when_already_minimal() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    minimal = """.entry reg_minimal_k
    .regcount 8
    [B------:R-:W-:Y:S06] MOV R0, 0x1 ;
    [B------:R-:W-:Y:S06] MOV R1, 0x2 ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R0, R1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res = pipe.run(minimal, ["reg-rescue"], arch="sm_120")
    assert res.pass_results[0].applied is False
    assert res.pass_results[0].rolled_back is False
    assert res.final_sass == minimal


# ---------------------------------------------------------------------------
# 10. T13: coexec-polite (SM120 + SM103a)
# ---------------------------------------------------------------------------


def test_coexec_polite_sm120() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = """.entry zoneb_sm120
    .regcount 32
L_top:
    [B------:R-:W0:Y:S02] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S06] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S06] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S06] FFMA R12, R4, R7, R12 ;
    [B------:R-:W-:Y:S02] STG.E.128 desc[UR4][R2.64+0x10], R10 ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_120")

    res = pipe.run(sass, ["coexec-polite"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert "UMOV UR6, URZ ;" in res.final_sass
    assert "UMOV UR7, 0x12f00000 ;" in res.final_sass
    assert "desc[UR6]" in res.final_sass
    assert "STG.E.EF.128" in res.final_sass
    assert "R4.reuse" in res.final_sass

    leg = _assert_legality_clean(bridge, res.final_sass, "sm_120")
    assert leg["reuse"]["clean"] >= 2


def test_coexec_polite_sm103a() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = """.entry zoneb_b300
    .regcount 32
    [B------:R-:W-:Y:S05] MOV R8, 0x3f800000 ;
    [B------:R-:W-:Y:S05] MOV R9, 0x3f800000 ;
L_top:
    [B------:R-:W0:Y:S02] LDG.E.64 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S05] FFMA2 R16, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S05] FFMA R20, R10, R11, R20 ;
    [B------:R-:W-:Y:S05] FFMA R21, R10, R12, R21 ;
    [B------:R-:W-:Y:S02] STG.E.128 desc[UR4][R2.64+0x10], R16 ;
    [B------:R-:W-:Y:S05] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_103a")

    res = pipe.run(sass, ["coexec-polite"], arch="sm_103a")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert "R2UR UR6, R8 ;" in res.final_sass
    assert "FFMA2 R16, R4, UR6, R16 ;" in res.final_sass
    assert "STG.E.NA.128" in res.final_sass
    assert "R10.reuse" in res.final_sass

    leg = _assert_legality_clean(bridge, res.final_sass, "sm_103a")
    assert leg["reuse"]["clean"] >= 1


# ---------------------------------------------------------------------------
# 11. Edge Cases: Unsupported Arch Skip, Negative Guards, SM103a reg-rescue, Multi-Pass
# ---------------------------------------------------------------------------


def test_unsupported_arch_skips_cleanly_and_negative_guards() -> None:
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # 1. Unsupported arch skips cleanly without modifying SASS
    sm120_k = """.entry skip_test
    .regcount 32
    [B------:R-:W-:Y:S06] MOV R4, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_skip = pipe.run(sm120_k, ["b300-credux", "b300-ffma2-ur"], arch="sm_120")
    assert res_skip.final_sass == sm120_k
    assert all(not r.applied and not r.rolled_back and "Skipped" in r.detail for r in res_skip.pass_results)

    # 2. b300-credux refuses when scratch register R5 is live after reduction
    live_scratch = """.entry red_live_scratch
    .regcount 32
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x10, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x8, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x4, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x2, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
    [B0-----:R-:W-:Y:S05] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W-:Y:S05] IADD3 R6, PT, PT, R4, R5, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_ls = pipe.run(live_scratch, ["b300-credux"], arch="sm_103a")
    assert res_ls.pass_results[0].applied is False
    assert res_ls.final_sass == live_scratch

    # 3. sm120-port-balance refuses to fold PRMT+HADD2 when Rtmp (R6) is live after HADD2
    live_prmt_tmp = """.entry prmt_live_tmp
    .regcount 32
L_loop:
    [B------:R-:W-:Y:S06] PRMT R6, R12, 0x5432, RZ ;
    [B------:R-:W-:Y:S06] HADD2 R7, R12, R6 ;
    [B------:R-:W-:Y:S06] LOP3.LUT R8, R14, R15, RZ, 0x96, !PT ;
    [B------:R-:W-:Y:S06] LOP3.LUT R9, R16, R17, RZ, 0x96, !PT ;
    [B------:R-:W-:Y:S06] LOP3.LUT R10, R18, R19, RZ, 0x96, !PT ;
    [B------:R-:W-:Y:S06] IADD3 R20, PT, PT, R6, R7, R8 ;
    [B------:R-:W-:Y:S06] IADD3 R21, PT, PT, R9, R10, R20 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R21, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_pt = pipe.run(live_prmt_tmp, ["sm120-port-balance"], arch="sm_120")
    assert res_pt.pass_results[0].applied is False
    assert "PRMT R6, R12, 0x5432, RZ ;" in res_pt.final_sass

    # 4. reg-rescue on SM103a drops sparse regcount 64 -> 8 cleanly
    b300_sparse = """.entry b300_reg_sparse
    .regcount 64
    [B------:R-:W-:Y:S06] MOV R24, 0x1 ;
    [B------:R-:W-:Y:S06] MOV R44, 0x2 ;
    [B------:R-:W-:Y:S06] IADD3 R54, PT, PT, R24, R44, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_b300_ra = pipe.run(b300_sparse, ["reg-rescue"], arch="sm_103a")
    assert res_b300_ra.pass_results[0].applied is True
    assert res_b300_ra.pass_results[0].rolled_back is False
    assert ".regcount 8" in res_b300_ra.final_sass
    _assert_legality_clean(bridge, res_b300_ra.final_sass, "sm_103a")

    # 5. Multi-pass composition: SM120 l2-policy:evict-first -> reuse-inject -> reg-rescue
    multi_sm120 = """.entry multi_compose
    .regcount 64
    [B------:R-:W1:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W2:Y:S02] LDC.64 R16, c[0x0][0x380] ;
    [B------:R-:W-:Y:S01] MOV R30, RZ ;
    [B------:R-:W-:Y:S01] MOV R31, RZ ;
L_top:
    [B-12---:R-:W0:Y:S04] LDG.E.128 R20, desc[UR4][R16.64] ;
    [B0-----:R-:W-:Y:S06] FFMA R30, R20, R21, R30 ;
    [B------:R-:W-:Y:S06] FFMA R31, R20, R22, R31 ;
    [B------:R-:W-:Y:S06] IADD3 R16, PT, PT, R16, 0x10, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R16, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_multi = pipe.run(
        multi_sm120,
        ["l2-policy:evict-first", "reuse-inject", "reg-rescue"],
        arch="sm_120",
    )
    assert all(r.applied and not r.rolled_back for r in res_multi.pass_results)
    # Before reg-rescue, l2-policy allocated UR6:UR7 (UR6=URZ, UR7=0x12f00000)
    assert "UMOV UR6, URZ ;" in res_multi.pass_results[0].sass_text
    assert "UMOV UR7, 0x12f00000 ;" in res_multi.pass_results[0].sass_text
    # After reg-rescue compacts URs with SM120 pair alignment, little-endian HI/LO pair order stays preserved!
    assert re.search(r"UMOV UR(\d+), URZ ;\s*\[[^\]]+\]\s*UMOV UR(\d+), 0x12f00000 ;", res_multi.final_sass) is not None
    m_ur = re.search(r"UMOV UR(\d+), URZ ;\s*\[[^\]]+\]\s*UMOV UR(\d+), 0x12f00000 ;", res_multi.final_sass)
    assert m_ur is not None and int(m_ur.group(1)) % 2 == 0 and int(m_ur.group(2)) == int(m_ur.group(1)) + 1
    assert ".reuse" in res_multi.final_sass
    assert ".regcount 64" not in res_multi.final_sass
    _assert_legality_clean(bridge, res_multi.final_sass, "sm_120")
    assert AuditEngine(bridge=bridge, enabled_rules={"S120-003"}).audit_sass(res_multi.final_sass, arch="sm_120").findings == []

    # 6. Fail-closed SM120 reg-rescue: never falls back to target-neutral RA on CALL/RET kernels
    call_sm120 = """.entry call_guard_test
    .regcount 72
    [B------:R-:W-:Y:S01] MOV R26, 0x1 ;
    [B------:R-:W-:Y:S01] MOV R27, RZ ;
    [B------:R-:W-:Y:S07] MOV R52, 0x50 ;
    [B------:R-:W-:Y:S05] CALL.REL.NOINC L_sub ;
    [B------:R-:W-:Y:S02] IADD.64 R2, R26, R56 ;
    [B------:R-:W-:-:S05] EXIT ;
L_sub:
    [B------:R-:W-:Y:S01] MOV R56, 0x2 ;
    [B------:R-:W-:Y:S01] MOV R57, RZ ;
    [B------:R-:W-:Y:S06] RET.REL.NODEC R52 0x0 ;
.endentry
"""
    res_call = pipe.run(call_sm120, ["reg-rescue"], arch="sm_120")
    assert res_call.pass_results[0].applied is False
    assert res_call.final_sass == call_sm120


# ---------------------------------------------------------------------------
# 12. RD6 Note #023: sm120-shfl-ffma-y0 (1-bit hi[45]: 1->0 on vector FFMA)
# ---------------------------------------------------------------------------


def test_sm120_shfl_ffma_y0_exact_bit45_flip_and_s2_mode() -> None:
    import struct

    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Split-warp SM120 SHFL || FFMA kernel: 4 vector FFMA ops in L_ffma with Y=1 (hi[45]=1)
    # including one with .reuse (must be stripped cleanly for Gate 1 without_yield == 0),
    # and co-resident SHFL.BFLY loop in L_shfl.
    sass = """.entry split_shfl_ffma_k
    .regcount 32
    [B------:R-:W-:-:S05] @P1 BRA L_shfl ;
L_ffma:
    [B------:R-:W-:Y:S01] FFMA R10, R4.reuse, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] FFMA R12, R7, R8, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R7, R9, R13 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_ffma ;
    [B------:R-:W-:-:S05] EXIT ;
L_shfl:
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R21, R20, 0x10, 0x1f ;
    [B0-----:R-:W-:-:S13] ISETP.NE.AND P2, PT, R21, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_shfl ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    seed_cubin, _ = bridge.asm_standalone(sass, arch="sm_120")
    _assert_legality_clean(bridge, sass, "sm_120")

    rep_before = AuditEngine(bridge=bridge, enabled_rules={"S120-006"}).audit_sass(sass, arch="sm_120")
    assert len(rep_before.findings) == 1

    # 1. Default mode (s1): exact 1-bit hi[45] 1->0 flip preserving S01!
    res = pipe.run(sass, ["sm120-shfl-ffma-y0"], arch="sm_120")
    r = res.pass_results[0]
    assert r.applied is True
    assert r.rolled_back is False
    assert r.sites_applied == 4
    assert res.final_cubin is not None

    k_out = parse_frozen_sass(res.final_sass, arch="sm_120")[0]
    ffmas = [ins for ins in k_out.insns if ins.base_op == "FFMA"]
    assert len(ffmas) == 4
    assert all(
        ins.ctrl is not None and ins.ctrl.yield_flag is False and ins.ctrl.stall == 1 and not ins.has_reuse
        for ins in ffmas
    )

    # Verify exact hardware hi[45] bit flip on assembled ELF64 cubin words for non-reuse FFMA R12, R7, R8, R12!
    lo_r12, _ = bridge.encode("FFMA R12, R7, R8, R12", arch="sm_120")
    needle = struct.pack("<Q", lo_r12)
    pos_before = seed_cubin.find(needle)
    pos_after = res.final_cubin.find(needle)
    assert pos_before >= 0 and pos_after >= 0
    _lo_b, hi_before = struct.unpack_from("<QQ", seed_cubin, pos_before)
    _lo_a, hi_after = struct.unpack_from("<QQ", res.final_cubin, pos_after)
    assert ((hi_before >> 45) & 1) == 1
    assert ((hi_after >> 45) & 1) == 0
    assert (hi_before ^ hi_after) == (1 << 45), "Must flip strictly bit 45 (hi[45]: 1->0)!"

    _assert_legality_clean(bridge, res.final_sass, "sm_120")
    rep_after = AuditEngine(bridge=bridge, enabled_rules={"S120-006"}).audit_sass(res.final_sass, arch="sm_120")
    assert rep_after.findings == []

    # 2. s2 mode (yield=0, stall=2 -> eta=1.92, -47.8% wall time)
    res_s2 = pipe.run(sass, ["sm120-shfl-ffma-y0:s2"], arch="sm_120")
    assert res_s2.pass_results[0].applied is True
    assert res_s2.pass_results[0].rolled_back is False
    k_s2 = parse_frozen_sass(res_s2.final_sass, arch="sm_120")[0]
    ffmas_s2 = [ins for ins in k_s2.insns if ins.base_op == "FFMA"]
    assert all(ins.ctrl is not None and ins.ctrl.yield_flag is False and ins.ctrl.stall == 2 for ins in ffmas_s2)
    _assert_legality_clean(bridge, res_s2.final_sass, "sm_120")

    # 3. Safety boundary: must SKIP cleanly on B300 (sm_103a) — never touch B300 FFMA2!
    res_b300 = pipe.run(sass, ["sm120-shfl-ffma-y0"], arch="sm_103a")
    assert res_b300.pass_results[0].applied is False
    assert "Skipped" in res_b300.pass_results[0].detail


def test_l2_policy_nop_scavenging_and_template_relocation() -> None:
    """P0a + P0b: l2-policy:evict-first scavenges leading NOPs with 0 offset shift when present,
    and cleanly relocates .nv.info offsets on template cubins when insertion is needed.
    """
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Case 1: 2 safe leading NOPs -> in-place NOP scavenging (exact same instruction count, 0 shift!)
    sass_nops = """
.entry l2_scav_k
    .reg R0-R15
    .regcount 32
    .param u64 p0 offset=0x0 space=4
    [B------:R-:W-:Y:S01] NOP ;
    [B------:R-:W-:Y:S01] NOP ;
    [B------:R-:W0:Y:S01] LDC.64 R2, c[0x0][0x380] ;
    [B------:R-:W1:Y:S01] LDCU.64 UR4, c[0x0][0x358] ;
    [B01----:R-:W2:Y:S04] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B--2---:R-:W-:Y:S05] EXIT ;
.endentry
"""
    tmpl_nops, _ = bridge.asm_standalone(sass_nops, arch="sm_120")
    res_scav = pipe.run(
        sass_nops,
        ["l2-policy:evict-first"],
        arch="sm_120",
        template_bytes=tmpl_nops,
        relocate_metadata=False,
    )
    assert res_scav.pass_results[0].applied is True
    assert "in-place NOP scavenging" in res_scav.pass_results[0].detail
    assert res_scav.final_cubin is not None
    assert len(parse_frozen_sass(res_scav.final_sass, arch="sm_120")[0].insns) == len(
        parse_frozen_sass(sass_nops, arch="sm_120")[0].insns
    )

    # Case 2: No leading NOPs -> prologue insertion + fail-closed .nv.info relocation against template cubin!
    sass_tight = """
.entry l2_reloc_k
    .reg R0-R15
    .regcount 32
    .param u64 p0 offset=0x0 space=4
    [B------:R-:W0:Y:S01] LDC.64 R2, c[0x0][0x380] ;
    [B------:R-:W1:Y:S01] LDCU.64 UR4, c[0x0][0x358] ;
    [B01----:R-:W2:Y:S04] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B--2---:R-:W-:Y:S05] EXIT ;
.endentry
"""
    tmpl_tight, _ = bridge.asm_standalone(sass_tight, arch="sm_120")
    res_reloc = pipe.run(
        sass_tight,
        ["l2-policy:evict-first"],
        arch="sm_120",
        template_bytes=tmpl_tight,
        relocate_metadata=True,
    )
    assert res_reloc.pass_results[0].applied is True
    assert res_reloc.pass_results[0].rolled_back is False
    assert res_reloc.final_cubin is not None
    assert "0x12f00000" in res_reloc.final_sass.lower()


def test_l2_policy_skips_el_and_tc_ldgsts_and_portfolio_reserves_async_depbar_sb0() -> None:
    """Silicon-proven SM120 safety guards:
    1. l2-policy:evict-first must never overwrite explicit .EL (evict-last) cache-pinned loads.
    2. l2-policy:evict-first must never retarget TC-tiled LDGSTS (destroys inter-CTA L2 reuse).
    3. Stage 1 portfolio safely reschedules LDGSTS + LDGDEPBAR + DEPBAR.LE SB0 async pipelines
       with hardware SB0 reserved exclusively for LDGDEPBAR (0 non-group SB0 aliasing).
    """
    from sasskit.certify.funnel import CertificationFunnel
    from sasskit.tune.portfolio import PortfolioEntry, run_portfolio_search

    bridge = CubitBridge()
    pipe = RewritePipeline(bridge=bridge)

    sass_el = """
.entry el_pin_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W0:Y:S04] LDG.E.EL.128 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res_el = pipe.run(sass_el, ["l2-policy:evict-first"], arch="sm_120", verify=False)
    assert res_el.pass_results[0].applied is False

    sass_tc_ldgsts = """
.entry tc_async_k
    .reg R0-R31
    .regcount 40
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R4], desc[UR4][R6.64], P0 ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x0 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R8, R12, R16, R8 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res_tc = pipe.run(sass_tc_ldgsts, ["l2-policy:evict-first"], arch="sm_120", verify=False)
    assert res_tc.pass_results[0].applied is False

    if not bridge.has_v2_api:
        return

    sass_async_sb0 = """
.entry async_sb0_k
    .reg R0-R31
    .regcount 40
    [B------:R-:W1:Y:S04] LDG.E.128 R8, desc[UR4][R2.64] ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R4], desc[UR4][R6.64], P0 ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x0 ;
    [B-1----:R-:W-:Y:S04] STG.E.128 desc[UR4][R12.64], R8 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    cub_tc, _ = bridge.asm_standalone(sass_async_sb0, arch="sm_120")
    funnel = CertificationFunnel(bridge, cub_tc, sass_async_sb0, "async_sb0_k", "sm_120")
    entry = PortfolioEntry(
        name="sm120_preset_v5",
        arch="sm_120",
        config={
            "sync_classes": True,
            "wait_policy": True,
            "sched2": True,
            "sched2_lat": "sm120",
            "sched2_memstall": "table",
            "sb_sm120": "v5",
            "sm120_preset": "1",
        },
    )
    cands = run_portfolio_search(
        funnel,
        sass_async_sb0,
        "sm_120",
        entries=[entry],
        standalone=True,
        max_workers=1,
    )
    assert len(cands) == 1
    frozen = cands[0].frozen_sass or ""
    for line in frozen.splitlines():
        if "LDGDEPBAR" in line:
            assert ":W0:" in line, f"LDGDEPBAR lost :W0: {line}"
        elif "DEPBAR" not in line:
            assert ":W0:" not in line and ":R0:" not in line, f"SB0 aliased: {line}"


def test_evict_first_wide_and_cr19_udp_and_reverse_licm_and_mma_portfolio() -> None:
    """Verify P0/P1/P2 upgrades: evict-first-wide, cr19 21/21 UDP UR63, reverse-LICM RegRescue, and MMA spacing."""
    from sasskit.audit.engine import AuditContext
    from sasskit.audit.rules_common import rule_com_013_urf_128b_quad_conflict
    from sasskit.rewrite.l2_policy import L2PolicyPass
    from sasskit.rewrite.reg_rescue import _find_reverse_licm_candidates, _apply_reverse_licm_sinking
    from sasskit.tune.orchestrator import TuneConfig
    from sasskit.tune.portfolio import build_portfolio

    # 1. l2-policy:evict-first-wide targets LDG.E.128 while preserving 32-bit scalar LDG.E lookup tables in L2
    sass_mixed = """
.entry mixed_ldg_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W0:Y:S04] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W-:Y:S02] MOV R6, 0x10 ;
L_0:
    [B0-----:R-:W1:Y:S04] LDG.E R8, desc[UR4][R2.64] ;
    [B------:R-:W2:Y:S04] LDG.E.128 R12, desc[UR4][R4.64] ;
    [B------:R-:W-:Y:S04] IADD3 R6, PT, PT, R6, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.GT.AND P0, PT, R6, RZ, PT ;
    [B-12---:R-:W-:Y:S05] @P0 BRA L_0 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    k_mix = parse_frozen_sass(sass_mixed, arch="sm_120")[0]
    p_wide = L2PolicyPass(mode="evict-first-wide")
    sites_w = p_wide.analyze(k_mix)
    assert len(sites_w) == 1, f"Expected only LDG.E.128 targeted, got {sites_w}"
    res_w = p_wide.apply(k_mix, sites_w)
    assert res_w.applied
    assert "LDG.E R8, desc[UR4]" in res_w.sass_text
    assert "LDG.E.128 R12, desc[UR6]" in res_w.sass_text

    # 2. cr19 21/21 UDP opcodes + real UR63 + slot-1/2 URd on ULOP3/UIMNMX + .64/UIMAD.WIDE expansion
    sass_udp = """
.entry udp_cr19_k
    .reg R0-R7
    .regcount 32
    [B------:R-:W-:Y:S04] ULOP3.LUT UP0, UR4, UR8, UR63, URZ, 0xc0, !UPT ;
    [B------:R-:W-:Y:S04] UIMNMX.U64 UP0, UP1, UR10, UR12, UR16, !UPT, !UPT ;
    [B------:R-:W-:Y:S04] UIMAD.WIDE.U32 UR20, UR4, 0x4, UR62 ;
    [B------:R-:W-:Y:S04] UIMAD.WIDE.U32 UR22, UR4, UR7, URZ ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    k_udp = parse_frozen_sass(sass_udp, arch="sm_120")[0]
    assert k_udp.insns[0].dst_ugprs() == (4,)
    assert set(k_udp.insns[0].src_ugprs()) == {8, 63}
    assert k_udp.insns[1].dst_ugprs() == (10, 11)
    assert set(k_udp.insns[1].src_ugprs()) == {12, 16}
    ctx = AuditContext(kernel=k_udp, arch="sm_120", laws={"common": {"urf_quad_min_quads": 2}})
    findings = rule_com_013_urf_128b_quad_conflict(ctx)
    # 4th insn (UIMAD.WIDE with URZ addend) must NOT expand multiplicand UR7 -> UR8 (only 1 quad Q1)
    assert len(findings) == 1 and findings[0].metadata["site_count"] == 3, findings

    # 3. Reverse-LICM pure-ALU candidate detection, CFG-dominance + wide-alias safety, and sinking
    body_lines = [
        "    [B------:R-:W-:Y:S02] S2R R2, SR_TID.X ;",
        "    [B------:R-:W-:Y:S02] IADD3 R10, PT, PT, R2, 0x100, RZ ;",
        "    [B------:R-:W-:Y:S02] IADD3 R13, PT, PT, R2, 0x200, RZ ;",
    ]
    for i in range(18):
        body_lines.append(f"    [B------:R-:W-:Y:S02] MOV R3, 0x{i:x} ;")
    body_lines.extend([
        "    [B------:R-:W-:Y:S02] IMAD.WIDE.U32 R14, R3, 0x4, R12 ;",
        "    [B------:R-:W-:Y:S02] IADD3 R11, PT, PT, R10, R3, RZ ;",
        "    [B------:R-:W-:Y:S02] IADD3 R16, PT, PT, R13, R3, RZ ;",
        "    [B------:R-:W-:Y:S05] EXIT ;",
    ])
    sass_rlicm = ".entry rlicm_k\n    .reg R0-R19\n    .regcount 40\n" + "\n".join(body_lines) + "\n.endentry\n"
    k_rl = parse_frozen_sass(sass_rlicm, arch="sm_120")[0]
    rl_cands = _find_reverse_licm_candidates(k_rl)
    # R13 is touched by IMAD.WIDE R12:R13 so it MUST be refused; only R10 is safe to sink
    assert [c["reg"] for c in rl_cands] == [10], rl_cands
    sunk = _apply_reverse_licm_sinking(k_rl, rl_cands)
    sunk_ins = [l.strip() for l in sunk.splitlines() if "[B" in l]
    assert len(sunk_ins) == len(k_rl.insns)
    assert "IADD3 R10, PT, PT, R2, 0x100, RZ" in sunk_ins[-4]

    # CFG soundness: source R2 re-defined in loop after skipping def_idx must refuse sinking
    bad_cfg = [
        "L_HEAD:",
        "    [B------:R-:W-:Y:S02] S2R R2, SR_TID.X ;",
        "    [B------:R-:W-:Y:S02] @P0 BRA L_SKIP ;",
        "    [B------:R-:W-:Y:S02] IADD3 R10, PT, PT, R2, 0x100, RZ ;",
        "L_SKIP:",
        "    [B------:R-:W-:Y:S02] @P1 BRA L_HEAD ;",
    ] + [f"    [B------:R-:W-:Y:S02] MOV R3, 0x{i:x} ;" for i in range(18)] + [
        "    [B------:R-:W-:Y:S02] IADD3 R11, PT, PT, R10, R3, RZ ;",
        "    [B------:R-:W-:Y:S05] EXIT ;",
    ]
    k_bad = parse_frozen_sass(".entry bad_cfg\n    .reg R0-R15\n    .regcount 40\n" + "\n".join(bad_cfg) + "\n.endentry\n", arch="sm_120")[0]
    assert _find_reverse_licm_candidates(k_bad) == []

    # 4. SM120 MMA interlock portfolio entries & TuneConfig skip_stage1_portfolio defaults
    p120 = build_portfolio("sm_120")
    mma_entries = [e for e in p120 if "mma_only" in e.tags]
    assert any(e.config.get("mma_spacing") == 1 and e.config.get("mma_acc_latency") == 1 for e in mma_entries)
    assert any(e.config.get("mma_spacing") == 11 for e in mma_entries)
    assert any(e.config.get("keep_barriers") is True and e.config.get("mma_spacing") == 2 for e in mma_entries)
    tc = TuneConfig()
    assert tc.skip_stage1_portfolio is False and tc.stage1_large_insn_limit == 5000


def test_l2_policy_selective_stream_tc_gemm_and_keep_barriers() -> None:
    """P1(a)+P1(b): selective-stream0/1 partitions split-base, single-base, and asymmetric TC LDGSTS cleanly."""
    from sasskit.backend.cubit_bridge import CubitBridge
    from sasskit.ir import parse_frozen_sass
    from sasskit.rewrite.l2_policy import L2PolicyPass, partition_ldgsts_streams
    from sasskit.rewrite.pipeline import RewritePipeline
    from sasskit.tune.orchestrator import TuneConfig, TuneOrchestrator

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("cubit v2 unavailable")

    # 1. Single-base SMEM layout (FP8 style: [R108+0..0x3000]) + HMMA loop
    single_base_tc = """.entry tc_single_base
    .reg R0-R63
    .regcount 64
    [B------:R-:W0:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B0-----:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x1000], desc[UR4][R4.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x2000], desc[UR4][R6.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x3000], desc[UR4][R8.64], P0 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R32, R16, R20, R32 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R36, R16, R24, R36 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k_sb = parse_frozen_sass(single_base_tc, arch="sm_120")[0]
    s0, s1 = partition_ldgsts_streams(k_sb)
    assert [idx for idx, _ in s0] == [1, 2]
    assert [idx for idx, _ in s1] == [3, 4]

    # 2. Asymmetric split-base SMEM layout (e.g. 128x64 tile: A at [R19+0..0x3000], B at [R21+0x4000..0x5000])
    asym_tc = """.entry tc_asym
    .reg R0-R63
    .regcount 64
    [B------:R-:W0:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B0-----:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R19], desc[UR4][R2.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R19+0x1000], desc[UR4][R4.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R19+0x2000], desc[UR4][R6.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R19+0x3000], desc[UR4][R8.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R21+0x4000], desc[UR4][R10.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R21+0x5000], desc[UR4][R12.64], P0 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R32, R16, R20, R32 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k_as = parse_frozen_sass(asym_tc, arch="sm_120")[0]
    as0, as1 = partition_ldgsts_streams(k_as)
    assert [idx for idx, _ in as0] == [1, 2, 3, 4]
    assert [idx for idx, _ in as1] == [5, 6]

    # 3. Full RewritePipeline verification: selective-stream1 rewrites ONLY stream1 to desc[UR6] (UR6=URZ, UR7=0x12f00000)
    pipe = RewritePipeline(bridge=bridge)
    res1 = pipe.run(single_base_tc, ["l2-policy:selective-stream1"], arch="sm_120", verify=True)
    assert res1.pass_results[0].applied is True
    assert res1.pass_results[0].sites_applied == 2
    assert "UMOV UR6, URZ ;" in res1.final_sass
    assert "UMOV UR7, 0x12f00000 ;" in res1.final_sass
    # Stream0 keeps original desc[UR4], stream1 uses new desc[UR6]
    assert "[R10], desc[UR4]" in res1.final_sass
    assert "[R10+0x1000], desc[UR4]" in res1.final_sass
    assert "[R10+0x2000], desc[UR6]" in res1.final_sass
    assert "[R10+0x3000], desc[UR6]" in res1.final_sass

    # 4. Non-TC kernel must refuse selective-stream cleanly (0 sites)
    non_tc = single_base_tc.replace("HMMA.16816.F32 R32, R16, R20, R32 ;", "FFMA R32, R16, R20, R32 ;").replace(
        "HMMA.16816.F32 R36, R16, R24, R36 ;", "FFMA R36, R16, R24, R36 ;"
    )
    assert L2PolicyPass(mode="selective-stream1", bridge=bridge).analyze(parse_frozen_sass(non_tc, arch="sm_120")[0]) == []

    # 5. TuneOrchestrator automatically emits keep_barriers + selective-stream0/1 + _i2 candidates
    loop_tc = """.entry tc_loop_sel
    .reg R0-R63
    .regcount 64
    [B------:R-:W0:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W-:Y:S04] MOV R12, 0x10 ;
L_loop:
    [B0-----:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x1000], desc[UR4][R4.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x2000], desc[UR4][R6.64], P0 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x3000], desc[UR4][R8.64], P0 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R32, R16, R20, R32 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R36, R16, R24, R36 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R40, R16, R20, R40 ;
    [B------:R-:W-:Y:S11] HMMA.16816.F32 R44, R16, R24, R44 ;
    [B------:R-:W-:Y:S04] IADD3 R12, PT, PT, R12, -0x1, RZ ;
    [B------:R-:W-:-:S05] ISETP.NE.AND P1, PT, R12, RZ, PT ;
    [B------:R-:W-:-:S05] @P1 BRA L_loop ;
    [B------:R-:W-:-:S15] NOP ;
    [B------:R-:W-:-:S15] NOP ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    seed_cubin, _ = bridge.asm_standalone(loop_tc, arch="sm_120")
    orch = TuneOrchestrator(bridge=bridge)
    tres = orch.tune(
        seed_cubin,
        config=TuneConfig(
            arch="sm_120",
            stage2_enabled=False,
            run_silicon=False,
            max_workers=4,
            max_regression_pct=25.0,
        ),
    )
    cids = {c.candidate_id for c in tres.candidates}
    assert "rw_l2_sel_stream0_ef" in cids
    assert "rw_l2_sel_stream1_ef" in cids
    assert "rw_l2_sel_stream1_ef_i2" in cids
    assert "sm120_mma_interlock2_keep_sb_alu" in cids


# ---------------------------------------------------------------------------
# 13. Fix 3 Upgrades: sm_103a ws-yield-polarize, l2-policy TMA/fractional/PC,
#     reuse-inject VIADD/ISETP/LDS, b300-ffma2-ur Ra commute, reg-rescue diag
# ---------------------------------------------------------------------------


def test_ws_yield_polarize_sm103a_b300_laws() -> None:
    """Fix 3.1: ws-yield-polarize supports sm_103a with B300 Y01 polarity and RD8/RD9 guards."""
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Case A: B300 HMMA || UDP kernel -> reversed Y01 polarity (HMMA -> Y=0, co-resident UDP -> Y=1)
    b300_hmma_udp = """.entry b300_ws_y01
    .regcount 64
    [B------:R-:W-:-:S05] @P1 BRA L_udp ;
L_mma:
    [B------:R-:W-:Y:S08] HMMA.16816.F32 R16, R4, R8, R16 ;
    [B------:R-:W-:-:S08] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S08] HMMA.16816.F32 R20, R4, R10, R20 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_mma ;
    [B------:R-:W-:-:S05] NOP ;
    [B------:R-:W-:-:S05] EXIT ;
L_udp:
    [B------:R-:W-:-:S04] UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ ;
    [B------:R-:W-:-:S04] UIADD3 UR5, UPT, UPT, UR5, 0x2, URZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R28, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_udp ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, b300_hmma_udp, "sm_103a")
    res_a = pipe.run(b300_hmma_udp, ["ws-yield-polarize"], arch="sm_103a")
    assert res_a.pass_results[0].applied is True
    assert res_a.pass_results[0].rolled_back is False
    k_a = parse_frozen_sass(res_a.final_sass, arch="sm_103a")[0]
    hmmas = [ins for ins in k_a.insns if ins.base_op == "HMMA"]
    udps = [ins for ins in k_a.insns if ins.base_op == "UIADD3"]
    assert len(hmmas) == 2 and all(ins.ctrl is not None and ins.ctrl.yield_flag is False for ins in hmmas)
    assert len(udps) == 2 and all(ins.ctrl is not None and ins.ctrl.yield_flag is True for ins in udps)
    _assert_legality_clean(bridge, res_a.final_sass, "sm_103a")

    # Case B: B300 warp-spec loop with R2UR, tight FFMA2 (Y=1, S02), wait/stall-heavy ops (Y=0),
    # plus S01 Y=0 (must stay Y=0) and S13 Y=0 (must stay Y=0 -> 0 OPEX).
    b300_loop = """.entry b300_ws_tma_loop
    .regcount 64
    [B------:R-:W1:Y:S05] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x40 ;
    [B-1----:R-:W-:Y:S05] MOV R4, 0x1 ;
L_k:
    [B------:R-:W-:Y:S10] R2UR UR6, R4 ;
    [B------:R-:W0:Y:S02] LDG.E.64 R8, desc[UR4][R2.64] ;
    [B------:R-:W-:Y:S02] FFMA2 R16, R10.F32x2.HI_LO, R12.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B0-----:R-:W-:-:S05] FFMA2 R18, R8.F32x2.HI_LO, R12.F32x2.HI_LO, R18.F32x2.HI_LO ;
    [B------:R-:W-:-:S01] MOV R20, 0x1 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, b300_loop, "sm_103a")
    res_b = pipe.run(b300_loop, ["ws-yield-polarize"], arch="sm_103a")
    assert res_b.pass_results[0].applied is True
    assert res_b.pass_results[0].rolled_back is False
    k_b = parse_frozen_sass(res_b.final_sass, arch="sm_103a")[0]
    r2ur = next(ins for ins in k_b.insns if ins.base_op == "R2UR")
    assert r2ur.ctrl is not None and r2ur.ctrl.yield_flag is False
    ffma2s = [ins for ins in k_b.insns if ins.base_op == "FFMA2"]
    assert ffma2s[0].ctrl is not None and ffma2s[0].ctrl.yield_flag is False  # tight non-reuse compute -> Y=0
    assert ffma2s[1].ctrl is not None and ffma2s[1].ctrl.yield_flag is True   # wait-carrying B0 S05 -> Y=1
    mov_s01 = [ins for ins in k_b.insns if ins.base_op == "MOV"][-1]
    assert mov_s01.ctrl is not None and mov_s01.ctrl.yield_flag is False      # S01 stays Y=0 (hw_stall=2c floor)
    _assert_legality_clean(bridge, res_b.final_sass, "sm_103a")


def test_l2_policy_tma_fractional_and_pc_sensitive_nop_scavenging() -> None:
    """Fix 3.2: TMA op support (UTMALDG/UTMASTG), fractional createpolicy, and PC-sensitive NOP scavenging."""
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # 1. Fractional createpolicy spec parsing & 4-bit nibble encoding
    assert get_pass("l2-policy:evict-first:0.5", bridge=bridge).desc_val == 0x12700000  # type: ignore[attr-defined]
    assert get_pass("l2-policy:evict-last:0.75", bridge=bridge).desc_val == 0x14B00000  # type: ignore[attr-defined]
    assert get_pass("l2-policy:evict-last:frac=13", bridge=bridge).desc_val == 0x14D00000  # type: ignore[attr-defined]
    assert get_pass("l2-policy:evict-first:frac=6", bridge=bridge).desc_val == 0x12600000  # type: ignore[attr-defined]
    for bad_spec in ("l2-policy:evict-first:0.0", "l2-policy:evict-first:1.5", "l2-policy:evict-last:frac=0", "l2-policy:evict-last:frac=16"):
        with pytest.raises(ValueError):
            get_pass(bad_spec, bridge=bridge)

    # 2. In-place UMOV policy update for UTMALDG even when CALL/RET (has_pc_sensitive) is present (0 offset shift!)
    tma_umov_call = """.entry tma_umov_pc_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W-:Y:S01] UMOV UR16, 0x0 ;
    [B------:R-:W-:Y:S02] UMOV UR17, 0x10000000 ;
    [B------:R2:W-:Y:S02] UTMALDG.4D [UR32], [UR14], desc[UR16] ;
    [B------:R-:W-:-:S07] MOV R8, 0x50 ;
    [B------:R-:W-:Y:S05] CALL.REL.NOINC L_sub ;
    [B------:R-:W-:-:S05] EXIT ;
L_sub:
    [B------:R-:W-:Y:S04] MOV R10, 0x1 ;
    [B------:R-:W-:Y:S06] RET.REL.NODEC R8 0x0 ;
.endentry
"""
    res_tma = pipe.run(tma_umov_call, ["l2-policy:evict-last:frac=13"], arch="sm_103a")
    assert res_tma.pass_results[0].applied is True
    assert res_tma.pass_results[0].rolled_back is False
    assert "UMOV UR17, 0x14d00000 ;" in res_tma.final_sass
    assert len(parse_frozen_sass(res_tma.final_sass, arch="sm_103a")[0].insns) == len(
        parse_frozen_sass(tma_umov_call, arch="sm_103a")[0].insns
    )
    _assert_legality_clean(bridge, res_tma.final_sass, "sm_103a")
    # Idempotent on second run
    res_tma2 = pipe.run(res_tma.final_sass, ["l2-policy:evict-last:frac=13"], arch="sm_103a")
    assert res_tma2.pass_results[0].applied is False

    # 3. Bare UTMASTG.4D attaching desc[URk] via scavenged leading NOPs despite CALL/RET (0 offset shift!)
    utmastg_scav = """.entry utmastg_scav_pc_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W-:Y:S01] NOP ;
    [B------:R-:W-:Y:S01] NOP ;
    [B------:R1:W-:Y:S02] UTMASTG.4D [UR16], [UR22] ;
    [B------:R-:W-:-:S07] MOV R8, 0x50 ;
    [B------:R-:W-:Y:S05] CALL.REL.NOINC L_sub ;
    [B------:R-:W-:-:S05] EXIT ;
L_sub:
    [B------:R-:W-:Y:S04] MOV R10, 0x1 ;
    [B------:R-:W-:Y:S06] RET.REL.NODEC R8 0x0 ;
.endentry
"""
    res_st = pipe.run(utmastg_scav, ["l2-policy:evict-first:0.5"], arch="sm_103a")
    assert res_st.pass_results[0].applied is True
    assert res_st.pass_results[0].rolled_back is False
    assert "0x12700000" in res_st.final_sass.lower()
    assert "UTMASTG.4D [UR16], [UR22], desc[UR" in res_st.final_sass
    assert "NOP scavenging" in res_st.pass_results[0].detail
    assert len(parse_frozen_sass(res_st.final_sass, arch="sm_103a")[0].insns) == len(
        parse_frozen_sass(utmastg_scav, arch="sm_103a")[0].insns
    )
    _assert_legality_clean(bridge, res_st.final_sass, "sm_103a")


def test_reuse_inject_viadd_isetp_and_across_non_clobbering_lds() -> None:
    """Fix 3.3: reuse-inject covers VIADD & ISETP and looks across non-clobbering LDS (but stops on clobber)."""
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    sass = """.entry reuse_viadd_isetp_lds
    .regcount 128
    [B------:R-:W-:Y:S05] VIADD R10, R4, 0x10 ;
    [B------:R-:W-:Y:S05] VIADD R11, R4, 0x20 ;
    [B------:R-:W-:Y:S05] ISETP.GT.AND P4, PT, R2, R8, PT ;
    [B------:R-:W-:Y:S05] ISETP.GT.AND P3, PT, R2, R9, PT ;
    [B------:R-:W-:Y:S05] FFMA2 R68, R3.F32, R36.F32x2.HI_LO, R68.F32x2.HI_LO ;
    [B------:R-:W1:Y:S01] LDS.128 R80, [R120+0x10] ;
    [B------:R-:W-:Y:S05] FFMA2 R38, R3.F32, R38.F32x2.HI_LO, R70.F32x2.HI_LO ;
    [B-1----:R-:W-:Y:S05] FFMA2 R50, R24.F32, R40.F32x2.HI_LO, R50.F32x2.HI_LO ;
    [B------:R-:W2:Y:S02] LDS.128 R24, [R120+0x20] ;
    [B--2---:R-:W-:Y:S06] FFMA2 R52, R24.F32, R42.F32x2.HI_LO, R52.F32x2.HI_LO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, sass, "sm_103a")
    res = pipe.run(sass, ["reuse-inject"], arch="sm_103a")
    assert res.pass_results[0].applied is True
    assert res.pass_results[0].rolled_back is False
    k_out = parse_frozen_sass(res.final_sass, arch="sm_103a")[0]

    # insn 0: VIADD R4 -> R4.reuse
    assert "R4.reuse" in k_out.insns[0].operands
    # insn 2: ISETP R2 -> R2.reuse (slot 0 accurately after P4, PT)
    assert "R2.reuse" in k_out.insns[2].operands
    # insn 4: FFMA2 R3.F32 across non-clobbering LDS.128 R80 -> R3.F32.reuse!
    assert any("R3" in op and ".reuse" in op for op in k_out.insns[4].operands)
    # insn 7: FFMA2 R24.F32 across CLOBBERING LDS.128 R24 -> MUST NOT have .reuse!
    assert not any(".reuse" in op for op in k_out.insns[7].operands)

    leg = _assert_legality_clean(bridge, res.final_sass, "sm_103a")
    assert leg["reuse"]["clean"] >= 3


def test_b300_ffma2_ur_commutes_loop_invariant_ra_scalar_and_pair() -> None:
    """Fix 3.4: b300-ffma2-ur hoists loop-invariant scalar .F32 or pair in Ra by commuting Ra <-> Rb."""
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    # Case A: Loop-invariant odd scalar R3.F32 in Ra (operands[1]) + vector pair R36 in Rb (operands[2])
    scalar_ra_sass = """.entry ffma2_ra_scalar_k
    .regcount 64
    [B------:R-:W-:Y:S05] MOV R3, 0x3f800000 ;
L_k:
    [B------:R-:W0:Y:S02] LDG.E.64 R36, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S05] FFMA2 R16, R3.reuse.F32, R36.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S05] FFMA2 R18, R3.F32, R36.F32x2.HI_LO, R18.F32x2.HI_LO ;
    [B------:R-:W-:Y:S05] IADD3 R2, PT, PT, R2, 0x8, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, scalar_ra_sass, "sm_103a")
    res_sc = pipe.run(scalar_ra_sass, ["b300-ffma2-ur"], arch="sm_103a")
    assert res_sc.pass_results[0].applied is True
    assert res_sc.pass_results[0].rolled_back is False
    assert res_sc.pass_results[0].sites_applied == 2
    assert "R2UR UR6, R3 ;" in res_sc.final_sass
    assert res_sc.final_sass.index("R2UR UR6, R3 ;") < res_sc.final_sass.index("L_k:")
    assert "FFMA2 R16, R36, UR6.F32, R16 ;" in res_sc.final_sass
    assert "FFMA2 R18, R36, UR6.F32, R18 ;" in res_sc.final_sass
    _assert_legality_clean(bridge, res_sc.final_sass, "sm_103a")

    # Case B: Loop-invariant even pair R8:R9 in Ra (operands[1]) + vector pair R4:R5 in Rb (operands[2])
    pair_ra_sass = """.entry ffma2_ra_pair_k
    .regcount 64
    [B------:R-:W-:Y:S05] MOV R8, 0x3f800000 ;
    [B------:R-:W-:Y:S05] MOV R9, 0x40000000 ;
L_k:
    [B------:R-:W0:Y:S02] LDG.E.64 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S05] FFMA2 R16, R8.F32x2.HI_LO, R4.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S05] IADD3 R2, PT, PT, R2, 0x8, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    _assert_legality_clean(bridge, pair_ra_sass, "sm_103a")
    res_pr = pipe.run(pair_ra_sass, ["b300-ffma2-ur"], arch="sm_103a")
    assert res_pr.pass_results[0].applied is True
    assert res_pr.pass_results[0].rolled_back is False
    assert "R2UR UR6, R8 ;" in res_pr.final_sass
    assert "R2UR UR7, R9 ;" in res_pr.final_sass
    assert "FFMA2 R16, R4, UR6, R16 ;" in res_pr.final_sass
    _assert_legality_clean(bridge, res_pr.final_sass, "sm_103a")


def test_reg_rescue_diagnostic_messages_for_raw_and_usetmaxreg() -> None:
    """Fix 3.5: reg-rescue propagates explicit skip diagnostics for __raw__ and USETMAXREG."""
    from sasskit.rewrite.reg_rescue import RegRescuePass

    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    raw_sass = """.entry rr_raw_diag
    .regcount 64
    [B------:R-:W-:Y:S05] MOV R20, 0x1 ;
    __raw__0x0003e4000810e10400001c05ff007985 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_raw = pipe.run(raw_sass, ["reg-rescue"], arch="sm_103a", verify=False)
    assert res_raw.pass_results[0].applied is False
    assert "__raw__" in res_raw.pass_results[0].detail
    assert "minimum granule" not in res_raw.pass_results[0].detail
    # Direct pass invocation also preserves explicit diagnostic
    k_raw = parse_frozen_sass(raw_sass, arch="sm_103a")[0]
    p_raw = RegRescuePass(bridge=bridge)
    assert p_raw.analyze(k_raw) == []
    assert "__raw__" in p_raw.apply(k_raw, []).detail

    uset_sass = """.entry rr_usetmaxreg_diag
    .regcount 64
    [B------:R-:W1:Y:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x40 ;
    [B-1----:R-:W-:Y:S05] MOV R20, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_uset = pipe.run(uset_sass, ["reg-rescue"], arch="sm_103a", verify=False)
    assert res_uset.pass_results[0].applied is False
    assert "USETMAXREG" in res_uset.pass_results[0].detail
    assert "minimum granule" not in res_uset.pass_results[0].detail
    k_uset = parse_frozen_sass(uset_sass, arch="sm_103a")[0]
    p_uset = RegRescuePass(bridge=bridge)
    assert p_uset.analyze(k_uset) == []
    assert "USETMAXREG" in p_uset.apply(k_uset, []).detail






