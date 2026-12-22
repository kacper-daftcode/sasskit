"""Regression tests for ldcu-offload CFG/predication liveness soundness,
reuse-inject IMAD.WIDE 64-bit C-slot matching, Gate 1 entry-liveness rollback,
and compose_multi_kernel_cubin ELF arch auto-detection.
"""

from __future__ import annotations

import pytest

from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.fatbin import detect_cubin_arch
from sasskit.backend.patcher import compose_multi_kernel_cubin
from sasskit.certify.funnel import CertificationFunnel
from sasskit.ir.model import KernelIR, parse_frozen_sass
from sasskit.rewrite.pipeline import (
    RewritePipeline,
    RewriteResult,
    Site,
    compute_sound_reg_liveness,
    diff_entry_liveness,
)


@pytest.mark.parametrize("arch", ["sm_103a", "sm_120"])
def test_ldcu_offload_guarded_exit_rewrites_post_exit_consumer(arch: str) -> None:
    """KdaCommit root-cause pattern: `@P0 EXIT` must NOT kill `R10`; post-exit reader must also be rewritten."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry kda_guarded_exit_repro
    .reg R0-R15
    .regcount 16
    .param u64 p0
    .param u32 null_slot
    [B------:R-:W0:Y:S05] LDC R10, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R11, 0x2 ;
    [B------:R-:W-:Y:S05] MOV R7, 0x8 ;
    [B0-----:R-:W-:-:S13] ISETP.LE.OR P0, PT, R11, R10, !PT ;
    [B------:R-:W-:Y:S05] @P0 EXIT ;
    [B------:R-:W-:Y:S05] MOV R2, 0x3 ;
    [B------:R-:W-:-:S13] ISETP.GT.AND P0, PT, R7, R10, PT ;
    [B------:R-:W-:Y:S05] MOV R10, 0x0 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["ldcu-offload"], arch=arch)
    assert res.pass_results[0].applied and not res.pass_results[0].rolled_back
    assert "LDCU UR" in res.final_sass
    assert "ISETP.LE.OR P0, PT, R11, UR" in res.final_sass
    assert "ISETP.GT.AND P0, PT, R7, UR" in res.final_sass

    pre_k = parse_frozen_sass(sass, arch=arch)[0]
    cand_k = parse_frozen_sass(res.final_sass, arch=arch)[0]
    new_r, new_u = diff_entry_liveness(
        compute_sound_reg_liveness(pre_k, br),
        compute_sound_reg_liveness(cand_k, br),
    )
    assert new_r == [] and new_u == []


@pytest.mark.parametrize("arch", ["sm_103a", "sm_120"])
def test_ldcu_offload_guarded_exit_refuses_when_post_exit_use_not_ur_safe(arch: str) -> None:
    """If a read after `@P0 EXIT` cannot be rewritten to UR (e.g. guarded or live across BRA), refuse offload."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry kda_guarded_exit_unsafe
    .reg R0-R15
    .regcount 16
    .param u64 p0
    .param u32 null_slot
    [B------:R-:W0:Y:S05] LDC R10, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R11, 0x2 ;
    [B0-----:R-:W-:-:S13] ISETP.LE.OR P0, PT, R11, R10, !PT ;
    [B------:R-:W-:Y:S05] @P0 EXIT ;
    [B------:R-:W-:Y:S05] @P1 IADD3 R6, PT, PT, R11, R10, RZ ;
    [B------:R-:W-:Y:S05] MOV R10, 0x0 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["ldcu-offload"], arch=arch)
    assert not res.pass_results[0].applied
    assert "LDC R10, c[0x0][0x168]" in res.final_sass


def test_ldcu_offload_predicated_write_does_not_kill() -> None:
    """A predicated write `@P1 MOV R10, R2` leaves `!P1` lanes holding the old LDC value and MUST NOT kill `R10`."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry pred_write_no_kill
    .reg R0-R15
    .regcount 16
    .param u64 p0
    .param u32 k
    [B------:R-:W0:Y:S05] LDC R10, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R2, 0x7 ;
    [B0-----:R-:W-:Y:S06] IADD3 R8, PT, PT, R2, R10, RZ ;
    [B------:R-:W-:Y:S05] @P1 MOV R10, R2 ;
    [B------:R-:W-:Y:S05] IADD3 R9, PT, PT, R8, R10, RZ ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["ldcu-offload"], arch="sm_103a")
    assert not res.pass_results[0].applied
    assert "LDC R10, c[0x0][0x168]" in res.final_sass


def test_ldcu_offload_wide_imad_c_operand_read_not_missed() -> None:
    """`IMAD.WIDE.U32 R4, R2, 0x8, R9` reads pair `R9:R10`; `LDC R10` MUST NOT be offloaded."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry wide_c_read
    .reg R0-R15
    .regcount 16
    .param u64 p0
    .param u32 k
    [B------:R-:W0:Y:S05] LDC R10, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R2, 0x4 ;
    [B------:R-:W-:Y:S05] MOV R9, 0x1 ;
    [B0-----:R-:W-:Y:S06] IADD3 R6, PT, PT, R2, R10, RZ ;
    [B------:R-:W-:Y:S06] IMAD.WIDE.U32 R4, R2, 0x8, R9 ;
    [B------:R-:W-:Y:S05] MOV R10, 0x0 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["ldcu-offload"], arch="sm_103a")
    assert not res.pass_results[0].applied
    assert "LDC R10, c[0x0][0x168]" in res.final_sass


def test_ldcu_offload_64_respects_guarded_exit_and_loop_backedge() -> None:
    """`_run_ldcu_64` must not treat `@P0 EXIT` as unconditional exit or ignore loop back-edge reads."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    # Case 1: pair R4:R5 still read after `@P0 EXIT`
    sass_guarded_exit = """
.entry ldcu64_guarded_exit
    .reg R0-R15
    .regcount 16
    .param u64 base_ptr
    [B------:R-:W0:Y:S05] LDC.64 R4, c[0x0][0x160] ;
    [B0-----:R-:W-:Y:S05] MOV.64 R6, R4 ;
    [B------:R-:W-:Y:S05] @P0 EXIT ;
    [B------:R-:W-:Y:S05] MOV.64 R8, R4 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r1 = pipe.run(sass_guarded_exit, ["ldcu-offload:64"], arch="sm_103a")
    assert not r1.pass_results[0].applied
    assert "LDC.64 R4, c[0x0][0x160]" in r1.final_sass

    # Case 2: pair R4:R5 read at loop head BEFORE the basic block where LDC.64 defines it
    sass_backedge = """
.entry ldcu64_backedge
    .reg R0-R15
    .regcount 16
    .param u64 base_ptr
    [B------:R-:W-:Y:S05] MOV R4, 0x0 ;
    [B------:R-:W-:Y:S05] MOV R5, 0x0 ;
    [B------:R-:W-:Y:S05] MOV R2, 0x4 ;
L_HEAD:
    [B------:R-:W-:Y:S05] MOV.64 R8, R4 ;
    [B------:R-:W0:Y:S05] LDC.64 R4, c[0x0][0x160] ;
    [B0-----:R-:W-:Y:S05] MOV.64 R6, R4 ;
    [B------:R-:W-:Y:S05] IADD3 R2, PT, PT, R2, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:Y:S05] @P0 BRA L_HEAD ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r2 = pipe.run(sass_backedge, ["ldcu-offload:64"], arch="sm_103a")
    assert not r2.pass_results[0].applied
    assert "LDC.64 R4, c[0x0][0x160]" in r2.final_sass


def test_reuse_inject_and_ldcu_offload_compose_both_orders_sm103a() -> None:
    """`reuse-inject` + `ldcu-offload` must compose cleanly in both orders with zero uninit live-in regs."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry compose_ri_ldcu
    .reg R0-R15
    .regcount 16
    .param u64 p0
    .param u32 null_slot
    [B------:R-:W0:Y:S05] S2R R3, SR_CTAID.Y ;
    [B------:R-:W1:Y:S05] LDC R10, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R4, 0x0 ;
    [B------:R-:W-:Y:S05] MOV R5, 0x0 ;
    [B------:R-:W-:Y:S05] MOV R6, 0x0 ;
    [B------:R-:W-:Y:S05] MOV R7, 0x0 ;
    [B0-----:R-:W-:-:S04] IMAD.WIDE.U32 R4, R3, 0x4, R4 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R6, R3, 0x4, R6 ;
    [B-1----:R-:W-:-:S13] ISETP.LE.OR P0, PT, R4, R10, !PT ;
    [B------:R-:W-:Y:S05] @P0 EXIT ;
    [B------:R-:W-:-:S13] ISETP.GT.AND P0, PT, R6, R10, PT ;
    [B------:R-:W-:Y:S05] MOV R10, 0x0 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r_rl = pipe.run(sass, ["reuse-inject", "ldcu-offload"], arch="sm_103a")
    r_lr = pipe.run(sass, ["ldcu-offload", "reuse-inject"], arch="sm_103a")
    assert all(pr.applied and not pr.rolled_back for pr in r_rl.pass_results)
    assert all(pr.applied and not pr.rolled_back for pr in r_lr.pass_results)
    assert r_rl.final_sass == r_lr.final_sass
    assert "R3.reuse" in r_rl.final_sass
    assert "LDCU UR" in r_rl.final_sass
    assert "ISETP.GT.AND P0, PT, R6, UR" in r_rl.final_sass


def test_reuse_inject_does_not_pair_imad_wide_64b_slot_c_with_32b_prmt() -> None:
    """`IMAD.WIDE` slot C reads 64-bit `(R20, R21)` and must NOT be paired with 32-bit `PRMT ... R20`."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry imad_wide_slot_c_reuse
    .reg R0-R61
    .regcount 64
    [B------:R-:W-:Y:S05] MOV R20, 0x1 ;
    [B------:R-:W-:Y:S05] MOV R21, 0x2 ;
    [B------:R-:W-:Y:S05] MOV R6, 0x3 ;
    [B------:R-:W-:Y:S05] MOV R56, 0x4 ;
    [B------:R-:W-:Y:S05] IMAD.WIDE.U32 R56, R56, 0x8, R20 ;
    [B------:R-:W-:Y:S05] PRMT R20, R6, 0x7632, R20 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    res = pipe.run(sass, ["reuse-inject"], arch="sm_103a")
    assert not res.pass_results[0].rolled_back
    assert "R20.reuse" not in res.final_sass


class _FaultyOrphanDefPass:
    """Synthetic buggy pass mimicking the old LDC->LDCU bug that leaves a downstream GPR read orphaned."""

    name = "faulty-orphan-def"
    supported_archs = frozenset({"sm_103a", "sm_120"})

    def analyze(self, kernel: KernelIR, plan=None) -> list[Site]:
        return [Site(insn_idx=0, end_idx=1, detail="orphan R10")]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        bad = kernel.raw_text.replace("LDC R10, c[0x0][0x168]", "LDCU UR10, c[0x0][0x168]")
        bad = bad.replace("ISETP.LE.OR P0, PT, R11, R10", "ISETP.LE.OR P0, PT, R11, UR10")
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=1,
            sites_applied=1,
            sass_text=bad,
        )


def test_gate1_blocks_newly_uninitialized_entry_live_in_gpr() -> None:
    """Both RewritePipeline Gate 1 and CertificationFunnel Gate 1 must fail-closed on orphaned reads."""
    br = CubitBridge()
    pipe = RewritePipeline(br)

    sass = """
.entry gate1_liveness_guard
    .reg R0-R15
    .regcount 16
    .param u64 p0
    .param u32 null_slot
    [B------:R-:W0:Y:S05] LDC R10, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R11, 0x2 ;
    [B------:R-:W-:Y:S05] MOV R7, 0x8 ;
    [B0-----:R-:W-:-:S13] ISETP.LE.OR P0, PT, R11, R10, !PT ;
    [B------:R-:W-:Y:S05] @P0 EXIT ;
    [B------:R-:W-:-:S13] ISETP.GT.AND P0, PT, R7, R10, PT ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    # 1. RewritePipeline Gate 1 rolls back atomically
    res = pipe.run(sass, [_FaultyOrphanDefPass()], arch="sm_103a")
    pr = res.pass_results[0]
    assert pr.rolled_back and not pr.applied
    assert "liveness soundness" in pr.rollback_reason.lower()
    assert "R10" in pr.rollback_reason
    assert res.final_sass == sass

    # 2. CertificationFunnel Gate 1 rejects the same bad candidate (requires live cubit)
    if not br.has_v2_api:
        return
    seed_cubin, _ = br.asm_standalone(sass, arch="sm_103a")
    bad_sass = _FaultyOrphanDefPass().apply(parse_frozen_sass(sass, arch="sm_103a")[0], []).sass_text
    funnel = CertificationFunnel(br, seed_cubin, sass, "gate1_liveness_guard", "sm_103a")
    cert, _ = funnel.certify(bad_sass, standalone=True)
    assert not cert.accepted
    g1 = [g for g in cert.gates if g.gate == "gate1_legality"][0]
    assert not g1.ok
    assert "liveness" in g1.detail.lower() and "R10" in g1.detail


@pytest.mark.parametrize("target_arch", ["sm_103a", "sm_120"])
def test_compose_multi_kernel_cubin_auto_detects_arch_from_elf_eflags(target_arch: str) -> None:
    """`compose_multi_kernel_cubin` must auto-detect arch from `base_cubin` ELF e_flags when arch is omitted/None/auto."""
    br = CubitBridge()
    if not br.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    sass_two = """
.entry kern_a
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S05] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry

.entry kern_b
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S05] MOV R2, 0x2 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    base_cubin, _ = br.asm_standalone(sass_two, arch=target_arch)
    assert detect_cubin_arch(base_cubin) == target_arch

    opt_a = """
.entry kern_a
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    # 1. Default (arch omitted) -> auto-detects target_arch (NOT hardcoded sm_120!)
    comp_default, sum_default = compose_multi_kernel_cubin(
        base_cubin, {"kern_a": opt_a}, bridge=br, verify_legality=True
    )
    assert sum_default["arch"] == target_arch
    assert detect_cubin_arch(comp_default) == target_arch
    fmap = br.disassemble_frozen(comp_default, arch=target_arch)
    assert "S04" in fmap["kern_a"] and "S05" in fmap["kern_b"]

    # 2. Explicit arch=None and arch="auto" -> also auto-detects target_arch
    for arg in (None, "auto", target_arch):
        comp, summ = compose_multi_kernel_cubin(
            base_cubin, {"kern_a": opt_a}, arch=arg, bridge=br, verify_legality=True
        )
        assert summ["arch"] == target_arch
        assert detect_cubin_arch(comp) == target_arch
