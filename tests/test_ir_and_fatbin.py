"""Offline unit tests for T04: frozen SASS IR, CFG/loops, windows, diff, CubitBridge, and fatbin."""

from __future__ import annotations

import hashlib
import types
import zipfile
import zlib
from pathlib import Path

import pytest

from conftest import (
    FATBIN_FLAG_COMPRESSED_LZ4,
    FATBIN_FLAG_COMPRESSED_ZLIB,
    FATBIN_FLAG_COMPRESSED_ZSTD,
    FATBIN_KIND_ELF,
    FATBIN_KIND_PTX,
    ZSTD_MAGIC,
    make_fatbin_container,
    make_host_elf_with_fatbin,
    make_minimal_cubin,
    make_nvlop_json,
)
from sasskit.backend.cubit_bridge import (
    CubitBridge,
    CubitUnavailableError,
    canonical_arch,
    table_spec_for_arch,
)
from sasskit.backend.fatbin import (
    FatbinDecompressionError,
    FatbinError,
    detect_cubin_arch,
    extract_cubins,
)
from sasskit.ir.diff import diff_kernels, diff_prof_cubin
from sasskit.ir.model import (
    ControlWord,
    compute_gpr_liveness,
    parse_control_word,
    parse_frozen_sass,
)
from sasskit.ir.windows import extract_loop_windows, to_sched_plan


# ---------------------------------------------------------------------------
# 1. ControlWord & Frozen SASS Parsing
# ---------------------------------------------------------------------------

def test_control_word_parse_and_roundtrip() -> None:
    cw = parse_control_word("[B0-2--5:R3:W1:Y:S04]")
    assert cw is not None
    assert cw.wait_mask == (1 << 0) | (1 << 2) | (1 << 5)
    assert cw.wait_barriers() == (0, 2, 5)
    assert cw.read_bar == 3
    assert cw.write_bar == 1
    assert cw.yield_flag is True
    assert cw.stall == 4
    assert cw.hw_stall() == 4
    assert cw.format() == "[B0-2--5:R3:W1:Y:S04]"

    cw_y1 = parse_control_word("[B------:R-:W-:Y:S01]")
    assert cw_y1 is not None
    assert cw_y1.hw_stall() == 2

    cw_y0 = parse_control_word("[B------:R-:W-:-:S01]")
    assert cw_y0 is not None
    assert cw_y0.hw_stall() == 1


def test_parse_frozen_sass_directives_labels_operands_and_reuse() -> None:
    sass = """
.target sm_103a
.entry sample_kernel
    .reg R0-R63
    .regcount 64
    .param u64 out_ptr offset=0x160
    .shared .align 16 smem[49152]
    [B------:R-:W0:Y:S02] LDG.E.128 R4, desc[UR4][R2.64+0x10] ;
L_outer:
L_inner:  [B0-----:R-:W-:Y:S01] FFMA2 R16, R4.F32x2.HI_LO.reuse, R8.F32x2.HI_LO, R12.F32x2.HI_LO ;
    [B------:R-:W1:Y:S02] LDTM.32x32b.x16 R20, tmem[UR6] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R10, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_inner ;
    [B------:R-:W-:-:S05] @!UP0 BRA L_outer ;
    [B------:R-:W-:-:S05] EXIT ;
    [B------:R-:W-:-:S01] NOP ;
.endentry
"""
    kernels = parse_frozen_sass(sass)
    assert len(kernels) == 1
    k = kernels[0]
    assert k.name == "sample_kernel"
    assert k.arch == "sm_103a"
    assert k.regcount == 64
    assert k.shared_bytes == 49152
    assert len(k.insns) == 8
    assert k.tail == 7  # trailing NOP trimmed from CFG tail

    # Instruction 0: LDG.E.128 (desc[UR4] expands 64-bit pair (4, 5))
    i0 = k.insns[0]
    assert i0.is_frozen is True
    assert i0.base_op == "LDG"
    assert i0.modifiers == ("E", "128")
    assert i0.operands == ("R4", "desc[UR4][R2.64+0x10]")
    assert i0.dst_gprs() == (4, 5, 6, 7)
    assert i0.src_gprs() == (2, 3)
    assert i0.src_ugprs() == (4, 5)

    # Instruction 1: stacked + inline labels + .reuse
    i1 = k.insns[1]
    assert i1.label_before == ("L_outer", "L_inner")
    assert i1.has_reuse is True
    assert i1.reuse_operands == ("R4.F32x2.HI_LO.reuse",)
    assert i1.ctrl == ControlWord(wait_mask=1, read_bar=None, write_bar=None, yield_flag=True, stall=1)

    # Instruction 2: tmem[UR6] (even UR6 expands to 64-bit pair (6, 7))
    assert k.insns[2].src_ugprs() == (6, 7)

    # Guards
    assert k.insns[4].guard == "@P0"
    assert k.insns[4].guard_pred() == ("P0", False)
    assert k.insns[5].guard == "@!UP0"
    assert k.insns[5].guard_pred() == ("UP0", True)

    # Nested natural loops detected
    assert len(k.loops) == 1  # both backedges share header idx 1 (L_outer == L_inner)
    assert k.loops[0].header == 1
    assert set(k.loops[0].backedges) == {4, 5}


def test_cfg_nested_loops_and_slowpath_not_a_loop() -> None:
    sass = """
.entry nested_and_slow
    [B------:R-:W-:-:S01] MOV R4, RZ ;
L_outer:
    [B------:R-:W-:-:S01] MOV R5, RZ ;
L_inner:
    [B------:R-:W-:-:S01] IADD3 R5, PT, PT, R5, 0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P0, PT, R5, 0x4, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_inner ;
    [B------:R-:W-:-:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P1, PT, R4, 0x8, PT ;
    [B------:R-:W-:-:S05] @P1 BRA L_outer ;
    [B------:R-:W-:-:S05] @P2 BRA L_slow ;
L_ret:
    [B------:R-:W-:-:S05] EXIT ;
L_slow:
    [B------:R-:W-:-:S01] MOV R8, 0x1 ;
    [B------:R-:W-:-:S05] BRA L_ret ;
    [B------:R-:W-:-:S01] NOP ;
.endentry
"""
    k = parse_frozen_sass(sass, arch="sm_120")[0]
    # L_slow -> L_ret is a backward branch, NOT a loop (L_ret does not dominate L_slow)!
    assert len(k.loops) == 2
    outer = [lp for lp in k.loops if lp.depth == 1][0]
    inner = [lp for lp in k.loops if lp.depth == 2][0]
    assert outer.start == 1 and outer.end == 8
    assert inner.start == 2 and inner.end == 5

    # Window policies
    wins_merged = extract_loop_windows(k, policy="merged", min_insns=2)
    assert [(w.start, w.end) for w in wins_merged] == [(1, 8)]

    wins_inner = extract_loop_windows(k, policy="innermost", min_insns=2)
    assert [(w.start, w.end) for w in wins_inner] == [(2, 5)]

    plan = to_sched_plan({k.name: wins_inner}, arch="sm_120")
    assert plan == {"arch": "sm_120", "kernels": {"nested_and_slow": {"windows": [[2, 5]]}}}


def test_gpr_liveness_peak() -> None:
    sass = """
.entry live_k
    .regcount 32
    [B------:R-:W-:-:S01] MOV R0, 0x1 ;
    [B------:R-:W-:-:S01] MOV R1, 0x2 ;
    [B------:R-:W-:-:S01] MOV R2, 0x3 ;
    [B------:R-:W-:-:S04] IADD3 R3, PT, PT, R0, R1, R2 ;
    [B------:R-:W-:-:S01] STG.E desc[UR4][R10.64], R3 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass, arch="sm_120")[0]
    _li, _lo, peak = compute_gpr_liveness(k)
    # R0, R1, R2 + R10, R11 are simultaneously live before IADD3 (5 regs)
    assert peak == 5


# ---------------------------------------------------------------------------
# 2. Semantic Diff (KernelIR + prof_cubin)
# ---------------------------------------------------------------------------

def test_diff_kernels_and_prof_cubin() -> None:
    before_sass = """
.entry k
    .regcount 64
    [B------:R-:W0:-:S04] LDG.E R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S08] IADD3 R5, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    after_sass = """
.entry k
    .regcount 48
    [B------:R-:W0:Y:S02] LDG.E R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S04] IADD3 R5, PT, PT, R4.reuse, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    kb = parse_frozen_sass(before_sass, arch="sm_120")[0]
    ka = parse_frozen_sass(after_sass, arch="sm_120")[0]
    kd = diff_kernels(kb, ka)
    assert kd.insn_count_delta == 0
    assert kd.stall_delta == -6
    assert kd.yield_delta == 2
    assert kd.reuse_delta == 1
    assert kd.regcount_before == 64 and kd.regcount_after == 48
    assert len(kd.ctrl_changes) == 2
    assert "stalls 17->11 (-6)" in kd.summary()

    prof_b = {
        "name": "k",
        "n": 2,
        "rows": [
            {"opcode": "LDG", "stall": 4, "credits": 2.0, "yield_flag": False, "write_bar": 0, "read_bar": None, "wait_mask": 0},
            {"opcode": "IADD3", "stall": 8, "credits": 1.0, "yield_flag": False, "write_bar": None, "read_bar": None, "wait_mask": 1},
        ],
    }
    prof_a = {
        "name": "k",
        "n": 2,
        "rows": [
            {"opcode": "LDG", "stall": 2, "credits": 2.0, "yield_flag": True, "write_bar": 0, "read_bar": None, "wait_mask": 0},
            {"opcode": "IADD3", "stall": 4, "credits": 1.0, "yield_flag": True, "write_bar": None, "read_bar": None, "wait_mask": 1},
        ],
    }
    pd = diff_prof_cubin(prof_b, prof_a)
    assert pd.stall_delta == -6
    assert pd.credits_delta == 0.0
    assert pd.ctrl_changed_count == 2


# ---------------------------------------------------------------------------
# 3. CubitBridge PyO3 v2 Contract + Offline Behavior
# ---------------------------------------------------------------------------

def test_arch_normalization_and_table_spec() -> None:
    assert canonical_arch("sm120") == "sm_120"
    assert canonical_arch("SM_103A") == "sm_103a"
    assert canonical_arch("100a") == "sm_100a"
    assert canonical_arch("sm121a") == "sm_121a"
    assert table_spec_for_arch("sm_120") == "sm120"
    assert table_spec_for_arch("sm_103a") == "sm103a"


def test_cubit_bridge_v2_mock_contract() -> None:
    selected_tables: list[str] = []
    mock = types.SimpleNamespace()
    mock.select_table = lambda spec: (selected_tables.append(spec), (100, 10))[1]
    mock.current_table = lambda: selected_tables[-1] if selected_tables else "sm120"
    mock.cubin_arch = lambda data: "sm_103a"
    mock.disassemble_frozen = lambda data, kernel=None, allow_arch_mismatch=False: {
        "k_main": ".entry k_main\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    }
    mock.asm_template = lambda text, tmpl, **kw: (b"\x7fELF_OUT", {"ok": True, "kw": kw})
    mock.asm_standalone = lambda text, **kw: (b"\x7fELF_STANDALONE", {"ok": True})
    mock.legality_report = lambda text, **kw: [{"name": "k_main", "hazards": []}]
    mock.legality_diff = lambda seed, cand: {"ok": True, "new_hazards": 0}
    mock.cfg_analyze = lambda text: [
        {
            "name": "k_main",
            "n_insns": 1,
            "tail": 1,
            "indirect_targets": [],
            "blocks": [{"id": 0, "start": 0, "end": 1, "succ": [], "pred": []}],
            "loops": [],
        }
    ]

    bridge = CubitBridge(module=mock)
    assert bridge.available is True
    assert bridge.has_v2_api is True

    dis = bridge.disassemble_frozen(b"\x7fELF_FAKE")
    assert "k_main" in dis
    assert selected_tables == ["sm103a"]

    out_b, rep = bridge.asm_template(dis["k_main"], b"\x7fELF_FAKE", allow_regcount_change=True)
    assert out_b == b"\x7fELF_OUT"
    assert rep["kw"]["allow_regcount_change"] is True

    lrep = bridge.legality_report(dis["k_main"], flow=True)
    ldiff = bridge.legality_diff(lrep[0], lrep[0])
    assert ldiff["ok"] is True

    cfgs = bridge.cfg_analyze(dis["k_main"])
    assert cfgs[0]["name"] == "k_main"


def test_cubit_bridge_offline_graceful_fallback() -> None:
    # Simulate absent cubit module & no CLI fallback
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None

    assert bridge.available is False
    assert bridge.has_v2_api is False

    # Pure-Python cubin_arch & cfg_analyze still work offline!
    cubin_120 = make_minimal_cubin(0x0600_7802)
    assert bridge.cubin_arch(cubin_120) == "sm_120"
    cfgs = bridge.cfg_analyze(".entry t\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n")
    assert cfgs[0]["name"] == "t"

    with pytest.raises(CubitUnavailableError):
        bridge.asm_standalone(".entry t\n    EXIT ;\n.endentry\n")


# ---------------------------------------------------------------------------
# 4. Fatbin, ELF64, Wheel (.whl), and .nvlop Container Extraction
# ---------------------------------------------------------------------------

def test_detect_cubin_arch_cuda12_and_cuda13() -> None:
    assert detect_cubin_arch(make_minimal_cubin(0x0600_7802, abi13=True)) == "sm_120"
    assert detect_cubin_arch(make_minimal_cubin(0x0600_6702, abi13=True)) == "sm_103a"
    assert detect_cubin_arch(make_minimal_cubin(0x0600_640A, abi13=True)) == "sm_100a"
    assert detect_cubin_arch(make_minimal_cubin(0x0600_7902, abi13=True)) == "sm_121a"
    # CUDA 12 ABI e_flags
    assert detect_cubin_arch(make_minimal_cubin(0x0078_0578, abi13=False)) == "sm_120"
    assert detect_cubin_arch(make_minimal_cubin(0x0064_0D64, abi13=False)) == "sm_100a"
    assert detect_cubin_arch(make_minimal_cubin(0x0067_0D67, abi13=False)) == "sm_103a"


def test_fatbin_extract_cubin_elf_so_zlib_whl_and_nvlop(tmp_path: Path) -> None:
    cubin_120 = make_minimal_cubin(0x0600_7802, b"\x11" * 32)
    cubin_103 = make_minimal_cubin(0x0600_6702, b"\x22" * 48)

    # Direct .cubin
    p_cubin = tmp_path / "k120.cubin"
    p_cubin.write_bytes(cubin_120)
    res_cubin = extract_cubins(p_cubin)
    assert len(res_cubin) == 1
    assert res_cubin[0].arch == "sm_120"
    assert res_cubin[0].sha256 == hashlib.sha256(cubin_120).hexdigest()
    assert res_cubin[0].size == len(cubin_120)

    # Host ELF64 .so with .nv_fatbin holding uncompressed SM120 + PTX (ignored) + zlib-compressed SM103a
    z_cubin_103 = zlib.compress(cubin_103)
    fb = make_fatbin_container([
        (FATBIN_KIND_ELF, 120, cubin_120, 0, 0),
        (FATBIN_KIND_PTX, 120, b".version 8.8\n.target sm_120\n", 0, 0),
        (FATBIN_KIND_ELF, 103, z_cubin_103, FATBIN_FLAG_COMPRESSED_ZLIB, len(cubin_103)),
    ])
    so_bytes = make_host_elf_with_fatbin(fb, ".nv_fatbin")
    p_so = tmp_path / "libtest.so"
    p_so.write_bytes(so_bytes)

    res_so = extract_cubins(p_so)
    assert len(res_so) == 2
    assert [c.arch for c in res_so] == ["sm_120", "sm_103a"]
    assert res_so[0].data == cubin_120
    assert res_so[1].data == cubin_103
    assert res_so[0].offset > 0

    # .nvlop JSON package
    raw_sass = b"\xaa\xbb" * 16
    nvlop_bytes = make_nvlop_json(raw_sass, name="op_gemm", arch="sm_103a", max_regs=168)
    p_nvlop = tmp_path / "op_gemm.nvlop"
    p_nvlop.write_bytes(nvlop_bytes)
    res_nvlop = extract_cubins(p_nvlop)
    assert len(res_nvlop) == 1
    assert res_nvlop[0].kind == "nvlop"
    assert res_nvlop[0].arch == "sm_103a"
    assert res_nvlop[0].data == raw_sass
    assert res_nvlop[0].manifest is not None
    assert res_nvlop[0].manifest["max_regs"] == 168

    # Corrupt .nvlop SHA-256 fails closed
    p_bad_nvlop = tmp_path / "bad.nvlop"
    p_bad_nvlop.write_bytes(make_nvlop_json(raw_sass, corrupt_sha=True))
    with pytest.raises(FatbinError, match="SHA-256 mismatch"):
        extract_cubins(p_bad_nvlop)

    # .whl ZIP archive containing .so + .cubin + .nvlop
    p_whl = tmp_path / "pkg-2.0.0-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(p_whl, "w") as zf:
        zf.writestr("pkg/libtest.so", so_bytes)
        zf.writestr("pkg/extra.cubin", cubin_103)
        zf.writestr("pkg/tasklet.nvlop", nvlop_bytes)
        zf.writestr("pkg/__init__.py", "# ignored")

    res_whl = extract_cubins(p_whl)
    assert len(res_whl) == 4
    assert [c.kind for c in res_whl] == ["cubin", "cubin", "cubin", "nvlop"]
    assert any("pkg/libtest.so::.nv_fatbin" in c.member_name for c in res_whl)


def test_fatbin_compressed_zstd_and_lz4_clean_error_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    from sasskit.backend import fatbin as fatbin_mod

    real_import = importlib.import_module

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name in ("compression.zstd", "zstandard", "zstd", "lz4.block", "lz4.frame"):
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(fatbin_mod, "_load_libzstd", lambda: None)

    # zstd-flagged member
    fb_zstd = make_fatbin_container([
        (FATBIN_KIND_ELF, 103, ZSTD_MAGIC + b"\x00\x01\x02\x03", FATBIN_FLAG_COMPRESSED_ZSTD, 256),
    ])
    p_zstd = tmp_path / "zstd.fatbin"
    p_zstd.write_bytes(fb_zstd)
    with pytest.raises(FatbinDecompressionError, match="zstd"):
        extract_cubins(p_zstd)

    # lz4-flagged member
    fb_lz4 = make_fatbin_container([
        (FATBIN_KIND_ELF, 120, b"\x10\x20\x30\x40", FATBIN_FLAG_COMPRESSED_LZ4, 256),
    ])
    p_lz4 = tmp_path / "lz4.fatbin"
    p_lz4.write_bytes(fb_lz4)
    with pytest.raises(FatbinDecompressionError, match="LZ4"):
        extract_cubins(p_lz4)


# ---------------------------------------------------------------------------
# 5. Regression Tests: Operand Predicates, STSM/LDTM/STTM/UR Pairs, CUDA 13
#    0x8000 ZSTD via ctypes libzstd.so.1, and CubitBridge Table Discovery
# ---------------------------------------------------------------------------

def test_ir_branch_preds_upreds_stsm_ldtm_sttm_and_ur_pairs() -> None:
    sass = """
.target sm_103a
.entry ir_regressions
    [B------:R-:W-:Y:S11] LOP3.LUT P0, R8, R8, 0x1, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S05] BRA !P0, L_target ;
    [B------:R-:W-:Y:S09] UISETP.LT.U32.AND UP2, UPT, UR9, UR25, UPT ;
    [B------:R-:W-:Y:S05] BRA.U UP2, L_target ;
    [B------:R-:W-:Y:S05] BRA.U !UP4, L_diag ;
    [B------:R-:W-:Y:S01] UPLOP3.LUT UP1, UPT, UP2, UP3, UPT, 0x80, 0x0 ;
    [B------:R-:W-:Y:S01] VOTEU.ANY UP0, P1 ;
    [B------:R-:W1:Y:S02] UTCATOMSWS.FIND_AND_SET UP0, UR4, UR4 ;
    [B------:R-:W1:Y:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x90 ;
    [B------:R-:W0:Y:S02] SYNCS.PHASECHK.TRANS64.TRYWAIT P4, [UR33], R7 ;
    [B------:R0:W-:Y:S01] STSM.16.MT88.4 [R0], R24 ;
    [B------:R0:W-:Y:S01] STSM.16.M88.2 [R2], R28 ;
    [B------:R0:W-:Y:S01] STSM.16.M88.1 [R3], R30 ;
    [B------:R-:W1:Y:S02] LDTM.x32 R108, tmem[UR7] ;
    [B------:R-:W1:Y:S02] LDTM.F32.MAX.STAT.x32 R108, R140, tmem[UR6] ;
    [B------:R1:W-:Y:S01] STTM.x32 tmem[UR0], R64 ;
    [B------:R-:W-:Y:S01] UIADD3.64 UR38, UPT, UPT, UR50, 0x480, URZ ;
    [B------:R-:W-:Y:S04] UIMAD.WIDE.U32 UR4, UR5, UR6, UR10 ;
    [B------:R2:W-:Y:S01] UTMALDG.4D [UR32], [UR14], desc[UR16] ;
    [B------:R1:W-:Y:S01] UTMASTG.4D [UR16], [UR22] ;
    [B------:R1:W-:Y:S01] UTMAREDG.4D.ADD [UR48], [UR22] ;
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
L_target:
L_diag:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass, arch="sm_103a")[0]
    ins = k.insns

    # BRA !P0 operand 0 captured in src_preds()
    assert ins[0].dst_preds() == (0,)
    assert ins[1].src_preds() == (0,)

    # BRA.U UP2 and BRA.U !UP4 captured in src_upreds(); dst UP excluded for upred-def ops
    assert ins[2].dst_upreds() == (2,)
    assert ins[2].src_upreds() == ()
    assert ins[3].src_upreds() == (2,)
    assert ins[4].src_upreds() == (4,)
    assert ins[5].dst_upreds() == (1,)
    assert ins[5].src_upreds() == (2, 3)
    assert ins[6].dst_upreds() == (0,)
    assert ins[6].src_upreds() == ()
    assert ins[6].dst_preds() == ()
    assert ins[6].src_preds() == (1,)
    assert ins[7].dst_upreds() == (0,)
    assert ins[7].src_upreds() == ()
    assert ins[8].dst_upreds() == (0,)
    assert ins[8].src_upreds() == ()
    assert ins[9].dst_preds() == (4,)
    assert ins[9].src_preds() == ()
    assert ins[9].src_upreds() == ()

    # STSM vector widths (.4 / .2 / .1)
    assert ins[10].src_gprs() == (0, 24, 25, 26, 27)
    assert ins[11].src_gprs() == (2, 28, 29)
    assert ins[12].src_gprs() == (3, 30)

    # LDTM.x32 (odd UR7 stays single; 2-dest .STAT with even UR6 expands pair + stat dst)
    assert ins[13].dst_gprs() == tuple(range(108, 140))
    assert ins[13].src_ugprs() == (7,)
    assert ins[14].dst_gprs() == tuple(range(108, 140)) + (140,)
    assert ins[14].src_ugprs() == (6, 7)

    # STTM.x32 (even UR0 expands pair; R64..R95)
    assert ins[15].src_gprs() == tuple(range(64, 96))
    assert ins[15].src_ugprs() == (0, 1)

    # 64-bit uniform pairs: UIADD3.64, UIMAD.WIDE addend only, TMA [URk]/desc[URk], gdesc/tmem
    assert ins[16].src_ugprs() == (50, 51)
    assert ins[17].src_ugprs() == (5, 6, 10, 11)
    assert ins[18].src_ugprs() == (32, 33, 14, 15, 16, 17)
    assert ins[19].src_ugprs() == (16, 17, 22, 23)
    assert ins[20].src_ugprs() == (48, 49, 22, 23)
    assert ins[21].src_ugprs() == (4, 5, 8, 9, 10, 11, 12)


def test_fatbin_cuda13_0x8000_zstd_extract_and_patch_via_libzstd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import struct
    from sasskit.backend import fatbin as fatbin_mod
    from sasskit.backend.fatbin import (
        FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13,
        compress_zstd,
    )
    from sasskit.backend.patcher import patch_binary

    if fatbin_mod._load_libzstd() is None:
        pytest.skip("system libzstd.so.1 not installed in this environment")

    # Force pure ctypes libzstd.so.1 path (disable Python zstd modules)
    real_import = importlib.import_module

    def no_py_zstd(name: str, *args: object, **kwargs: object) -> object:
        if name in ("compression.zstd", "zstandard", "zstd"):
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_py_zstd)

    cubin_orig = make_minimal_cubin(0x0600_6702, b"\xaa" * 128)
    cubin_repl = make_minimal_cubin(0x0600_6702, b"\xbb" * 192)
    z_orig = compress_zstd(cubin_orig, level=3)
    assert z_orig.startswith(ZSTD_MAGIC)

    # Build a CUDA 13 0x8000 ZSTD-flagged fatbin inside a host ELF .so
    cuda13_flags = FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13 | 0x11
    fb = make_fatbin_container([
        (FATBIN_KIND_ELF, 103, z_orig, cuda13_flags, len(cubin_orig)),
    ])
    so_path = tmp_path / "cuda13_zstd.so"
    so_path.write_bytes(make_host_elf_with_fatbin(fb, ".nv_fatbin"))

    extracted = extract_cubins(so_path)
    assert len(extracted) == 1
    assert extracted[0].arch == "sm_103a"
    assert extracted[0].data == cubin_orig

    # Round-trip patch_binary preserving the 0x8000 flag and re-extracting cleanly!
    out_so = tmp_path / "cuda13_zstd_patched.so"
    report = patch_binary(so_path, {extracted[0].sha256: cubin_repl}, out_so)
    assert report.replacements_applied == 1
    assert report.verified_roundtrip is True

    re_extracted = extract_cubins(out_so)
    assert len(re_extracted) == 1
    assert re_extracted[0].data == cubin_repl

    # Verify the patched member header preserved the 0x8000 CUDA 13 ZSTD flag
    patched_bytes = out_so.read_bytes()
    fb_pos = patched_bytes.index(struct.pack("<I", 0xBA55ED50))
    _m, _v, hsz, _fsz = struct.unpack_from("<IHHQ", patched_bytes, fb_pos)
    hdr_fields = struct.unpack_from("<HHIQIIHHIIIQQQ", patched_bytes, fb_pos + hsz)
    patched_flags = hdr_fields[11]
    assert patched_flags == cuda13_flags


def test_cubit_bridge_table_dirs_and_legality_report_autoload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sasskit.backend.cubit_bridge import _candidate_table_dirs

    # Verify standard b300-stack fallback table dirs are searched
    cands = _candidate_table_dirs(None)
    assert Path("/b300-stack/cubit/tables") in cands
    assert Path("/models/b300-stack/cubit/tables") in cands

    # Verify legality_report auto-resolves dep_latency_<arch>.json when dep_table is None
    fake_tbl = tmp_path / "dep_latency_sm103a.json"
    fake_tbl.write_text('{"arch": "sm_103a", "defaults": {"data": 5}, "cells": []}', encoding="utf-8")
    monkeypatch.setenv("CUBIT_TABLES_DIR", str(tmp_path))

    seen_dep_tables: list[str | None] = []
    mock = types.SimpleNamespace()
    mock.select_table = lambda spec: (10, 1)
    mock.current_table = lambda: "sm103a"

    def fake_legality(text: str, *, config=None, flow=True, dep_table=None):
        seen_dep_tables.append(dep_table)
        return [{"kernel": "k", "dep": {"below_cell": 0}}]

    mock.legality_report = fake_legality

    bridge = CubitBridge(module=mock)
    res = bridge.legality_report(".entry k\n    EXIT ;\n.endentry\n", arch="sm_103a")
    assert res and seen_dep_tables == [str(fake_tbl)]

