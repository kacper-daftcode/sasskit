"""End-to-end CLI tests covering all `sasskit` v2 subcommands.

Exercises the installed `sasskit` console script (or `python -m sasskit` fallback)
via subprocess alongside direct `sasskit.cli.main([...])` checks:
1. `sasskit audit` (real SM120 `.cubin` + `.sass`)
2. `sasskit rewrite` (`reuse-inject` -> `.sass` / `.cubin` + `--json`)
3. `sasskit tune --executor cpu-only` (Stage 1 portfolio + `--cert` JSON + output cubin)
4. `sasskit build-nvlop` (builds, repairs intentionally broken `sm_103a` tasklet via live `nvl-verify`, signs Ed25519 `.nvlop`, verifies package)
5. `sasskit forge extract` + `sasskit forge compile` (`cubit ra --mode full` -> standalone SM120 `.cubin`)
6. `sasskit store register` / `list` / `verify` / `captured`
7. `sasskit patch` (raw cubin replacement + verified roundtrip)
8. `sasskit fleet-watch` (synthetic flight ring + captured store -> prioritized JSON queue)
9. `sasskit harvest-laws` (live `nvl_harvest_sm103a_profile.json` -> valid TOML + fail-closed tamper check)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.fatbin import ELF_MAGIC, detect_cubin_arch
from sasskit.backend.nvl_bridge import (
    NvlVerifyError,
    default_verify_tables,
    find_nvl_verify_bin,
    keygen,
)
from sasskit.cli import main as cli_main
from sasskit.deploy.fleet_watch import (
    FLIGHT_ENTRY_FMT,
    NVL_FE_RCU_SWAP,
    NVL_FE_TILE_DONE,
)
from sasskit.forge.symbolic import SymbolicRegs
from sasskit.ir.model import ControlWord
from sasskit.nvlop import (
    NvlopBuildConfig,
    build_tasklet_sass,
    pack_ctrl_hi,
    pack_word_u64,
    unpack_word_u64,
    verify_nvlop_package,
)


def _resolve_cli_cmd() -> list[str]:
    """Resolve the `sasskit` CLI command dynamically without hardcoded host paths."""
    venv_bin = Path(sys.executable).resolve().parent / "sasskit"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return [str(venv_bin)]
    on_path = shutil.which("sasskit")
    if on_path:
        return [on_path]
    return [sys.executable, "-m", "sasskit"]


def _resolve_harvest_b300_json() -> Path | None:
    """Locate optional external B300 `nvl-harvest` fixture if available on disk."""
    candidates: list[Path] = []
    env_val = os.environ.get("SASSKIT_TEST_HARVEST_B300_JSON")
    if env_val:
        candidates.append(Path(env_val))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root.parent / "nvl-os" / "tools" / "nvl_harvest_sm103a_profile.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _run_cli(args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Execute the resolved `sasskit` CLI binary (or `python -m sasskit` fallback)."""
    cmd = [*_resolve_cli_cmd(), *args]
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)


def _make_sm120_cubin(bridge: CubitBridge, *, const_u32: int = 0x12345678, name: str = "cli_sm120_k") -> bytes:
    """Assemble a genuine standalone SM120 cubin with a counted ALU loop via `cubit`."""
    sass = (
        f".entry {name}\n"
        "    .reg R0-R15\n"
        "    .param ptr out offset=0x0\n"
        "    .param u32 iters offset=0x8\n"
        "    S2R R0, SR_TID.X ;\n"
        "    LDCU.64 UR4, c[0x0][0x358] ;\n"
        "    LDC.64 R2, c[0x0][0x380] ;\n"
        "    LDC R6, c[0x0][0x388] ;\n"
        f"    MOV R8, 0x{const_u32:08x} ;\n"
        "    MOV R7, RZ ;\n"
        "L_loop:\n"
        "    IADD3 R8, PT, PT, R8, 0x7, RZ ;\n"
        "    LOP3.LUT R8, R8, 0x5a5a, R0, 0x96, !PT ;\n"
        "    IADD3 R7, PT, PT, R7, 0x1, RZ ;\n"
        "    ISETP.LT.U32.AND P0, PT, R7, R6, PT ;\n"
        "    @P0 BRA L_loop ;\n"
        "    IMAD.WIDE.U32 R2, R0, 0x4, R2 ;\n"
        "    STG.E desc[UR4][R2.64], R8 ;\n"
        "    EXIT ;\n"
        ".endentry\n"
    )
    cubin, _meta = bridge.asm_standalone(sass, arch="sm_120")
    assert cubin[:4] == ELF_MAGIC
    assert detect_cubin_arch(cubin) == "sm_120"
    return cubin


# ---------------------------------------------------------------------------
# 0. Help / Version / Zero Stubs Smoke Check
# ---------------------------------------------------------------------------


def test_cli_help_lists_all_9_subcommands_with_zero_stubs() -> None:
    proc = _run_cli(["--help"])
    assert proc.returncode == 0, proc.stderr
    for sub in (
        "audit",
        "rewrite",
        "tune",
        "graph",
        "build-nvlop",
        "forge",
        "patch",
        "store",
        "fleet-watch",
        "harvest-laws",
    ):
        assert sub in proc.stdout
    assert "52-rule" in proc.stdout
    assert "31-rule" not in proc.stdout
    assert "scheduled for Wave 2+" not in proc.stdout


# ---------------------------------------------------------------------------
# 1. sasskit audit (Real SM120 cubin)
# ---------------------------------------------------------------------------


def test_cli_e2e_audit_real_sm120_cubin(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")

    cubin_path = tmp_path / "real_sm120.cubin"
    cubin_path.write_bytes(_make_sm120_cubin(bridge, name="audit_target_k"))

    proc = _run_cli(["audit", str(cubin_path), "--arch", "auto", "--json"])
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout)
    assert rep["schema_version"] == "sasskit-audit-1"
    assert rep["arch"] == "sm_120"
    assert rep["kernels_audited"] == ["audit_target_k"]
    assert "audit_target_k" in rep["plans"]


# ---------------------------------------------------------------------------
# 2. sasskit rewrite (`reuse-inject` -> `.sass` & `.cubin` + `--json`)
# ---------------------------------------------------------------------------


def test_cli_e2e_rewrite_reuse_inject(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")

    in_sass = tmp_path / "reuse_in.frozen.sass"
    in_sass.write_text(
        ".entry reuse_cli_k\n"
        "    .regcount 32\n"
        "    [B------:R-:W-:-:S06] FFMA R10, R4.reuse, R5, R10 ;\n"
        "    [B------:R-:W-:Y:S06] FFMA R11, R4, R6, R11 ;\n"
        "    [B------:R-:W-:Y:S06] FFMA R12, R4, R7, R12 ;\n"
        "    [B------:R-:W-:Y:S06] FFMA R13, R4, R8, R13 ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n",
        encoding="utf-8",
    )

    out_sass = tmp_path / "reuse_out.frozen.sass"
    proc = _run_cli([
        "rewrite",
        str(in_sass),
        "--arch",
        "sm_120",
        "--passes",
        "reuse-inject",
        "-o",
        str(out_sass),
        "--json",
    ])
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["schema_version"] == "sasskit-rewrite-1"
    assert summary["arch"] == "sm_120"
    assert summary["kernel_name"] == "reuse_cli_k"
    assert summary["changed"] is True
    assert summary["applied_passes"] == 1
    assert summary["rolled_back_passes"] == 0
    assert summary["total_sites_applied"] >= 1
    assert out_sass.is_file()
    rewritten_txt = out_sass.read_text(encoding="utf-8")
    assert "[B------:R-:W-:Y:S06] FFMA R10, R4.reuse" in rewritten_txt
    assert "FFMA R11, R4.reuse" in rewritten_txt

    # Also verify writing directly to a `.cubin` artifact via `-o out.cubin`
    out_cubin = tmp_path / "reuse_out.cubin"
    rc_cubin = cli_main([
        "rewrite",
        str(in_sass),
        "--arch",
        "sm_120",
        "--passes",
        "reuse-inject",
        "-o",
        str(out_cubin),
    ])
    assert rc_cubin == 0
    cubin_bytes = out_cubin.read_bytes()
    assert cubin_bytes[:4] == ELF_MAGIC
    assert detect_cubin_arch(cubin_bytes) == "sm_120"


# ---------------------------------------------------------------------------
# 3. sasskit tune --executor cpu-only (Stage 1 portfolio + cert JSON)
# ---------------------------------------------------------------------------


def test_cli_e2e_tune_cpu_only(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")

    in_cubin = tmp_path / "seed_sm120.cubin"
    in_cubin.write_bytes(_make_sm120_cubin(bridge, name="tune_cli_k"))
    out_cubin = tmp_path / "tuned_sm120.cubin"
    cert_json = tmp_path / "tune_cert.json"

    proc = _run_cli([
        "tune",
        str(in_cubin),
        "-k",
        "tune_cli_k",
        "--arch",
        "sm_120",
        "--executor",
        "cpu-only",
        "--power-mode",
        "iso-clock",
        "--top-k",
        "4",
        "-o",
        str(out_cubin),
        "--cert",
        str(cert_json),
    ])
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_cubin.is_file()
    assert out_cubin.read_bytes()[:4] == ELF_MAGIC
    assert cert_json.is_file()

    cert = json.loads(cert_json.read_text(encoding="utf-8"))
    assert cert["schema_version"] == "sasskit-tune-1"
    assert cert["kernel_name"] == "tune_cli_k"
    assert cert["arch"] == "sm_120"
    assert cert["accepted"] is True
    assert cert["stage1_passed"] >= 1
    assert cert["stage2_passed"] == 0
    assert cert["silicon_evaluated"] == 0
    assert cert["best_cert"] is not None
    assert cert["best_cert"]["accepted"] is True


# ---------------------------------------------------------------------------
# 4. sasskit build-nvlop (Build + Fix broken sm_103a tasklet via live nvl-verify + Ed25519 sign)
# ---------------------------------------------------------------------------


def test_cli_e2e_build_nvlop_repairs_broken_tasklet_and_signs(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    try:
        find_nvl_verify_bin()
        default_verify_tables()
    except NvlVerifyError as exc:
        pytest.skip(f"Requires live `nvl-verify` binary and tables: {exc}")

    # Case A: Intentionally broken sm_103a `.sass` tasklet:
    # - `S01` on IADD3 -> V4_SILICON_STALL_FLOOR before ISETP
    # - `S12` on ISETP -> V4_GUARDED_ATOMIC_FLOOR (needs S13) before @P0 ATOMS
    # - `EXIT ;` -> lowered to RET.ABS.NODEC R20 0x0 with wait_mask=0x3F
    # - trailing `NOP ;` -> stripped cleanly
    broken_sass = tmp_path / "broken_tasklet.sass"
    broken_sass.write_text(
        ".entry broken_cli_op\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S01] IADD3 R8, PT, PT, R4, R5, RZ ;\n"
        "    [B------:R-:W-:-:S12] ISETP.LT.U32.AND P0, PT, R8, R5, PT ;\n"
        "    [B------:R-:W-:-:S04] @P0 ATOMS.ADD RZ, [R6], R7 ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        "    [B------:R-:W-:-:S01] NOP ;\n"
        ".endentry\n",
        encoding="utf-8",
    )

    kp = keygen()
    key_file = tmp_path / "ed25519_key.json"
    key_file.write_text(json.dumps(kp), encoding="utf-8")
    out_nvlop = tmp_path / "broken_cli_op.nvlop"

    proc = _run_cli([
        "build-nvlop",
        str(broken_sass),
        "--symbol",
        "broken_cli_op",
        "--name",
        "op_repaired_cli_v1",
        "--arch",
        "sm_103a",
        "--max-regs",
        "128",
        "--ret-mode",
        "abs",
        "--sign-key",
        str(key_file),
        "-o",
        str(out_nvlop),
        "--json",
    ])
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_nvlop.is_file()

    rep = json.loads(proc.stdout)
    assert rep["ok"] is True
    assert rep["fix"]["ok"] is True
    assert rep["fix"]["rounds"] >= 1
    fixed_rules = {s["rule"] for s in rep["fix"]["steps"]}
    assert "V4_GUARDED_ATOMIC_FLOOR" in fixed_rules
    assert rep["verdict"]["verify_pkg_ok"] is True
    assert rep["verdict"]["pubkey_hex"] == kp["pubkey_hex"]

    # Independent verification of emitted `.nvlop` via live `nvl-verify --verify-pkg --trusted-pubkey`
    verify_rep = verify_nvlop_package(out_nvlop, trusted_pubkey_hex=kp["pubkey_hex"])
    assert verify_rep["ok"] is True
    assert verify_rep["signature_valid"] is True
    assert verify_rep["pubkey_trusted"] is True
    assert verify_rep["sha256_valid"] is True
    assert verify_rep["verifier"]["ok"] is True

    # Case B: Raw 128-bit `.sass.bin` carrying ALL 3 violations (OPEX + RET wait_mask + GUARDED_ATOMIC_FLOOR)
    clean_built = build_tasklet_sass(
        ".entry raw3\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S05] IADD3 R8, PT, PT, R4, R5, RZ ;\n"
        "    [B------:R-:W-:-:S13] ISETP.LT.U32.AND P0, PT, R8, R5, PT ;\n"
        "    [B------:R-:W-:-:S04] @P0 ATOMS.ADD RZ, [R6], R7 ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n",
        NvlopBuildConfig(name="raw3", arch="sm_103a", max_regs=128, ret_mode="abs"),
        bridge=bridge,
    )
    corrupted = bytearray(clean_built.raw_sass)
    lo0, hi0 = unpack_word_u64(corrupted, 0)
    pack_word_u64(corrupted, 0, lo0, pack_ctrl_hi(hi0, ControlWord(wait_mask=0, stall=13, yield_flag=True)))
    lo1, hi1 = unpack_word_u64(corrupted, 1)
    pack_word_u64(corrupted, 1, lo1, pack_ctrl_hi(hi1, ControlWord(wait_mask=0, stall=12, yield_flag=False)))
    lo3, hi3 = unpack_word_u64(corrupted, 3)
    pack_word_u64(corrupted, 3, lo3, pack_ctrl_hi(hi3, ControlWord(wait_mask=0, stall=5, yield_flag=False)))

    raw_bin = tmp_path / "broken_3viol.sass.bin"
    raw_bin.write_bytes(bytes(corrupted))
    out_nvlop_raw = tmp_path / "raw3_repaired.nvlop"

    proc_raw = _run_cli([
        "build-nvlop",
        str(raw_bin),
        "--name",
        "op_raw3_repaired",
        "--arch",
        "sm_103a",
        "--max-regs",
        "128",
        "--ret-mode",
        "abs",
        "--sign-key",
        kp["seed_hex"],
        "-o",
        str(out_nvlop_raw),
        "--json",
    ])
    assert proc_raw.returncode == 0, f"stdout={proc_raw.stdout}\nstderr={proc_raw.stderr}"
    rep_raw = json.loads(proc_raw.stdout)
    raw_rules = {s["rule"] for s in rep_raw["fix"]["steps"]}
    assert {"V3_RET_WAIT_MASK", "V4_OPEX_STALL_YIELD", "V4_GUARDED_ATOMIC_FLOOR"}.issubset(raw_rules)
    assert verify_nvlop_package(out_nvlop_raw, trusted_pubkey_hex=kp["pubkey_hex"])["ok"] is True

    # Case C: Fail-closed rejection on forbidden constant-bank read (V2_CONST_BANK_VIOLATION)
    forbidden = tmp_path / "forbidden_const.sass"
    forbidden.write_text(
        ".entry bad_const\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] LDC R4, c[0x0][0x380] ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n",
        encoding="utf-8",
    )
    proc_bad = _run_cli([
        "build-nvlop",
        str(forbidden),
        "--arch",
        "sm_103a",
        "-o",
        str(tmp_path / "should_not_exist.nvlop"),
    ])
    assert proc_bad.returncode != 0
    assert not (tmp_path / "should_not_exist.nvlop").exists()


# ---------------------------------------------------------------------------
# 5. sasskit forge extract + sasskit forge compile
# ---------------------------------------------------------------------------


def test_cli_e2e_forge_extract_and_compile(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")

    # 5a. `sasskit forge extract` on real SM120 cubin -> SPEC.json
    in_cubin = tmp_path / "loop_src.cubin"
    in_cubin.write_bytes(_make_sm120_cubin(bridge, name="forge_extract_k"))
    spec_json = tmp_path / "loop_spec.json"

    proc_ext = _run_cli([
        "forge",
        "extract",
        str(in_cubin),
        "-k",
        "forge_extract_k",
        "--loop",
        "0",
        "--arch",
        "sm_120",
        "-o",
        str(spec_json),
    ])
    assert proc_ext.returncode == 0, f"stdout={proc_ext.stdout}\nstderr={proc_ext.stderr}"
    assert spec_json.is_file()
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    assert spec["schema_version"] == "sasskit-forge-contract-1"
    assert spec["kernel_name"] == "forge_extract_k"
    assert spec["arch"] == "sm_120"
    assert spec["loop_idx"] == 0
    assert spec["body_end"] > spec["body_start"]
    assert "// FORGE_LOOP_BEGIN" in spec["template_sass"]
    assert "// FORGE_LOOP_END" in spec["template_sass"]

    # 5b. `sasskit forge compile` (`cubit ra --mode full` -> standalone SM120 cubin!)
    regs = SymbolicRegs()
    tid = regs.r(name="tid")
    desc = regs.ur(width=2, name="desc")
    out_ptr = regs.r(width=2, name="out_ptr")
    iters = regs.r(name="iters")
    out_addr = regs.r(width=2, name="out_addr")
    acc = regs.r(name="acc")
    idx = regs.r(name="idx")
    p_cond = regs.p(name="cond")

    sym_sass = tmp_path / "symbolic_sm120.sass"
    sym_sass.write_text(
        "\n".join([
            ".entry sym_cli_kernel",
            f"    {regs.reg_directive(full_range=True)}",
            "    .param u64 out",
            "    .param u32 iters",
            f"    S2R {tid}, SR_TID.X ;",
            f"    LDCU.64 {desc}, c[0x0][0x358] ;",
            f"    LDC.64 {out_ptr}, c[0x0][0x380] ;",
            f"    LDC {iters}, c[0x0][0x388] ;",
            f"    IMAD.WIDE.U32 {out_addr}, PT, {tid}, 0x4, {out_ptr} ;",
            f"    MOV {acc}, RZ ;",
            f"    MOV {idx}, RZ ;",
            "L_sym:",
            f"    IADD3 {acc}, PT, PT, {acc}, 0x9, RZ ;",
            f"    IADD3 {idx}, PT, PT, {idx}, 0x1, RZ ;",
            f"    ISETP.LT.U32.AND {p_cond}, PT, {idx}, {iters}, PT ;",
            f"    @{p_cond} BRA L_sym ;",
            f"    STG.E desc[{desc}][{out_addr.b64}], {acc} ;",
            "    EXIT ;",
            ".endentry",
            "",
        ]),
        encoding="utf-8",
    )

    out_cubin = tmp_path / "sym_cli_kernel.cubin"
    proc_cmp = _run_cli([
        "forge",
        "compile",
        str(sym_sass),
        "--arch",
        "sm_120",
        "-o",
        str(out_cubin),
        "--json",
    ])
    assert proc_cmp.returncode == 0, f"stdout={proc_cmp.stdout}\nstderr={proc_cmp.stderr}"
    cmp_rep = json.loads(proc_cmp.stdout)
    assert cmp_rep["ok"] is True
    assert cmp_rep["arch"] == "sm_120"
    assert cmp_rep["regcount"] is not None and cmp_rep["regcount"] % 8 == 0
    assert out_cubin.is_file()
    raw_out = out_cubin.read_bytes()
    assert raw_out[:4] == ELF_MAGIC
    assert detect_cubin_arch(raw_out) == "sm_120"

    # Also test `--no-share` flag end-to-end
    out_noshare = tmp_path / "sym_cli_noshare.cubin"
    proc_ns = _run_cli([
        "forge",
        "compile",
        str(sym_sass),
        "--arch",
        "sm_120",
        "--no-share",
        "-o",
        str(out_noshare),
    ])
    assert proc_ns.returncode == 0, proc_ns.stderr
    assert out_noshare.read_bytes()[:4] == ELF_MAGIC


# ---------------------------------------------------------------------------
# 6. sasskit store register / list / verify / captured
# ---------------------------------------------------------------------------


def test_cli_e2e_store_register_list_verify_captured(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")

    store_dir = tmp_path / "store"
    orig_cubin = tmp_path / "orig.cubin"
    opt_cubin = tmp_path / "opt.cubin"
    cert_file = tmp_path / "cert.json"

    orig_bytes = _make_sm120_cubin(bridge, const_u32=0x11111111, name="store_k")
    opt_bytes = _make_sm120_cubin(bridge, const_u32=0x22222222, name="store_k")
    orig_cubin.write_bytes(orig_bytes)
    opt_cubin.write_bytes(opt_bytes)
    cert_file.write_text(json.dumps({"accepted": True, "abba": {"speedup": 1.18}}), encoding="utf-8")

    # 6a. register
    p_reg = _run_cli([
        "store",
        "register",
        str(orig_cubin),
        str(opt_cubin),
        "--store",
        str(store_dir),
        "--arch",
        "sm_120",
        "--kernel",
        "store_k",
        "--sm-slice",
        "0",
        "--cert",
        str(cert_file),
        "--json",
    ])
    assert p_reg.returncode == 0, p_reg.stderr
    reg_entry = json.loads(p_reg.stdout)
    assert reg_entry["orig_sha256"] == hashlib.sha256(orig_bytes).hexdigest()
    assert reg_entry["opt_sha256"] == hashlib.sha256(opt_bytes).hexdigest()
    assert reg_entry["arch"] == "sm_120"
    assert reg_entry["kernel_name"] == "store_k"
    assert reg_entry["speedup"] == pytest.approx(1.18)

    # 6b. list
    p_ls = _run_cli(["store", "list", "--store", str(store_dir), "--json"])
    assert p_ls.returncode == 0, p_ls.stderr
    entries = json.loads(p_ls.stdout)
    assert len(entries) == 1
    assert entries[0]["kernel_name"] == "store_k"

    # 6c. verify (clean PASS)
    p_ver = _run_cli(["store", "verify", "--store", str(store_dir), "--json"])
    assert p_ver.returncode == 0, p_ver.stderr
    ver_rep = json.loads(p_ver.stdout)
    assert ver_rep["ok"] is True
    assert ver_rep["errors"] == []

    # 6d. captured (populate synthetic captured cubin + events.jsonl)
    cap_dir = store_dir / "captured"
    cap_dir.mkdir(parents=True, exist_ok=True)
    cap_bytes = _make_sm120_cubin(bridge, const_u32=0x33333333, name="cap_k")
    cap_sha = hashlib.sha256(cap_bytes).hexdigest()
    (cap_dir / f"{cap_sha}.cubin").write_bytes(cap_bytes)
    (cap_dir / "events.jsonl").write_text(
        json.dumps({"sha256": cap_sha, "size": len(cap_bytes), "api": "cuModuleLoadData", "pid": 4242, "ts_ns": 1000})
        + "\n",
        encoding="utf-8",
    )

    p_cap = _run_cli(["store", "captured", "--store", str(store_dir), "--json"])
    assert p_cap.returncode == 0, p_cap.stderr
    caps = json.loads(p_cap.stdout)
    assert len(caps) == 1
    assert caps[0]["sha256"] == cap_sha
    assert caps[0]["arch"] == "sm_120"
    assert caps[0]["apis"] == ["cuModuleLoadData"]

    # 6e. verify fail-closed on corrupted blob
    blob_path = store_dir / reg_entry["rel_path"]
    blob_path.write_bytes(opt_bytes[:-4] + b"\xff\xff\xff\xff")
    p_ver_bad = _run_cli(["store", "verify", "--store", str(store_dir), "--json"])
    assert p_ver_bad.returncode == 1
    assert json.loads(p_ver_bad.stdout)["ok"] is False


# ---------------------------------------------------------------------------
# 7. sasskit patch (Raw cubin replacement + verified roundtrip)
# ---------------------------------------------------------------------------


def test_cli_e2e_patch_cubin_roundtrip(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")

    orig_bytes = _make_sm120_cubin(bridge, const_u32=0xAAAA0001, name="patch_k")
    new_bytes = _make_sm120_cubin(bridge, const_u32=0xBBBB0002, name="patch_k")
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    new_sha = hashlib.sha256(new_bytes).hexdigest()

    orig_p = tmp_path / "orig.cubin"
    new_p = tmp_path / "new.cubin"
    out_p = tmp_path / "patched.cubin"
    orig_p.write_bytes(orig_bytes)
    new_p.write_bytes(new_bytes)

    # Replace via ORIG_PATH=NEW_CUBIN
    proc = _run_cli([
        "patch",
        str(orig_p),
        "--replace",
        f"{orig_p}={new_p}",
        "-o",
        str(out_p),
        "--json",
    ])
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    rep = json.loads(proc.stdout)
    assert rep["container_kind"] == "cubin"
    assert rep["replacements_applied"] == 1
    assert rep["verified_roundtrip"] is True
    assert hashlib.sha256(out_p.read_bytes()).hexdigest() == new_sha

    # Replace via <64-hex SHA>=NEW_CUBIN
    out_p2 = tmp_path / "patched_by_sha.cubin"
    proc2 = _run_cli([
        "patch",
        str(orig_p),
        "--replace",
        f"{orig_sha}={new_p}",
        "-o",
        str(out_p2),
    ])
    assert proc2.returncode == 0, proc2.stderr
    assert out_p2.read_bytes() == new_bytes

    # Fail-closed when SHA does not match any cubin
    proc_miss = _run_cli([
        "patch",
        str(orig_p),
        "--replace",
        f"{'0' * 64}={new_p}",
        "-o",
        str(tmp_path / "miss.cubin"),
    ])
    assert proc_miss.returncode == 1


# ---------------------------------------------------------------------------
# 8. sasskit fleet-watch (Flight ring + captured store -> prioritized JSON queue)
# ---------------------------------------------------------------------------


def test_cli_e2e_fleet_watch(tmp_path: Path) -> None:
    # Build synthetic 32-byte `<QIIIIQ` MegaVM flight ring with 2 ops (op 7 hottest, op 3 smaller)
    records = [
        struct.pack(FLIGHT_ENTRY_FMT, 1_000, 0, NVL_FE_RCU_SWAP, 1, 7, 0),
        struct.pack(FLIGHT_ENTRY_FMT, 2_000, 0, NVL_FE_TILE_DONE, 1, 0, 500_000),
        struct.pack(FLIGHT_ENTRY_FMT, 3_000, 1, NVL_FE_TILE_DONE, 1, 1, 600_000),
        struct.pack(FLIGHT_ENTRY_FMT, 4_000, 0, NVL_FE_RCU_SWAP, 2, 3, 0),
        struct.pack(FLIGHT_ENTRY_FMT, 5_000, 0, NVL_FE_TILE_DONE, 2, 0, 40_000),
    ]
    ring_path = tmp_path / "flight_ring.bin"
    ring_path.write_bytes(b"".join(records))

    # Build captured store with 1 unoptimized cubin + 1 already-registered cubin (must be skipped)
    store_dir = tmp_path / "fleet_store"
    cap_dir = store_dir / "captured"
    cap_dir.mkdir(parents=True)

    unopt_sha = "a" * 64
    reg_sha = "b" * 64
    (cap_dir / f"{unopt_sha}.cubin").write_bytes(b"\x00" * 4096)
    (cap_dir / f"{reg_sha}.cubin").write_bytes(b"\x00" * 4096)
    (cap_dir / "events.jsonl").write_text(
        json.dumps({"sha256": unopt_sha, "size": 4096, "count": 5, "api": "cuModuleLoadData"}) + "\n"
        + json.dumps({"sha256": reg_sha, "size": 4096, "count": 99, "api": "cuModuleLoadData"}) + "\n",
        encoding="utf-8",
    )
    (store_dir / "index.json").write_text(
        json.dumps({"schema_version": 1, "entries": [{"orig_sha256": reg_sha}]}),
        encoding="utf-8",
    )

    queue_json = tmp_path / "nightly_queue.json"
    proc = _run_cli([
        "fleet-watch",
        "--flight-ring",
        str(ring_path),
        "--store",
        str(store_dir),
        "--arch",
        "sm_103a",
        "--max-items",
        "10",
        "-o",
        str(queue_json),
    ])
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert queue_json.is_file()

    q = json.loads(queue_json.read_text(encoding="utf-8"))
    assert q["schema_version"] == "sasskit-fleet-queue-1"
    assert q["arch"] == "sm_103a"
    assert q["item_count"] == 3
    ids = [it["identifier"] for it in q["items"]]
    assert ids[0] == "op_7"  # highest GPU time ranks #1
    assert "op_3" in ids
    assert unopt_sha in ids
    assert reg_sha not in ids  # already registered -> skipped!


# ---------------------------------------------------------------------------
# 9. sasskit harvest-laws (real B300 harvest profile -> valid TOML + tamper rejection)
# ---------------------------------------------------------------------------


def test_cli_e2e_harvest_laws_real_profile(tmp_path: Path) -> None:
    harvest_json = _resolve_harvest_b300_json()
    if harvest_json is None:
        pytest.skip(
            "Optional external B300 harvest fixture not present on disk "
            "(set SASSKIT_TEST_HARVEST_B300_JSON to enable)"
        )

    out_toml = tmp_path / "sm103a_derived_laws.toml"
    out_json = tmp_path / "sm103a_derived_laws.json"
    proc = _run_cli([
        "harvest-laws",
        str(harvest_json),
        "-o",
        str(out_toml),
        "--json",
        str(out_json),
    ])
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_toml.is_file()
    assert out_json.is_file()

    parsed_toml = tomllib.loads(out_toml.read_text(encoding="utf-8"))
    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_toml["meta"]["arch"] == "sm_103a"
    assert parsed_toml["guard"]["verdict"] == "PASS"
    assert parsed_toml["l2_policy"]["persist_l2_ceiling_bytes"] <= int(
        parsed_toml["l2_policy"]["l2_bytes"] * 0.40
    )
    assert parsed_toml["tune"]["sm_slice_candidates"]
    assert parsed_json["meta"]["arch"] == "sm_103a"

    # Also verify stdout TOML emission when `-o` is omitted
    proc_stdout = _run_cli(["harvest-laws", str(harvest_json)])
    assert proc_stdout.returncode == 0, proc_stdout.stderr
    assert tomllib.loads(proc_stdout.stdout)["meta"]["arch"] == "sm_103a"

    # Fail-closed check: tampered profile SHA-256 MUST exit non-zero
    tampered = json.loads(harvest_json.read_text(encoding="utf-8"))
    tampered["hardware_discovery"]["total_sms"] = 9999
    tampered_path = tmp_path / "tampered_profile.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    proc_bad = _run_cli(["harvest-laws", str(tampered_path)])
    assert proc_bad.returncode == 1
    assert "SHA-256 mismatch" in proc_bad.stderr
