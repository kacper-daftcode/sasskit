#!/usr/bin/env python3
"""Generate & certify SM120 Triton BF16 (HMMA.BF16), FP8 (QMMA.E4M3), and FP16 GEMM cubins.

Uses the high-occupancy 8-warp/CTA (2 CTA/SM = 16 warps/SM = 4 warps/SMSP) tile geometry
matching `triton_matmul_k` so SMSP warp scheduling actively exploits SM120 TC hardware
interlock (`mma_spacing=2, mma_acc_latency=2, flag_rule=alu`).

Also evaluates selective `L2::evict_first` on Matrix B only (`sel_B_ef`) vs Matrix A only
(`sel_A_ef`) composed with `sm120_mma_interlock2_alu` at 8192^3, and registers every
15/15 bit-exact winner (>= +1.0%) into `~/.cache/sasskit/vllm_store` (or `--store` / `$SASSKIT_STORE`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

import cubit
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.certify.bench_local import CudaDriverBenchExecutor, KernelArg
from sasskit.certify.funnel import CertificationFunnel
from sasskit.ir import parse_frozen_sass
from sasskit.rewrite.l2_policy import DESC_POLICY_EVICT_FIRST
from sasskit.rewrite.pipeline import (
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
)
from sasskit.store.registry import ArtifactStore
from sasskit.tune.portfolio import build_portfolio, strip_control_codes


@triton.jit
def triton_matmul_bf16_w8_k(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_bk, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :])
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * stride_bk
    c = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, c)


@triton.jit
def triton_matmul_fp8_w8_k(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_bn, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :])
    # B is col-major (N, K) stored contiguously along K -> stride_bk=1, stride_bn=K
    b_ptrs = b_ptr + (offs_k[:, None] + offs_n[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    c = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, c)


def _find_free_even_ur_pair(sass_text: str) -> int | None:
    used = {int(m) for m in re.findall(r"\bUR(\d+)\b", sass_text)}
    for m in re.findall(r"desc\[UR(\d+)\]", sass_text):
        u = int(m)
        used.add(u)
        used.add(u + 1)
    for u in range(0, 62, 2):
        if u not in used and (u + 1) not in used:
            return u
    return None


def _identify_ldgsts_groups(sass_text: str) -> list[tuple[str, list[int]]]:
    """Cluster LDGSTS ops by shared-memory destination register (ordered by first appearance)."""
    k = parse_frozen_sass(sass_text, arch="sm_120")[0]
    groups: dict[str, list[int]] = {}
    for ins in k.insns:
        if ins.base_op.upper() == "LDGSTS":
            m_smem = re.search(r"\[(R\d+)", ins.raw_line)
            key = m_smem.group(1) if m_smem else "?"
            groups.setdefault(key, []).append(ins.idx)
    return sorted(groups.items(), key=lambda kv: min(kv[1]))


def _apply_selective_ldgsts_ef(sass_text: str, target_indices: set[int]) -> str | None:
    """Apply L2::evict_first (desc[UR_ef] = 0x12f00000_00000000) ONLY to `target_indices`."""
    k = parse_frozen_sass(sass_text, arch="sm_120")[0]
    ur_pair = _find_free_even_ur_pair(sass_text)
    if ur_pair is None or not target_indices:
        return None
    is_frozen = any(ins.is_frozen for ins in k.insns)
    lines = sass_text.splitlines()
    insn_lines = locate_insn_lines(sass_text)
    replacements: dict[int, list[str]] = {}
    umov_lo = f"UMOV UR{ur_pair}, URZ ;"
    umov_hi = f"UMOV UR{ur_pair + 1}, 0x{DESC_POLICY_EVICT_FIRST:08x} ;"
    if is_frozen:
        umov_lo = f"[B------:R-:W-:Y:S02] {umov_lo}"
        umov_hi = f"[B------:R-:W-:-:S07] {umov_hi}"
    line0 = lines[insn_lines[0]]
    indent, lbl0, rest0 = split_inline_label(line0)
    lbl_prefix = f"{lbl0}:  " if lbl0 else ""
    first_lines = [f"{indent}{lbl_prefix}{umov_lo}", f"{indent}{umov_hi}", f"{indent}{rest0.lstrip()}"]
    replacements[0] = first_lines
    for idx in sorted(target_indices):
        cur_line = lines[insn_lines[idx]]
        new_line = re.sub(r"desc\[UR\d+\]", f"desc[UR{ur_pair}]", cur_line, count=1)
        if idx == 0:
            replacements[0][-1] = re.sub(r"desc\[UR\d+\]", f"desc[UR{ur_pair}]", replacements[0][-1], count=1)
        else:
            replacements[idx] = [new_line]
    return rewrite_insn_lines(sass_text, replacements)


def _make_2d_gemm_executor(
    *,
    M: int,
    N: int,
    K: int,
    dtype_a: str,
    dtype_b: str,
    dtype_c: str,
    col_major_b: bool,
    num_warps: int,
    shared_mem_bytes: int,
    block_m: int = 128,
    block_n: int = 128,
) -> CudaDriverBenchExecutor:
    rng = np.random.default_rng(20261214)

    def _gen_buf(shape: tuple[int, int], dt: str) -> bytes:
        vals = rng.standard_normal(shape).astype(np.float32) * 0.25
        if dt == "bf16":
            return torch.from_numpy(vals).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        if dt == "f16":
            return vals.astype(np.float16).tobytes()
        if dt == "fp8_e4m3":
            return torch.from_numpy(vals).to(torch.float8_e4m3fn).view(torch.uint8).numpy().tobytes()
        raise ValueError(dt)

    a_bytes = _gen_buf((M, K), dtype_a)
    b_bytes = _gen_buf((N, K), dtype_b) if col_major_b else _gen_buf((K, N), dtype_b)
    b_stride = K if col_major_b else N
    c_nbytes = M * N * 2

    args = [
        KernelArg.input(a_bytes),
        KernelArg.input(b_bytes),
        KernelArg.output(c_nbytes, dtype="u16"),
        KernelArg.scalar_i32(M),
        KernelArg.scalar_i32(N),
        KernelArg.scalar_i32(K),
        KernelArg.scalar_i32(K),       # stride_am
        KernelArg.scalar_i32(b_stride),# stride_bk (row-major B) or stride_bn (col-major B)
        KernelArg.scalar_i32(N),       # stride_cm
        KernelArg.scalar_u64(0),       # Triton 3.x global_scratch
        KernelArg.scalar_u64(0),       # Triton 3.x profile_scratch
    ]
    return CudaDriverBenchExecutor(
        device=0,
        grid=(M // block_m, N // block_n, 1),
        block=(num_warps * 32, 1, 1),
        shared_mem_bytes=shared_mem_bytes,
        arg_specs=args,
        launches_per_rep=1,
        persistent_context=True,
    )


def _default_triton_cache_dir() -> Path:
    return Path(os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache")))


def _find_triton_cache_cubin(
    kernel_name: str,
    cubin_bytes: bytes,
    triton_cache_dir: Path | None = None,
) -> Path:
    cache_dir = triton_cache_dir or _default_triton_cache_dir()
    sha = hashlib.sha256(cubin_bytes).hexdigest()
    if cache_dir.is_dir():
        for p in cache_dir.glob(f"*/{kernel_name}.cubin"):
            if hashlib.sha256(p.read_bytes()).hexdigest() == sha:
                return p
    out = Path(tempfile.gettempdir()) / f"{kernel_name}_{sha[:10]}.cubin"
    out.write_bytes(cubin_bytes)
    return out


def _eval_suite(
    label: str,
    cubin_path: Path,
    *,
    dtype_a: str,
    dtype_b: str,
    dtype_c: str,
    col_major_b: bool,
    shapes: list[tuple[int, int, int]],
    register_shape: tuple[int, int, int],
    store: ArtifactStore,
    bridge: CubitBridge,
    update_existing_only_if_better: bool = False,
) -> None:
    raw = cubin_path.read_bytes()
    orig_sha = hashlib.sha256(raw).hexdigest()
    meta = json.loads(cubin_path.with_suffix(".json").read_text()) if cubin_path.with_suffix(".json").is_file() else {}
    num_warps = int(meta.get("num_warps", 8))
    shared_mem = int(meta.get("shared", 32768))
    kn, sass = next(iter(cubit.disassemble_frozen(raw).items()))
    k = parse_frozen_sass(sass, arch="sm_120")[0]
    mma_ops = [ins.opcode_full for ins in k.insns if ins.base_op in ("HMMA", "QMMA", "IMMA", "DMMA")]
    ldgsts_groups = _identify_ldgsts_groups(sass)
    print(f"\n================ {label} ({kn}, sha={orig_sha[:12]}) ================", flush=True)
    print(
        f"  insns={len(k.insns)} rc={k.regcount} nw={num_warps} smem={shared_mem} "
        f"__raw__={sum(1 for l in sass.splitlines() if '__raw__' in l)} "
        f"mma={len(mma_ops)} ({mma_ops[0] if mma_ops else 'none'})",
        flush=True,
    )
    print(f"  LDGSTS groups: {[(g, len(v)) for g, v in ldgsts_groups]}", flush=True)

    funnel_cpu = CertificationFunnel(seed_cubin=raw, seed_sass=sass, kernel_name=kn, arch="sm_120", bridge=bridge)
    stripped = strip_control_codes(sass)
    port = {e.name: e for e in build_portfolio("sm_120", include_ra_variants=False)}

    arm_names = [
        "sm120_mma_interlock2_alu",
        "sm120_mma_interlock2_v5_alu",
        "sm120_mma_interlock_alu",
        "sm120_mma_interlock_none",
        "sm120_mma_interlock_v5",
        "sm120_mma_s11_flag_alu",
    ]
    cands: list[tuple[str, Any, bytes]] = []
    seen_shas = {orig_sha}
    interlock2_frozen: str | None = None
    interlock2_cfg: dict[str, Any] | None = None

    for an in arm_names:
        if an not in port:
            continue
        cert, cb = funnel_cpu.evaluate_cpu_gates(
            stripped, config=port[an].config, candidate_id=an, relocate_metadata=True, max_regression_pct=25.0
        )
        if cert.accepted and cb is not None:
            csha = hashlib.sha256(cb).hexdigest()
            if csha not in seen_shas:
                seen_shas.add(csha)
                cands.append((an, cert, cb))
                if interlock2_frozen is None and an in ("sm120_mma_interlock2_alu", "sm120_mma_interlock2_v5_alu"):
                    interlock2_frozen = funnel_cpu.get_cached_frozen_sass(cert.text_sha256)
                    interlock2_cfg = port[an].config
        else:
            print(f"  [CPU skip] {an}: {[(g.gate, g.ok, g.detail[:90]) for g in cert.gates if not g.ok]}", flush=True)

    # Selective L2::evict_first on Matrix B only vs Matrix A only composed with interlock2!
    # Re-apply interlock2 scheduling on top of selective EF SASS (so scoreboards stay clean!)
    ef_base_groups = _identify_ldgsts_groups(sass)
    if len(ef_base_groups) >= 2 and interlock2_cfg is not None:
        # Pair alternating/first-half vs second-half smem base streams
        # For 4 groups (e.g. R19:4, R21:4, R9:2, R11:2), first 2 = Matrix A (128x32), last 2 = Matrix B (32x128) or vice versa
        half = len(ef_base_groups) // 2
        stream_0 = set().union(*(v for _, v in ef_base_groups[:half]))
        stream_1 = set().union(*(v for _, v in ef_base_groups[half:]))
        for s_tag, s_idxs in [("sel_stream1_ef_interlock2", stream_1), ("sel_stream0_ef_interlock2", stream_0)]:
            mod_sass = _apply_selective_ldgsts_ef(sass, s_idxs)
            if mod_sass is None:
                continue
            mod_stripped = strip_control_codes(mod_sass)
            cert_ef, cb_ef = funnel_cpu.evaluate_cpu_gates(
                mod_stripped, config=interlock2_cfg, candidate_id=s_tag, relocate_metadata=True, max_regression_pct=25.0
            )
            if cert_ef.accepted and cb_ef is not None:
                csha = hashlib.sha256(cb_ef).hexdigest()
                if csha not in seen_shas:
                    seen_shas.add(csha)
                    cands.append((s_tag, cert_ef, cb_ef))
            else:
                # Also try applying selective EF directly on frozen interlock2_frozen without rescheduling!
                if interlock2_frozen is not None:
                    fg = _identify_ldgsts_groups(interlock2_frozen)
                    fh = len(fg) // 2
                    f_idxs = set().union(*(v for _, v in (fg[fh:] if "stream1" in s_tag else fg[:fh])))
                    mod_f = _apply_selective_ldgsts_ef(interlock2_frozen, f_idxs)
                    if mod_f is not None:
                        cert_ef2, cb_ef2 = funnel_cpu.evaluate_cpu_gates(
                            mod_f, config=interlock2_cfg, candidate_id=s_tag, relocate_metadata=True, max_regression_pct=25.0
                        )
                        if cert_ef2.accepted and cb_ef2 is not None and hashlib.sha256(cb_ef2).hexdigest() not in seen_shas:
                            seen_shas.add(hashlib.sha256(cb_ef2).hexdigest())
                            cands.append((s_tag, cert_ef2, cb_ef2))
                            continue
                print(f"  [CPU skip] {s_tag}: {[(g.gate, g.ok, g.detail[:90]) for g in cert_ef.gates if not g.ok]}", flush=True)

    print(f"  CPU-verified candidates ({len(cands)}): {[c[0] for c in cands]}", flush=True)

    for (M, N, K) in shapes:
        print(f"\n  --- Shape {M}x{N}x{K} ---", flush=True)
        ex = _make_2d_gemm_executor(
            M=M, N=N, K=K,
            dtype_a=dtype_a, dtype_b=dtype_b, dtype_c=dtype_c,
            col_major_b=col_major_b, num_warps=num_warps, shared_mem_bytes=shared_mem,
        )
        try:
            best_win: tuple[float, str, Any, bytes, Any] | None = None
            for cid, cert, cb in cands:
                abba = ex.run_abba(
                    raw, cb, kernel_name=kn,
                    reps=15, min_wins=15, min_gain_pct=1.0,
                    power_mode="iso-clock", warmup_us=300.0, l2_flush_mb=128, determinism_runs=3,
                )
                tflops_s = (2.0 * M * N * K) / (abba.seed_median_us * 1e6)
                tflops_c = (2.0 * M * N * K) / (abba.cand_median_us * 1e6)
                print(
                    f"    {cid:28s}: {abba.wins:2d}/15  {abba.seed_median_us:8.2f} -> {abba.cand_median_us:8.2f} us "
                    f"({abba.gain_pct:+6.2f}%)  {tflops_s:6.1f} -> {tflops_c:6.1f} TFLOPS  exact={abba.correctness.bit_exact}",
                    flush=True,
                )
                if (
                    abba.correctness.bit_exact
                    and abba.wins == 15
                    and abba.gain_pct >= 1.0
                    and (best_win is None or abba.gain_pct > best_win[0])
                ):
                    best_win = (abba.gain_pct, cid, cert, cb, abba)

            if (M, N, K) == register_shape and best_win is not None:
                gain, cid, cert, cb, abba = best_win
                if update_existing_only_if_better:
                    existing = store.lookup(orig_sha, arch="sm_120", sm_slice=0)
                    if existing is not None and existing.metadata.get("gain_pct", 0.0) >= gain:
                        print(f"  [keep existing {existing.metadata.get('candidate_id')} (+{existing.metadata.get('gain_pct', 0):.2f}%) >= +{gain:.2f}%]", flush=True)
                        continue
                cert.abba = abba
                cert.accepted = True
                opt_k = parse_frozen_sass(next(iter(cubit.disassemble_frozen(cb).values())), arch="sm_120")[0]
                store.register(
                    orig_cubin=raw, opt_cubin=cb, arch="sm_120", kernel_name=kn, sm_slice=0,
                    cert={
                        "accepted": True, "arch": "sm_120", "kernel_name": kn, "candidate_id": cid,
                        "shape": [M, N, K], "best_cert": cert.to_dict(), "abba": abba.to_dict(),
                    },
                    speedup=float(abba.speedup),
                    metadata={
                        "bit_exact": True, "candidate_id": cid, "gain_pct": float(gain),
                        "regcount": opt_k.regcount, "source_path": str(cubin_path), "wins": "15/15",
                        "shape": f"{M}x{N}x{K}",
                        "tflops": round((2.0 * M * N * K) / (abba.cand_median_us * 1e6), 2),
                    },
                )
                print(f"  ==> REGISTERED in vllm_store: {kn} ({orig_sha[:12]} -> {hashlib.sha256(cb).hexdigest()[:12]}, {cid}, +{gain:.2f}%, 15/15, bit_exact=True)", flush=True)
        finally:
            ex.close()


def main() -> int:
    default_store = os.environ.get("SASSKIT_STORE", str(Path.home() / ".cache" / "sasskit" / "vllm_store"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=default_store)
    ap.add_argument("--triton-cache", type=Path, default=_default_triton_cache_dir())
    ap.add_argument(
        "--fp16-cubin",
        type=Path,
        default=Path(os.environ["SASSKIT_FP16_CUBIN"]) if os.environ.get("SASSKIT_FP16_CUBIN") else None,
        help="Optional path to an existing FP16 `triton_matmul_k.cubin` to evaluate at 8192^3",
    )
    args = ap.parse_args()

    M = N = K = 4096
    grid = (M // 128, N // 128)

    # 1. BF16 HMMA (8 warps/CTA, BLOCK_K=32 -> 2 CTAs/SM = 4 warps/SMSP)
    a_bf16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    b_bf16 = torch.randn((K, N), device="cuda", dtype=torch.bfloat16)
    c_bf16 = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    h_bf16 = triton_matmul_bf16_w8_k[grid](
        a_bf16, b_bf16, c_bf16, M, N, K,
        a_bf16.stride(0), b_bf16.stride(0), c_bf16.stride(0),
        BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=8, num_stages=3,
    )
    torch.cuda.synchronize()
    bf16_cubin = _find_triton_cache_cubin("triton_matmul_bf16_w8_k", h_bf16.asm["cubin"], args.triton_cache)

    # 2. FP8 E4M3 QMMA (8 warps/CTA, BLOCK_K=64, num_stages=2 -> 32 KiB SMEM -> 2 CTAs/SM = 4 warps/SMSP!)
    a_fp8 = torch.randn((M, K), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    b_fp8 = torch.randn((N, K), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    c_fp8 = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    h_fp8 = triton_matmul_fp8_w8_k[grid](
        a_fp8, b_fp8, c_fp8, M, N, K,
        a_fp8.stride(0), b_fp8.stride(0), c_fp8.stride(0),
        BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=2,
    )
    torch.cuda.synchronize()
    fp8_cubin = _find_triton_cache_cubin("triton_matmul_fp8_w8_k", h_fp8.asm["cubin"], args.triton_cache)

    del a_bf16, b_bf16, c_bf16, a_fp8, b_fp8, c_fp8
    torch.cuda.empty_cache()

    bridge = CubitBridge()
    store = ArtifactStore(args.store)

    _eval_suite(
        "BF16 HMMA GEMM (nw=8, 4 warps/SMSP)",
        bf16_cubin,
        dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
        col_major_b=False,
        shapes=[(4096, 4096, 4096), (8192, 8192, 8192)],
        register_shape=(8192, 8192, 8192),
        store=store, bridge=bridge,
    )

    _eval_suite(
        "FP8 E4M3 QMMA GEMM (nw=8, 4 warps/SMSP)",
        fp8_cubin,
        dtype_a="fp8_e4m3", dtype_b="fp8_e4m3", dtype_c="bf16",
        col_major_b=True,
        shapes=[(4096, 4096, 4096), (8192, 8192, 8192)],
        register_shape=(8192, 8192, 8192),
        store=store, bridge=bridge,
    )

    fp16_path = args.fp16_cubin
    if fp16_path is None and args.triton_cache.is_dir():
        matches = sorted(args.triton_cache.glob("*/triton_matmul_k.cubin"))
        if matches:
            fp16_path = matches[-1]
    if fp16_path is not None and fp16_path.is_file():
        _eval_suite(
            "FP16 HMMA GEMM (triton_matmul_k + selective B=EF)",
            fp16_path,
            dtype_a="f16", dtype_b="f16", dtype_c="f16",
            col_major_b=False,
            shapes=[(8192, 8192, 8192)],
            register_shape=(8192, 8192, 8192),
            store=store, bridge=bridge,
            update_existing_only_if_better=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
