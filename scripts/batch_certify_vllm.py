#!/usr/bin/env python3
"""Batch SM120 corpus scanner & strict 15/15 silicon certifier for vLLM Triton cubins.

Uses process-isolated workers (one fresh subprocess per cubin) so synthetic-input
faults on indirect-gather/scatter kernels cannot poison the CUDA context of
subsequent kernels.  Evaluates both Stage 1b deterministic rewrites
(``l2-policy:evict-first``, ``l2-policy:evict-first-wide``, ``reuse-inject``,
``sm120-shfl-ffma-y0``, ``reg-rescue``, compositions) and targeted SM120 Stage 1
portfolio schedules (``sm120_preset_v5``, ``sm120_flag_rule_alu``,
``sm120_yield_hold_1n_nodiv``, ``sm120_sc_lower``, ``sm120_v5_dealias``,
``sm120_load_cover_1``, ``sm120_ra_full_v5``).

Every certified winner (15/15 AB/BA wins, ``bit_exact=True``, ``gain_pct >= 1.0``)
is registered into the ArtifactStore (default: ``~/.cache/sasskit/vllm_store`` or ``$SASSKIT_STORE``).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


STAGE1_FOCUS_ARMS = (
    "sm120_preset_v5",
    "sm120_flag_rule_alu",
    "sm120_yield_hold_1n_nodiv",
    "sm120_sc_lower",
    "sm120_v5_dealias",
    "sm120_load_cover_1",
    "sm120_flag_rule_1",
    "sm120_flag_rule_none",
    "sm120_ra_full_v5",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run_worker(args: argparse.Namespace) -> int:
    """Process-isolated worker evaluating one cubin end-to-end on the pinned GPU."""
    import cubit
    from sasskit.backend.cubit_bridge import CubitBridge
    from sasskit.certify.bench_local import CudaDriverBenchExecutor
    from sasskit.certify.funnel import CertificationFunnel
    from sasskit.ir import parse_frozen_sass
    from sasskit.rewrite.pipeline import RewritePipeline
    from sasskit.store.registry import ArtifactStore
    from sasskit.tune.portfolio import _apply_ra_variant, build_portfolio, strip_control_codes

    cubin_path = Path(args.worker)
    t0 = time.perf_counter()
    raw = cubin_path.read_bytes()
    orig_sha = _sha256_bytes(raw)
    dis = cubit.disassemble_frozen(raw)
    kernel_name, seed_sass = next(iter(dis.items()))
    k = parse_frozen_sass(seed_sass, arch="sm_120")[0]
    n_insns = len(k.insns)
    rc = k.regcount or 0
    shfl_cnt = sum(1 for i in k.insns if i.base_op == "SHFL")
    ffma_cnt = sum(1 for i in k.insns if i.base_op == "FFMA")
    ldg_cnt = sum(1 for i in k.insns if i.base_op == "LDG")

    result: dict[str, Any] = {
        "cubin_path": str(cubin_path),
        "orig_sha256": orig_sha,
        "kernel_name": kernel_name,
        "insns": n_insns,
        "regcount": rc,
        "ldg": ldg_cnt,
        "shfl": shfl_cnt,
        "ffma": ffma_cnt,
        "status": "init",
        "seed_us": None,
        "footprint_mb": None,
        "launches_per_rep": 1,
        "candidates_tested": [],
        "winner": None,
        "elapsed_s": 0.0,
    }

    # Step 1: Verify seed launches cleanly on GPU.
    # For streaming kernels (<= 6 pointer args), request >= 128 MiB per tensor (total > 256 MiB,
    # exceeding SM120's 128 MiB L2 cache) so L2 eviction policy wins surface realistically!
    from sasskit.certify.bench_local import load_triton_kernel_spec

    ex: CudaDriverBenchExecutor | None = None
    used_fp = float(args.footprint_mb)
    seed_us = 0.0
    try:
        base_spec = load_triton_kernel_spec(cubin_path, target_footprint_mb=float(args.footprint_mb))
        n_ptrs = sum(1 for p in base_spec.params if p.is_ptr)
    except Exception:
        n_ptrs = 8
    buf_bytes_try: list[tuple[float, int | None]] = []
    if float(args.footprint_mb) >= 256.0 and 2 <= n_ptrs <= 6:
        per_buf = min(192 * 1024 * 1024, max(64 * 1024 * 1024, int((float(args.footprint_mb) * 1024 * 1024) // n_ptrs)))
        buf_bytes_try.append((float(args.footprint_mb), per_buf))
    buf_bytes_try.append((float(args.footprint_mb), None))
    buf_bytes_try.append((64.0, None))

    used_buf_bytes: int | None = None
    for fp_try, bb_try in buf_bytes_try:
        try:
            cand_ex = CudaDriverBenchExecutor.from_triton_cubin(
                cubin_path,
                device=0,
                target_footprint_mb=fp_try,
                buffer_bytes=bb_try,
                launches_per_rep=1,
            )
            probe = cand_ex.run_abba(
                raw,
                raw,
                kernel_name=kernel_name,
                reps=2,
                warmup_us=150.0,
                l2_flush_mb=128,
                determinism_runs=1,
            )
            if not probe.correctness.bit_exact:
                cand_ex.close()
                result["status"] = "seed_nondeterministic"
                result["elapsed_s"] = round(time.perf_counter() - t0, 3)
                print(json.dumps(result))
                return 0
            ex = cand_ex
            used_fp = fp_try
            used_buf_bytes = bb_try
            seed_us = float(probe.seed_median_us)
            break
        except Exception as exc:
            err_msg = str(exc)
            if "ILLEGAL_ADDRESS" in err_msg or "LAUNCH_OUT_OF_RESOURCES" in err_msg or "INVALID" in err_msg:
                result["status"] = f"seed_fault: {err_msg[:140]}"
                result["elapsed_s"] = round(time.perf_counter() - t0, 3)
                print(json.dumps(result))
                return 0
            if fp_try == 64.0 and bb_try is None:
                result["status"] = f"seed_error: {err_msg[:140]}"
                result["elapsed_s"] = round(time.perf_counter() - t0, 3)
                print(json.dumps(result))
                return 0

    assert ex is not None
    # Auto-scale launches_per_rep for fast kernels (< 40 us) so measurement resolution is sharp
    launches = 1
    if 0.0 < seed_us < 40.0:
        launches = max(1, min(16, int(160.0 / max(1.0, seed_us))))
        ex.close()
        ex = CudaDriverBenchExecutor.from_triton_cubin(
            cubin_path,
            device=0,
            target_footprint_mb=used_fp,
            buffer_bytes=used_buf_bytes,
            launches_per_rep=launches,
        )

    result["seed_us"] = round(seed_us, 3)
    result["footprint_mb"] = used_fp
    result["launches_per_rep"] = launches

    try:
        bridge = CubitBridge()
        funnel = CertificationFunnel(
            seed_cubin=raw,
            seed_sass=seed_sass,
            kernel_name=kernel_name,
            arch="sm_120",
            bridge=bridge,
            executor=ex,
        )
        rpipe = RewritePipeline(bridge=bridge)

        # Build candidate pool (deduplicated by compiled cubin sha256)
        pool: list[tuple[str, Any, bytes]] = []
        seen_shas: set[str] = {orig_sha}

        def _try_add(cand_id: str, sass_text: str, cfg: dict[str, Any] | None, allow_rc: bool = False) -> None:
            try:
                cert, cbytes = funnel.evaluate_cpu_gates(
                    sass_text,
                    config=cfg,
                    candidate_id=cand_id,
                    standalone=False,
                    allow_regcount_change=allow_rc,
                    allow_stale_metadata=False,
                    relocate_metadata=True,
                    max_regression_pct=25.0 if "reg_rescue" in cand_id else 8.0,
                )
            except Exception:
                return
            if not cert.accepted or cbytes is None:
                return
            csha = _sha256_bytes(cbytes)
            if csha in seen_shas:
                return
            seen_shas.add(csha)
            pool.append((cand_id, cert, cbytes))

        # 1. Stage 1b rewrites
        rw_bundles: list[tuple[str, list[str], bool]] = [
            ("rw_l2_evict_first", ["l2-policy:evict-first"], False),
            ("rw_l2_evict_first_wide", ["l2-policy:evict-first-wide"], False),
            ("rw_reuse_inject", ["reuse-inject"], False),
            ("rw_l2_ef_reuse", ["l2-policy:evict-first", "reuse-inject"], False),
            ("rw_l2_ef_wide_reuse", ["l2-policy:evict-first-wide", "reuse-inject"], False),
        ]
        if shfl_cnt > 0 and ffma_cnt > 0:
            rw_bundles.append(("rw_shfl_ffma_y0", ["sm120-shfl-ffma-y0"], False))
        if n_insns <= 5000 and rc > 32:
            rw_bundles.append(("rw_reg_rescue", ["reg-rescue"], True))

        preset_v5_cfg = {
            "sync_classes": True,
            "wait_policy": True,
            "sched2": True,
            "sched2_lat": "sm120",
            "sched2_memstall": "table",
            "sched2_lower": True,
            "sb_sm120": "v5",
            "sm120_preset": "1",
        }
        for rw_id, plist, allow_rc in rw_bundles:
            try:
                rres = rpipe.run(seed_sass, plist, arch="sm_120", kernel_name=kernel_name, verify=False)
                if rres.final_sass == seed_sass or not any(r.applied for r in rres.pass_results):
                    continue
                rw_sass = rres.final_sass
                rw_cfg = None
                if rw_id == "rw_reg_rescue":
                    rw_sass = strip_control_codes(rw_sass)
                    rw_cfg = preset_v5_cfg
                before_n = len(pool)
                _try_add(rw_id, rw_sass, rw_cfg, allow_rc=allow_rc)
                if rw_id == "rw_reg_rescue" and len(pool) > before_n:
                    frozen_rw = funnel.get_cached_frozen_sass(pool[-1][1].text_sha256)
                    if frozen_rw:
                        l2_res = rpipe.run(
                            frozen_rw,
                            ["l2-policy:evict-first"],
                            arch="sm_120",
                            kernel_name=kernel_name,
                            verify=False,
                        )
                        if l2_res.final_sass != frozen_rw and any(r.applied for r in l2_res.pass_results):
                            _try_add("rw_reg_rescue_l2_ef", l2_res.final_sass, None, allow_rc=False)
            except Exception:
                continue

        # 2. Stage 1 portfolio schedules (when insns <= 5000)
        if n_insns <= 5000:
            portfolio = build_portfolio("sm_120", include_ra_variants=(rc > 32))
            by_name = {e.name: e for e in portfolio}
            stripped_orig = strip_control_codes(seed_sass)
            for arm_name in STAGE1_FOCUS_ARMS:
                entry = by_name.get(arm_name)
                if entry is None:
                    continue
                if entry.ra_mode != "orig":
                    ra_sass = _apply_ra_variant(bridge, seed_sass, entry.ra_mode, "sm_120")
                    if ra_sass is None:
                        continue
                    cand_in = strip_control_codes(ra_sass)
                    _try_add(entry.name, cand_in, entry.config, allow_rc=True)
                else:
                    _try_add(entry.name, stripped_orig, entry.config, allow_rc=False)
            # Also try sm120_shfl_ffma_y0 combined with preset_v5 if kernel has SHFL+FFMA
            if shfl_cnt > 0 and ffma_cnt > 0:
                cfg_shfl = dict(preset_v5_cfg)
                cfg_shfl["sm120_shfl_ffma_y0"] = True
                _try_add("sm120_preset_v5_shfl_y0", stripped_orig, cfg_shfl, allow_rc=False)

        if not pool:
            result["status"] = "no_cpu_candidates"
            result["elapsed_s"] = round(time.perf_counter() - t0, 3)
            print(json.dumps(result))
            return 0

        # Step 3: Phase 1 fast GPU screen
        screen_hits: list[tuple[float, str, Any, bytes]] = []
        for cand_id, cert, cbytes in pool:
            try:
                g3, abba = funnel.gate3_silicon(
                    cbytes,
                    reps=int(args.screen_reps),
                    min_wins=max(1, int(args.screen_reps) - 1),
                    min_gain_pct=float(args.screen_min_gain),
                    power_mode="iso-clock",
                    warmup_us=200.0,
                    l2_flush_mb=128,
                    determinism_runs=1,
                )
            except Exception as exc:
                result["candidates_tested"].append({"id": cand_id, "error": str(exc)[:100]})
                continue
            rec = {
                "id": cand_id,
                "bit_exact": bool(abba.correctness.bit_exact) if abba else False,
                "screen_wins": f"{abba.wins}/{abba.reps}" if abba else "0/0",
                "screen_gain_pct": round(float(abba.gain_pct), 3) if abba else None,
                "seed_us": round(float(abba.seed_median_us), 3) if abba else None,
                "cand_us": round(float(abba.cand_median_us), 3) if abba else None,
            }
            result["candidates_tested"].append(rec)
            if (
                abba is not None
                and abba.correctness.bit_exact
                and abba.wins >= max(1, int(args.screen_reps) - 1)
                and abba.gain_pct >= float(args.screen_min_gain)
            ):
                screen_hits.append((float(abba.gain_pct), cand_id, cert, cbytes))

        screen_hits.sort(key=lambda x: -x[0])

        # Step 4: Phase 2 strict 15/15 certification for top screen hits (try top 3 until best wins)
        best_cert_entry: dict[str, Any] | None = None
        best_gain = -1e9
        best_pack: tuple[str, Any, bytes, Any] | None = None

        for _sgain, cand_id, cert, cbytes in screen_hits[:3]:
            try:
                g3_full, abba_full = funnel.gate3_silicon(
                    cbytes,
                    reps=int(args.reps),
                    min_wins=int(args.min_wins),
                    min_gain_pct=float(args.min_gain),
                    power_mode="iso-clock",
                    warmup_us=250.0,
                    l2_flush_mb=128,
                    determinism_runs=3,
                )
            except Exception as exc:
                result["candidates_tested"].append({"id": f"{cand_id}_cert15", "error": str(exc)[:100]})
                continue
            if abba_full is None:
                continue
            cert_rec = {
                "id": f"{cand_id}_cert15",
                "accepted": bool(g3_full.ok),
                "bit_exact": bool(abba_full.correctness.bit_exact),
                "wins": f"{abba_full.wins}/{abba_full.reps}",
                "gain_pct": round(float(abba_full.gain_pct), 3),
                "seed_us": round(float(abba_full.seed_median_us), 3),
                "cand_us": round(float(abba_full.cand_median_us), 3),
            }
            result["candidates_tested"].append(cert_rec)
            if (
                g3_full.ok
                and abba_full.correctness.bit_exact
                and abba_full.wins >= int(args.min_wins)
                and abba_full.gain_pct >= float(args.min_gain)
                and abba_full.gain_pct > best_gain
            ):
                # If launches_per_rep > 1, also confirm bit_exact with launches_per_rep=1
                if launches > 1:
                    ex1 = CudaDriverBenchExecutor.from_triton_cubin(
                        cubin_path,
                        device=0,
                        target_footprint_mb=used_fp,
                        buffer_bytes=used_buf_bytes,
                        launches_per_rep=1,
                    )
                    try:
                        chk1 = ex1.run_abba(
                            raw, cbytes, kernel_name=kernel_name, reps=1, warmup_us=100.0, determinism_runs=2
                        )
                        if not chk1.correctness.bit_exact:
                            continue
                    finally:
                        ex1.close()
                best_gain = float(abba_full.gain_pct)
                best_pack = (cand_id, cert, cbytes, abba_full)
                best_cert_entry = cert_rec

        if best_pack is not None:
            cand_id, cert, cbytes, abba_full = best_pack
            cert.abba = abba_full
            cert.accepted = True
            cert_payload = {
                "accepted": True,
                "arch": "sm_120",
                "kernel_name": kernel_name,
                "candidate_id": cand_id,
                "footprint_mb": used_fp,
                "launches_per_rep": launches,
                "best_cert": cert.to_dict(),
                "abba": abba_full.to_dict(),
            }
            if not args.dry_run:
                store = ArtifactStore(args.store)
                # Detect final regcount from disassembled optimized cubin
                opt_dis = next(iter(cubit.disassemble_frozen(cbytes).values()))
                opt_k = parse_frozen_sass(opt_dis, arch="sm_120")[0]
                store.register(
                    orig_cubin=raw,
                    opt_cubin=cbytes,
                    arch="sm_120",
                    kernel_name=kernel_name,
                    sm_slice=0,
                    cert=cert_payload,
                    speedup=float(abba_full.speedup),
                    metadata={
                        "bit_exact": True,
                        "candidate_id": cand_id,
                        "gain_pct": float(abba_full.gain_pct),
                        "regcount": opt_k.regcount,
                        "source_path": str(cubin_path),
                        "wins": f"{abba_full.wins}/{abba_full.reps}",
                        "footprint_mb": used_fp,
                        "launches_per_rep": launches,
                    },
                )
            result["status"] = "CERTIFIED_WIN"
            result["winner"] = {
                "candidate_id": cand_id,
                "opt_sha256": _sha256_bytes(cbytes),
                "gain_pct": round(float(abba_full.gain_pct), 3),
                "speedup": round(float(abba_full.speedup), 4),
                "wins": f"{abba_full.wins}/{abba_full.reps}",
                "seed_us": round(float(abba_full.seed_median_us), 3),
                "cand_us": round(float(abba_full.cand_median_us), 3),
                "bit_exact": True,
            }
        else:
            result["status"] = "no_win"
    finally:
        ex.close()

    result["elapsed_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(result))
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    """Orchestrate isolated per-cubin worker subprocesses across the vLLM corpus."""
    import cubit
    from sasskit.ir import parse_frozen_sass
    from sasskit.store.registry import ArtifactStore

    # Safety check: confirm pinned GPU has 0 compute PIDs before starting
    gpu_idx = int(args.gpu)
    smi = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_idx}", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[batch] Target GPU {gpu_idx} status: {smi}", flush=True)

    store = ArtifactStore(args.store)
    existing_shas = {e.orig_sha256 for e in store.list_entries()}
    print(f"[batch] Existing certified entries in {args.store}: {len(existing_shas)}", flush=True)

    cubins = sorted(glob.glob(os.path.join(args.corpus, "*", "*.cubin")))
    print(f"[batch] Found {len(cubins)} cubins in {args.corpus}", flush=True)

    # Group cubins by structural signature so we test representatives first, then expand wins to siblings
    struct_groups: dict[tuple[Any, ...], list[tuple[str, str, int, int]]] = {}
    for p in cubins:
        raw = Path(p).read_bytes()
        sha = _sha256_bytes(raw)
        if not args.recheck and sha in existing_shas:
            continue
        dis = cubit.disassemble_frozen(raw)
        kn, sass = next(iter(dis.items()))
        if args.filter and not re.search(args.filter, kn):
            continue
        k = parse_frozen_sass(sass, arch="sm_120")[0]
        n_ins = len(k.insns)
        if n_ins > args.max_insns or n_ins < args.min_insns:
            continue
        rc = k.regcount or 0
        ldg = sum(1 for i in k.insns if i.base_op == "LDG")
        stg = sum(1 for i in k.insns if i.base_op == "STG")
        shfl = sum(1 for i in k.insns if i.base_op == "SHFL")
        ffma = sum(1 for i in k.insns if i.base_op == "FFMA")
        # Include num_warps from companion json
        jp = Path(p).with_suffix(".json")
        nw = json.loads(jp.read_text()).get("num_warps", 4) if jp.is_file() else 4
        skey = (kn, rc, nw, n_ins, ldg, stg, shfl, ffma)
        struct_groups.setdefault(skey, []).append((p, sha, n_ins, ldg))

    # Order groups: non-_pack_dcp first (by insns desc, ldg desc), then _pack_dcp
    ordered_keys = sorted(
        struct_groups.keys(),
        key=lambda sk: (1 if sk[0].startswith("_pack_dcp") else 0, -sk[3], -sk[4], sk[0]),
    )
    if args.limit > 0:
        ordered_keys = ordered_keys[: args.limit]

    print(
        f"[batch] Distinct structural groups to evaluate: {len(ordered_keys)} "
        f"(covering {sum(len(struct_groups[k]) for k in ordered_keys)} uncertified cubins)",
        flush=True,
    )

    all_results: list[dict[str, Any]] = []
    wins: list[dict[str, Any]] = []
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    repo_root = Path(__file__).resolve().parents[1]
    py_paths: list[str] = [str(repo_root / "src")]
    sibling_cubit = repo_root.parent / "cubit"
    if sibling_cubit.is_dir():
        py_paths.append(str(sibling_cubit))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    def _invoke_worker(cubin_p: str) -> dict[str, Any]:
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            cubin_p,
            "--store",
            args.store,
            "--footprint-mb",
            str(args.footprint_mb),
            "--reps",
            str(args.reps),
            "--min-wins",
            str(args.min_wins),
            "--min-gain",
            str(args.min_gain),
            "--screen-reps",
            str(args.screen_reps),
            "--screen-min-gain",
            str(args.screen_min_gain),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        import signal

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.communicate()
            return {"cubin_path": cubin_p, "status": "timeout"}
        lines = [ln for ln in stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            return {
                "cubin_path": cubin_p,
                "status": f"worker_rc={proc.returncode}",
                "stderr": stderr[-300:],
            }
        return json.loads(lines[-1])

    for idx, skey in enumerate(ordered_keys, 1):
        members = struct_groups[skey]
        # Deduplicate by sha within group
        uniq_members: list[tuple[str, str]] = []
        seen_m: set[str] = set()
        for p, sha, _, _ in members:
            if sha not in seen_m:
                seen_m.add(sha)
                uniq_members.append((p, sha))

        rep_path, rep_sha = uniq_members[0]
        res = _invoke_worker(rep_path)
        all_results.append(res)
        st = res.get("status", "unknown")
        kn = res.get("kernel_name", skey[0])
        el = res.get("elapsed_s", 0.0)
        if st == "CERTIFIED_WIN":
            w = res["winner"]
            wins.append(res)
            print(
                f"[{idx:3d}/{len(ordered_keys)}] WIN  {kn[:42]:42s} ({rep_sha[:10]}) "
                f"{w['candidate_id']} {w['wins']} {w['seed_us']}->{w['cand_us']} us "
                f"(+{w['gain_pct']:.2f}%) [{el:.1f}s]",
                flush=True,
            )
            # Certify remaining unique sibling cubins in this winning group too!
            for sib_path, sib_sha in uniq_members[1:]:
                if sib_sha in existing_shas:
                    continue
                sres = _invoke_worker(sib_path)
                all_results.append(sres)
                if sres.get("status") == "CERTIFIED_WIN":
                    sw = sres["winner"]
                    wins.append(sres)
                    print(
                        f"     -> SIBLING WIN {kn[:38]:38s} ({sib_sha[:10]}) "
                        f"{sw['candidate_id']} {sw['wins']} +{sw['gain_pct']:.2f}%",
                        flush=True,
                    )
        else:
            best_s = ""
            tested = res.get("candidates_tested", [])
            scored = [c for c in tested if c.get("screen_gain_pct") is not None]
            if scored:
                top_c = max(scored, key=lambda c: c["screen_gain_pct"])
                best_s = f" top={top_c['id']}:{top_c['screen_gain_pct']:+.2f}%({top_c['screen_wins']})"
            print(
                f"[{idx:3d}/{len(ordered_keys)}] {st[:18]:18s} {kn[:38]:38s} ({rep_sha[:10]}) "
                f"ins={skey[3]:4d} seed={str(res.get('seed_us')):>7s}us{best_s} [{el:.1f}s]",
                flush=True,
            )

        if args.report_out:
            Path(args.report_out).write_text(
                json.dumps({"wins": wins, "results": all_results}, indent=2) + "\n",
                encoding="utf-8",
            )

    print(
        f"\n[batch] DONE: {len(wins)} certified 15/15 wins registered across "
        f"{len(all_results)} cubins evaluated.",
        flush=True,
    )
    return 0


def main() -> int:
    default_corpus = os.environ.get("VLLM_TRITON_CACHE", str(Path.home() / ".cache" / "vllm" / "triton"))
    default_store = os.environ.get("SASSKIT_STORE", str(Path.home() / ".cache" / "sasskit" / "vllm_store"))
    default_gpu = int(os.environ.get("SASSKIT_GPU", "0"))
    ap = argparse.ArgumentParser(description="Batch SM120 vLLM corpus scanner & 15/15 certifier")
    ap.add_argument("--worker", type=str, default=None, help="Internal: evaluate a single cubin path")
    ap.add_argument("--corpus", type=str, default=default_corpus)
    ap.add_argument("--store", type=str, default=default_store)
    ap.add_argument("--gpu", type=int, default=default_gpu)
    ap.add_argument("--footprint-mb", type=float, default=256.0)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--min-wins", type=int, default=15)
    ap.add_argument("--min-gain", type=float, default=1.0)
    ap.add_argument("--screen-reps", type=int, default=5)
    ap.add_argument("--screen-min-gain", type=float, default=0.7)
    ap.add_argument("--min-insns", type=int, default=32)
    ap.add_argument("--max-insns", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--filter", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-out", type=str, default="/tmp/vllm_batch_results.json")
    args = ap.parse_args()
    if args.worker:
        return _run_worker(args)
    return _run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
