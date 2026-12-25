"""Unified `sasskit` v2 command-line interface.

Subcommands:
- `audit`        : Static 56-rule silicon-law linter for `.sass`, `.cubin`, `.o`, `.so`, `.whl`, `.nvlop`.
- `rewrite`      : Deterministic SASS->SASS silicon-law passes with Gate 0 + Gate 1 atomic rollback.
- `tune`         : Two-stage certified portfolio + M4.7 replay search (local GPU, NVL-os Zone B, or CPU-only).
- `graph`        : Track G multi-kernel dispatch, CUDA Graph update, and PDL sequence planner.
- `build-nvlop`  : Compile, repair (V1-V6 via live `nvl-verify`), and Ed25519-sign MegaVM `.nvlop` tasklets.
- `forge`        : Hot-loop contract extraction (`forge extract`) and symbolic SASS RA+assembly (`forge compile`).
- `patch`        : Static binary surgeon for `.cubin`, `.o`, `.so`, `.fatbin`, and `.whl` containers.
- `store`        : Content-addressed optimized cubin artifact registry (`register`, `list`, `verify`, `captured`).
- `fleet-watch`  : MegaVM Flight Recorder + captured store -> prioritized Zone B nightly queue manifest.
- `harvest-laws` : Day-1 architecture onboarding from verified `nvl-harvest` profiles -> `<arch>_laws.toml`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from sasskit import __version__
from sasskit.audit.engine import AuditEngine, load_profile
from sasskit.audit.report import format_json, format_markdown, format_terminal
from sasskit.backend.cubit_bridge import CubitBridge, CubitUnavailableError, canonical_arch
from sasskit.backend.fatbin import ELF_MAGIC, FatbinError, extract_cubins
from sasskit.backend.nvl_bridge import (
    BLACKWELL_MAX_UREGS,
    NvlBridgeError,
    NvlTraydClient,
)
from sasskit.backend.patcher import PatchError, patch_binary
from sasskit.certify.bench_local import (
    BenchExecutor,
    CudaDriverBenchExecutor,
    PersistentSubprocessBenchExecutor,
    SubprocessBenchExecutor,
)
from sasskit.certify.bench_zoneb import ZoneBBenchExecutor
from sasskit.deploy.fleet_watch import FleetWatcher
from sasskit.deploy.harvest import (
    HarvestIntegrityError,
    derive_arch_laws,
    load_harvest_profile,
    render_laws_toml,
)
from sasskit.forge.extract import extract_hot_loop_contract
from sasskit.forge.symbolic import compile_symbolic_sass
from sasskit.nvlop.builder import (
    NvlopBuildConfig,
    NvlopBuildError,
    build_tasklet_sass,
)
from sasskit.nvlop.canary import sign_and_certify_nvlop
from sasskit.nvlop.fixer import NvlopFixer
from sasskit.rewrite.pipeline import RewritePipeline
from sasskit.store.registry import ArtifactStore
from sasskit.tune.orchestrator import TuneConfig, TuneOrchestrator

_TEXT_SASS_SUFFIXES = (".sass", ".cuasm", ".txt")


# ---------------------------------------------------------------------------
# Shared CLI Helpers
# ---------------------------------------------------------------------------


def _err(cmd: str, message: str) -> None:
    sys.stderr.write(f"sasskit {cmd}: error: {message}\n")


def _is_hex64(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)


def _write_text_or_stdout(target: str, text: str) -> bool:
    """Write ``text`` to stdout if ``target == '-'`` else to file path. Returns True if stdout used."""
    if target == "-":
        sys.stdout.write(text)
        return True
    dest = Path(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return False


def _write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _is_sass_text_file(path: Path) -> bool:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(_TEXT_SASS_SUFFIXES):
        return True
    head = path.read_bytes()[:16]
    if head[:4] in (ELF_MAGIC, b"PK\x03\x04"):
        return False
    if len(head) >= 4 and head[:4] == b"\x50\xed\x55\xba":  # FATBIN_MAGIC
        return False
    return False


def _select_cubin(path: Path, arch: str) -> tuple[bytes, str]:
    """Extract the target cubin bytes and resolved canonical arch from a binary container."""
    extracted = extract_cubins(path)
    cubins = [c for c in extracted if c.kind == "cubin"]
    if not cubins:
        raise FatbinError(f"No CUDA cubins found inside {path}")

    req_arch = canonical_arch(arch)
    if req_arch not in ("auto", "unknown"):
        matching = [c for c in cubins if canonical_arch(c.arch) in (req_arch, "unknown")]
        if matching:
            cubins = matching

    chosen = cubins[0]
    resolved_arch = req_arch if req_arch not in ("auto", "unknown") else canonical_arch(chosen.arch)
    if resolved_arch in ("auto", "unknown"):
        resolved_arch = "sm_120"
    return chosen.data, resolved_arch


def _load_sass_or_cubin(
    input_path: Path,
    *,
    arch: str,
    kernel: str | None,
    bridge: CubitBridge,
) -> tuple[str, bytes | None, str, str | None]:
    """Load ``(sass_text, template_cubin_or_None, resolved_arch, selected_kernel_name)``."""
    if _is_sass_text_file(input_path):
        sass_text = input_path.read_text(encoding="utf-8")
        resolved_arch = canonical_arch(arch)
        if resolved_arch in ("auto", "unknown"):
            if ";; era=sm100" in sass_text:
                resolved_arch = "sm_103a"
            else:
                from sasskit.ir.model import parse_frozen_sass

                parsed = parse_frozen_sass(sass_text, arch="auto")
                if parsed and parsed[0].arch not in ("auto", "unknown"):
                    resolved_arch = parsed[0].arch
                else:
                    resolved_arch = "sm_120"
        return sass_text, None, resolved_arch, kernel

    cubin_bytes, resolved_arch = _select_cubin(input_path, arch)
    # Disassemble all kernels so -k <substring> works as promised in --help
    # (exact match first, then shortest substring match).
    kmap = bridge.disassemble_frozen(cubin_bytes, kernel=None, arch=resolved_arch)
    if not kmap:
        raise ValueError(f"No kernels found when disassembling {input_path} (kernel={kernel!r})")

    selected_name: str
    if kernel and kernel in kmap:
        selected_name = kernel
    elif kernel:
        matches = [k for k in kmap if kernel in k]
        if not matches:
            raise ValueError(f"Kernel {kernel!r} not found in {input_path}; available: {sorted(kmap)}")
        selected_name = sorted(matches, key=len)[0]
    else:
        selected_name = next(iter(kmap))

    return kmap[selected_name], cubin_bytes, resolved_arch, selected_name


def _resolve_sign_key(spec: str | None) -> str | None:
    """Resolve ``--sign-key SEED_FILE_OR_HEX`` to a 64-hex Ed25519 seed string (or None)."""
    if spec is None:
        return None
    raw_spec = spec.strip()
    if not raw_spec:
        raise ValueError("--sign-key must not be empty")

    p = Path(raw_spec)
    if p.is_file():
        data = p.read_bytes()
        if len(data) == 32:
            return data.hex()
        txt = data.decode("utf-8", errors="strict").strip()
        if txt.startswith("{"):
            obj = json.loads(txt)
            if not isinstance(obj, dict) or "seed_hex" not in obj:
                raise ValueError(f"JSON key file {p} does not contain 'seed_hex'")
            seed = str(obj["seed_hex"]).strip()
            if not _is_hex64(seed):
                raise ValueError(f"Invalid 'seed_hex' in {p}: expected 64 hex chars")
            return seed.lower()
        if _is_hex64(txt):
            return txt.lower()
        raise ValueError(f"Unsupported key file format in {p}: expected 64-hex seed, 32 raw bytes, or JSON with 'seed_hex'")

    if _is_hex64(raw_spec):
        return raw_spec.lower()
    raise ValueError(
        f"Invalid --sign-key {raw_spec!r}: expected an existing seed file or a 64-hex Ed25519 seed"
    )


def _extract_speedup_from_cert(cert_path: Path) -> float | None:
    try:
        obj = json.loads(cert_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    for candidate in (obj, obj.get("best_cert")):
        if isinstance(candidate, dict):
            abba = candidate.get("abba")
            if isinstance(abba, dict) and abba.get("speedup") is not None:
                return float(abba["speedup"])
            if candidate.get("speedup") is not None:
                return float(candidate["speedup"])
    return None


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def _cmd_audit(args: argparse.Namespace) -> int:
    enabled = {r.strip() for r in args.rules.split(",") if r.strip()} if args.rules else None
    disabled = {r.strip() for r in args.exclude.split(",") if r.strip()} if args.exclude else None

    engine = AuditEngine(enabled_rules=enabled, disabled_rules=disabled)
    report = engine.audit_file(args.input, arch=args.arch, kernel=args.kernel)

    wrote_stdout = False

    if args.json is not None:
        json_text = format_json(report)
        wrote_stdout = _write_text_or_stdout(args.json, json_text) or wrote_stdout

    if args.markdown is not None:
        md_text = format_markdown(report)
        wrote_stdout = _write_text_or_stdout(args.markdown, md_text) or wrote_stdout

    if not wrote_stdout:
        sys.stdout.write(format_terminal(report, color=sys.stdout.isatty() and not args.no_color))

    if args.fail_on and report.has_severity_at_least(args.fail_on):
        return 1
    return 0


def _cmd_rewrite(args: argparse.Namespace) -> int:
    pass_specs: list[str] = []
    profile_arch: str | None = None

    if args.profile:
        from sasskit.tune.portfolio import glm54_profile

        try:
            gp = glm54_profile(args.profile)
            prof_passes = list(gp.passes)
            p_arch: str | None = gp.arch
        except KeyError:
            prof = load_profile(args.profile)
            prof_passes = prof.get("passes", {}).get("enabled", [])
            raw_arch = prof.get("profile", {}).get("arch")
            p_arch = str(raw_arch) if raw_arch else None
        for p in prof_passes:
            p_str = str(p).strip()
            if p_str and p_str not in pass_specs:
                pass_specs.append(p_str)
        if p_arch:
            profile_arch = p_arch

    if args.passes:
        for item in args.passes.split(","):
            tok = item.strip()
            if tok and tok not in pass_specs:
                pass_specs.append(tok)

    if not pass_specs:
        _err("rewrite", "specify --passes PASS1,PASS2 and/or --profile NAME")
        return 2

    in_path = Path(args.input)
    if not in_path.is_file():
        _err("rewrite", f"input file not found: {in_path}")
        return 2

    eff_arch = args.arch
    if canonical_arch(eff_arch) in ("auto", "unknown") and profile_arch:
        eff_arch = profile_arch

    bridge = CubitBridge()
    sass_text, template_bytes, resolved_arch, kname = _load_sass_or_cubin(
        in_path,
        arch=eff_arch,
        kernel=args.kernel,
        bridge=bridge,
    )

    pipeline = RewritePipeline(bridge=bridge)
    result = pipeline.run(
        sass_text,
        pass_specs,
        arch=resolved_arch,
        kernel_name=kname,
        template_bytes=template_bytes,
    )

    output_written: str | None = None
    if args.output:
        out_path = Path(args.output)
        if out_path.suffix.lower() == ".cubin":
            if result.final_cubin is None:
                _err("rewrite", "cannot write .cubin output: cubit assembly did not produce cubin bytes")
                return 1
            _write_bytes(out_path, result.final_cubin)
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(result.final_sass, encoding="utf-8")
        output_written = str(out_path)

    payload: dict[str, Any] = {
        "schema_version": "sasskit-rewrite-1",
        "input": str(in_path),
        "output": output_written,
        "arch": result.arch,
        "kernel_name": result.kernel_name,
        "changed": result.final_sass != result.original_sass,
        "cubin_bytes_len": len(result.final_cubin) if result.final_cubin is not None else 0,
        "applied_passes": sum(1 for r in result.pass_results if r.applied),
        "rolled_back_passes": sum(1 for r in result.pass_results if r.rolled_back),
        "total_sites_applied": sum(r.sites_applied for r in result.pass_results),
        "pass_results": [
            {
                "pass_name": r.pass_name,
                "applied": r.applied,
                "sites_found": r.sites_found,
                "sites_applied": r.sites_applied,
                "rolled_back": r.rolled_back,
                "rollback_reason": r.rollback_reason,
                "detail": r.detail,
            }
            for r in result.pass_results
        ],
    }

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(
            args.json, json.dumps(payload, indent=2, sort_keys=False) + "\n"
        )

    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit rewrite: kernel={result.kernel_name} arch={result.arch} "
            f"applied={payload['applied_passes']}/{len(result.pass_results)} "
            f"sites={payload['total_sites_applied']} rolled_back={payload['rolled_back_passes']}"
            + (f" -> {output_written}" if output_written else "")
            + "\n"
        )
        for r in result.pass_results:
            status = "APPLIED" if r.applied else ("ROLLED_BACK" if r.rolled_back else "SKIPPED")
            reason = f" ({r.rollback_reason})" if r.rollback_reason else (f" ({r.detail})" if r.detail else "")
            sys.stdout.write(
                f"  - {r.pass_name}: {status} [sites {r.sites_applied}/{r.sites_found}]{reason}\n"
            )

    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        _err("tune", f"input file not found: {in_path}")
        return 2

    # Resolve executor mode
    exec_mode: str = args.executor
    if exec_mode is None:
        if args.trayd_sock:
            exec_mode = "zone-b"
        elif args.bench_cmd:
            exec_mode = "local"
        else:
            exec_mode = "cpu-only"

    executor: BenchExecutor | None = None
    run_silicon = False
    if exec_mode == "cpu-only":
        executor = None
        run_silicon = False
    elif exec_mode == "local":
        dev = int(getattr(args, "device", 0) or 0)
        if args.bench_cmd:
            if getattr(args, "bench_daemon", False):
                executor = PersistentSubprocessBenchExecutor(args.bench_cmd, device=dev)
            else:
                executor = SubprocessBenchExecutor(args.bench_cmd, device=dev)
        elif (
            in_path.suffix.lower() == ".cubin"
            and in_path.with_suffix(".json").is_file()
            and in_path.with_suffix(".ttir").is_file()
        ):
            executor = CudaDriverBenchExecutor.from_triton_cubin(in_path, device=dev)
        else:
            executor = CudaDriverBenchExecutor(device=dev)
        run_silicon = True
    elif exec_mode == "zone-b":
        sock = args.trayd_sock or os.environ.get("NVL_TRAYD_SOCK")
        if not sock:
            _err("tune", "--executor zone-b requires --trayd-sock PATH (or NVL_TRAYD_SOCK)")
            return 2
        executor = ZoneBBenchExecutor(
            socket_path=sock,
            cmd_template=args.bench_cmd or (),
            sm_slice=args.sm_slice if args.sm_slice is not None else 32,
        )
        run_silicon = True
    else:
        _err("tune", f"unsupported executor: {exec_mode!r}")
        return 2

    bridge = CubitBridge()
    if _is_sass_text_file(in_path):
        seed_sass, _, resolved_arch, kname = _load_sass_or_cubin(
            in_path,
            arch=args.arch,
            kernel=args.kernel,
            bridge=bridge,
        )
        seed_cubin, _meta = bridge.asm_standalone(seed_sass, arch=resolved_arch)
        standalone = True
    else:
        seed_cubin, resolved_arch = _select_cubin(in_path, args.arch)
        seed_sass = None
        kname = args.kernel
        standalone = False

    out_path = Path(args.output) if args.output else None
    out_is_sass = out_path is not None and out_path.suffix.lower() == ".sass"

    cfg = TuneConfig(
        arch=resolved_arch,
        kernel_name=kname,
        profile=args.profile,
        max_workers=max(1, int(args.workers)),
        stage1_top_k=max(1, int(args.top_k)),
        stage2_enabled=bool(args.stage2),
        skip_stage1_portfolio=bool(getattr(args, "rewrite_only", False)),
        stage1_large_insn_limit=int(getattr(args, "stage1_large_limit", 5000)),
        standalone=standalone,
        run_silicon=run_silicon,
        max_silicon_evals=max(1, int(args.top_k)),
        power_mode=args.power_mode,
        physics_model=None if getattr(args, "physics_model", "none") == "none" else args.physics_model,
        sm_slice=args.sm_slice,
        output_cubin_path=None if out_is_sass else (str(out_path) if out_path else None),
        output_cert_path=str(args.cert) if args.cert else None,
    )

    orch = TuneOrchestrator(bridge=bridge, executor=executor)
    try:
        result = orch.tune(seed_cubin, seed_sass, config=cfg)
    finally:
        if executor is not None and hasattr(executor, "close"):
            try:
                executor.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    if out_is_sass and out_path is not None and result.best_sass is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.best_sass, encoding="utf-8")

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(
            args.json, json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n"
        )

    if not wrote_stdout:
        status = "ACCEPTED" if result.accepted else "REJECTED"
        sys.stdout.write(
            f"sasskit tune [{status}]: kernel={result.kernel_name} arch={result.arch} "
            f"executor={exec_mode} stage1={result.stage1_passed} stage2={result.stage2_passed} "
            f"silicon={result.silicon_evaluated} cost={result.seed_cost:.1f}->{result.best_cost:.1f} "
            f"elapsed={result.elapsed_s:.2f}s\n"
        )
        if result.detail:
            sys.stdout.write(f"  {result.detail}\n")
        if out_path is not None and result.best_cubin is not None:
            sys.stdout.write(f"  output: {out_path}\n")
        if args.cert:
            sys.stdout.write(f"  cert:   {args.cert}\n")

    return 0 if result.accepted else 1


def _is_raw_sass_binary(path: Path, raw: bytes) -> bool:
    if not raw or raw[:4] == ELF_MAGIC:
        return False
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith((".sass.bin", ".bin")) and len(raw) % 16 == 0:
        return True
    if len(raw) % 16 == 0:
        try:
            raw.decode("utf-8")
            return False
        except UnicodeDecodeError:
            return True
    return False


def _cmd_build_nvlop(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        _err("build-nvlop", f"input file not found: {in_path}")
        return 2

    seed_hex = _resolve_sign_key(args.sign_key)
    canon_arch = canonical_arch(args.arch)
    tasklet_name = args.name or args.symbol or in_path.stem

    bridge = CubitBridge()
    raw_in = in_path.read_bytes()
    build_info: dict[str, Any] = {}

    if _is_raw_sass_binary(in_path, raw_in):
        raw_sass = raw_in
        build_info = {
            "source_mode": "raw_sass_bin",
            "n_insns": len(raw_sass) // 16,
            "code_bytes": len(raw_sass),
            "lowered_exits": 0,
            "stripped_trailing_nops": 0,
        }
    else:
        bcfg = NvlopBuildConfig(
            name=tasklet_name,
            arch=canon_arch,
            max_regs=int(args.max_regs),
            max_uregs=int(args.max_uregs),
            ret_mode=args.ret_mode,
            strict_tma_sfi=bool(args.strict_tma_sfi),
            symbol=args.symbol,
        )
        built = build_tasklet_sass(in_path, bcfg, bridge=bridge)
        raw_sass = built.raw_sass
        build_info = built.to_dict()

    # Iterative V1-V6 repair loop via live `nvl-verify --daemon`
    fixer = NvlopFixer(bridge=bridge, max_rounds=5, arch=canon_arch)
    fix_res = fixer.fix(
        raw_sass,
        max_regs=int(args.max_regs),
        max_uregs=int(args.max_uregs),
        ret_mode=args.ret_mode,
        strict_dep_floors=True,
        require_ret_drain_all=True,
        strict_tma_sfi=bool(args.strict_tma_sfi),
    )

    if not fix_res.ok:
        payload_fail = {
            "schema_version": "sasskit-nvlop-1",
            "ok": False,
            "name": tasklet_name,
            "arch": canon_arch,
            "build": build_info,
            "fix": fix_res.to_dict(),
            "verdict": None,
        }
        if args.json is not None:
            _write_text_or_stdout(args.json, json.dumps(payload_fail, indent=2) + "\n")
        _err("build-nvlop", f"V1-V6 verification/repair failed: {fix_res.detail}")
        return 1

    trayd_client = NvlTraydClient(args.trayd_sock) if args.trayd_sock else None
    verdict = sign_and_certify_nvlop(
        fix_res.raw_sass,
        args.output,
        name=tasklet_name,
        arch=canon_arch,
        max_regs=int(args.max_regs),
        max_uregs=int(args.max_uregs),
        ret_mode=args.ret_mode,
        strict_tma_sfi=bool(args.strict_tma_sfi),
        seed_hex=seed_hex,
        trayd_client=trayd_client,
    )

    payload = {
        "schema_version": "sasskit-nvlop-1",
        "ok": verdict.ok,
        "name": tasklet_name,
        "arch": canon_arch,
        "build": build_info,
        "fix": fix_res.to_dict(),
        "verdict": verdict.to_dict(),
    }

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(args.json, json.dumps(payload, indent=2) + "\n")

    if not verdict.ok:
        _err("build-nvlop", verdict.detail)
        return 1

    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit build-nvlop [PASS]: {verdict.nvlop_path} "
            f"(name={verdict.name}, arch={verdict.arch}, rounds={fix_res.rounds}, "
            f"repairs={len(fix_res.steps)}, sha256={verdict.sass_sha256[:16]}..., "
            f"pubkey={verdict.pubkey_hex[:12]}...)\n"
        )
    return 0


def _cmd_forge_extract(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        _err("forge extract", f"input file not found: {in_path}")
        return 2

    bridge = CubitBridge()
    sass_text, _tpl, resolved_arch, kname = _load_sass_or_cubin(
        in_path,
        arch=args.arch,
        kernel=args.kernel,
        bridge=bridge,
    )

    contract = extract_hot_loop_contract(
        sass_text,
        kernel_name=kname,
        loop_idx=int(args.loop),
        bridge=bridge,
    )
    if canonical_arch(args.arch) not in ("auto", "unknown"):
        contract.arch = resolved_arch

    spec_json = json.dumps(contract.to_dict(), indent=2, sort_keys=False) + "\n"
    if args.output is None or args.output == "-":
        sys.stdout.write(spec_json)
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(spec_json, encoding="utf-8")
        sys.stdout.write(
            f"sasskit forge extract: kernel={contract.kernel_name} arch={contract.arch} "
            f"loop={contract.loop_idx} insns=[{contract.body_start},{contract.body_end}) "
            f"live_in_r={len(contract.live_in_r)} live_out_r={len(contract.live_out_r)} "
            f"-> {out_path}\n"
        )
    return 0


def _cmd_forge_compile(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        _err("forge compile", f"input file not found: {in_path}")
        return 2

    symbolic_sass = in_path.read_text(encoding="utf-8")
    tpl_bytes = Path(args.template).read_bytes() if args.template else None

    bridge = CubitBridge()
    res = compile_symbolic_sass(
        symbolic_sass,
        arch=args.arch,
        bridge=bridge,
        template_bytes=tpl_bytes,
        no_share=bool(args.no_share),
    )

    out_written: str | None = None
    if res.ok and args.output:
        out_path = Path(args.output)
        if out_path.suffix.lower() == ".sass":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(res.allocated_sass, encoding="utf-8")
        else:
            if res.cubin_bytes is None:
                _err("forge compile", "assembly produced no cubin bytes")
                return 1
            _write_bytes(out_path, res.cubin_bytes)
        out_written = str(out_path)

    payload = res.to_dict()
    payload["input"] = str(in_path)
    payload["output"] = out_written
    payload["arch"] = canonical_arch(args.arch)

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(args.json, json.dumps(payload, indent=2) + "\n")

    if not res.ok:
        _err("forge compile", res.error or "symbolic compile failed")
        return 1

    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit forge compile [OK]: arch={payload['arch']} regcount={res.regcount} "
            f"watermark_r={res.watermark_r} peak_live_r={res.peak_live_r} "
            f"bytes={len(res.cubin_bytes or b'')}"
            + (f" -> {out_written}" if out_written else "")
            + "\n"
        )
    return 0


def _cmd_patch(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        _err("patch", f"input binary not found: {in_path}")
        return 2

    replacements: dict[str, bytes] = {}
    for spec in args.replace:
        if "=" not in spec:
            _err("patch", f"invalid --replace spec {spec!r}; expected ORIG_OR_SHA=NEW_CUBIN")
            return 2
        lhs, rhs = spec.split("=", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if not lhs or not rhs:
            _err("patch", f"invalid --replace spec {spec!r}; both sides must be non-empty")
            return 2

        new_path = Path(rhs)
        if not new_path.is_file():
            _err("patch", f"replacement cubin not found: {new_path}")
            return 2
        new_bytes = new_path.read_bytes()

        if lhs == "*":
            orig_key = "*"
        elif Path(lhs).is_file():
            orig_key = hashlib.sha256(Path(lhs).read_bytes()).hexdigest()
        elif _is_hex64(lhs):
            orig_key = lhs.lower()
        else:
            _err(
                "patch",
                f"invalid replacement key {lhs!r}: expected an existing cubin path, 64-hex SHA-256, or '*'",
            )
            return 2

        replacements[orig_key] = new_bytes

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = in_path.with_name(f"{in_path.stem}.patched{in_path.suffix}")

    bridge: CubitBridge | None = None
    if not args.skip_disasm_check:
        cand_bridge = CubitBridge()
        if cand_bridge.has_v2_api:
            bridge = cand_bridge

    report = patch_binary(in_path, replacements, out_path, bridge=bridge)

    payload = {
        "schema_version": "sasskit-patch-1",
        "input_path": report.input_path,
        "output_path": report.output_path,
        "container_kind": report.container_kind,
        "replacements_applied": report.replacements_applied,
        "orig_size": report.orig_size,
        "new_size": report.new_size,
        "verified_roundtrip": report.verified_roundtrip,
        "details": report.details,
    }

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(args.json, json.dumps(payload, indent=2) + "\n")

    if report.replacements_applied == 0:
        _err("patch", f"no matching cubins replaced in {in_path}")
        return 1

    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit patch [OK]: {report.container_kind} applied={report.replacements_applied} "
            f"size={report.orig_size}->{report.new_size}B verified={report.verified_roundtrip} "
            f"-> {report.output_path}\n"
        )
    return 0 if report.verified_roundtrip else 1


def _resolve_store_dir(args: argparse.Namespace, subcmd: str) -> Path | None:
    raw = args.store or os.environ.get("SASSKIT_STORE")
    if not raw:
        _err(f"store {subcmd}", "specify --store DIR (or set SASSKIT_STORE)")
        return None
    return Path(raw)


def _cmd_store_register(args: argparse.Namespace) -> int:
    store_dir = _resolve_store_dir(args, "register")
    if store_dir is None:
        return 2

    cert_path = Path(args.cert) if args.cert else None
    if cert_path is not None and not cert_path.is_file():
        _err("store register", f"cert file not found: {cert_path}")
        return 2

    speedup = args.speedup
    if speedup is None and cert_path is not None:
        speedup = _extract_speedup_from_cert(cert_path)

    store = ArtifactStore(store_dir)
    entry = store.register(
        args.orig,
        args.opt,
        arch=args.arch,
        kernel_name=args.kernel or "",
        sm_slice=int(args.sm_slice),
        cert=cert_path,
        speedup=speedup,
    )

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(
            args.json, json.dumps(entry.to_dict(), indent=2, sort_keys=True) + "\n"
        )

    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit store register [OK]: orig={entry.orig_sha256[:16]}... "
            f"-> opt={entry.opt_sha256[:16]}... arch={entry.arch} "
            f"sm_slice={entry.sm_slice} kernel={entry.kernel_name or '-'} "
            f"blob={entry.rel_path}\n"
        )
    return 0


def _cmd_store_list(args: argparse.Namespace) -> int:
    store_dir = _resolve_store_dir(args, "list")
    if store_dir is None:
        return 2

    entries = ArtifactStore(store_dir).list_entries()
    wrote_stdout = False
    if args.json is not None:
        payload = [e.to_dict() for e in entries]
        wrote_stdout = _write_text_or_stdout(args.json, json.dumps(payload, indent=2) + "\n")

    if not wrote_stdout:
        if not entries:
            sys.stdout.write(f"sasskit store list: 0 entries in {store_dir}\n")
        else:
            sys.stdout.write(f"sasskit store list: {len(entries)} entry(ies) in {store_dir}\n")
            for e in entries:
                sp = f" speedup={e.speedup:.3f}x" if e.speedup is not None else ""
                sys.stdout.write(
                    f"  orig={e.orig_sha256[:16]}.. opt={e.opt_sha256[:16]}.. "
                    f"arch={e.arch} sm_slice={e.sm_slice} kernel={e.kernel_name or '-'}{sp}\n"
                )
    return 0


def _cmd_store_verify(args: argparse.Namespace) -> int:
    store_dir = _resolve_store_dir(args, "verify")
    if store_dir is None:
        return 2

    store = ArtifactStore(store_dir)
    errors = store.verify_integrity()
    entries_count = len(store.list_entries()) if store.index_json_path.is_file() else 0
    ok = len(errors) == 0

    wrote_stdout = False
    if args.json is not None:
        payload = {
            "ok": ok,
            "store": str(store_dir),
            "entries": entries_count,
            "errors": errors,
        }
        wrote_stdout = _write_text_or_stdout(args.json, json.dumps(payload, indent=2) + "\n")

    if not wrote_stdout:
        if ok:
            sys.stdout.write(
                f"sasskit store verify [OK]: {entries_count} entry(ies) verified in {store_dir}\n"
            )
        else:
            sys.stdout.write(
                f"sasskit store verify [FAIL]: {len(errors)} integrity error(s) in {store_dir}\n"
            )
            for err in errors:
                sys.stdout.write(f"  - {err}\n")

    return 0 if ok else 1


def _cmd_store_captured(args: argparse.Namespace) -> int:
    store_dir = _resolve_store_dir(args, "captured")
    if store_dir is None:
        return 2

    records = ArtifactStore(store_dir).list_captured()
    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(args.json, json.dumps(records, indent=2) + "\n")

    if not wrote_stdout:
        sys.stdout.write(f"sasskit store captured: {len(records)} captured cubin(s) in {store_dir}\n")
        for r in records:
            apis = ",".join(r.get("apis", ())) or "-"
            sys.stdout.write(
                f"  sha={r['sha256'][:16]}.. arch={r.get('arch', 'unknown')} "
                f"size={r.get('size', 0)}B events={r.get('event_count', 0)} apis={apis}\n"
            )
    return 0


def _cmd_fleet_watch(args: argparse.Namespace) -> int:
    if not args.flight_ring and not args.store:
        _err("fleet-watch", "specify at least one of --flight-ring FILE or --store DIR")
        return 2

    flight_path: Path | None = None
    if args.flight_ring:
        flight_path = Path(args.flight_ring)
        if not flight_path.is_file():
            _err("fleet-watch", f"flight-ring file not found: {flight_path}")
            return 2

    store_path: Path | None = Path(args.store) if args.store else None
    nvlop_dir: Path | None = Path(args.nvlop_dir) if args.nvlop_dir else None

    watcher = FleetWatcher()
    out_file = Path(args.output) if (args.output and args.output != "-") else None
    items = watcher.build_nightly_queue(
        flight_data=flight_path,
        store_root=store_path,
        arch=args.arch,
        max_items=int(args.max_items),
        nvlop_dir=nvlop_dir,
        manifest_path=out_file,
    )
    manifest = watcher.export_manifest(items, out_path=None, arch=args.arch)
    manifest_json = json.dumps(manifest, indent=2, sort_keys=False) + "\n"

    wrote_stdout = False
    if args.output == "-":
        sys.stdout.write(manifest_json)
        wrote_stdout = True
    if args.json is not None:
        wrote_stdout = _write_text_or_stdout(args.json, manifest_json) or wrote_stdout

    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit fleet-watch: {len(items)} item(s) prioritized for Zone B (arch={manifest['arch']})"
            + (f" -> {out_file}" if out_file else "")
            + "\n"
        )
        for rank, it in enumerate(items, start=1):
            sys.stdout.write(
                f"  #{rank:02d} [{it.kind}] {it.identifier} arch={it.arch} "
                f"score={it.priority_score:.2f} passes={','.join(it.recommended_passes)}\n"
            )
    return 0


def _cmd_harvest_laws(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        _err("harvest-laws", f"harvest profile not found: {in_path}")
        return 2

    profile = load_harvest_profile(in_path, verify_integrity=True)
    base_laws = Path(args.base_laws) if args.base_laws else None
    laws = derive_arch_laws(profile, base_laws_path=base_laws)
    toml_text = render_laws_toml(laws)

    wrote_stdout = False
    if args.output is not None:
        wrote_stdout = _write_text_or_stdout(args.output, toml_text) or wrote_stdout

    if args.json is not None:
        wrote_stdout = (
            _write_text_or_stdout(args.json, json.dumps(laws, indent=2, sort_keys=True) + "\n")
            or wrote_stdout
        )

    if not wrote_stdout:
        if args.output is not None:
            sys.stdout.write(
                f"sasskit harvest-laws [OK]: arch={profile.arch_sm} device={profile.device_name!r} "
                f"sms={profile.total_sms} safe_persist_l2={laws['l2_policy']['persist_l2_ceiling_bytes']}B "
                f"-> {args.output}\n"
            )
        else:
            sys.stdout.write(toml_text)
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    """Track G multi-kernel graph sequence composition & PDL carveout/dispatch optimizer."""
    from sasskit.physics.dispatch import GraphOpOption, search_graph_composition
    from sasskit.physics.model import FittedStateModel

    in_path = Path(args.input)
    if not in_path.is_file():
        _err("graph", f"graph spec JSON not found: {in_path}")
        return 2

    spec = json.loads(in_path.read_text(encoding="utf-8"))
    arch = canonical_arch(args.arch or spec.get("arch", "sm_120"))
    raw_stages = spec.get("stages", [])
    if not isinstance(raw_stages, list) or not raw_stages:
        _err("graph", "graph spec JSON must contain non-empty 'stages' list")
        return 2

    stages: list[list[GraphOpOption]] = []
    for st in raw_stages:
        opts: list[GraphOpOption] = []
        for raw_opt in st:
            opts.append(
                GraphOpOption(
                    op_name=str(raw_opt["op_name"]),
                    variant_id=str(raw_opt["variant_id"]),
                    base_time_ms=float(raw_opt["base_time_ms"]),
                    power_w=float(raw_opt["power_w"]),
                    tdp_sensitivity=float(raw_opt.get("tdp_sensitivity", 0.0)),
                    launch_mode=raw_opt.get("launch_mode"),
                    param_bytes=int(raw_opt.get("param_bytes", 0)),
                    grid_ctas=int(raw_opt.get("grid_ctas", 148)),
                    smem_bytes=int(raw_opt.get("smem_bytes", 0)),
                    carveout_pct=raw_opt.get("carveout_pct"),
                    rf_occ_pct=float(raw_opt.get("rf_occ_pct", 0.0)),
                    uses_cond_switch=bool(raw_opt.get("uses_cond_switch", False)),
                    update_kind=raw_opt.get("update_kind"),
                    update_n_nodes=int(raw_opt.get("update_n_nodes", 1)),
                )
            )
        stages.append(opts)

    sm_raw = spec.get("state_model") or {}
    state_model = FittedStateModel(
        order=int(sm_raw.get("order", 2)),
        tau_fast_ms=float(sm_raw.get("tau_fast_ms", 1.5 if "103" in arch else 25.0)),
        tau_slow_ms=float(sm_raw.get("tau_slow_ms", 400.0)),
        weights=list(sm_raw.get("weights", [0.0, 0.25, 0.10])),
        train_rmse_pct=float(sm_raw.get("train_rmse_pct", 0.0)),
        val_rmse_pct=float(sm_raw.get("val_rmse_pct", 0.0)),
    )

    res = search_graph_composition(
        stages,
        state_model,
        init_h_fast=float(args.init_h_fast),
        init_h_slow=float(args.init_h_slow),
        beam_width=int(args.beam_width),
        terminal_weight=float(args.terminal_weight),
        arch=arch,
        b300_barrier_local_die=bool(args.b300_local_die),
    )
    payload = {"schema_version": "sasskit-graph-1", "arch": arch, **res}

    wrote_stdout = False
    if args.json is not None:
        wrote_stdout = (
            _write_text_or_stdout(args.json, json.dumps(payload, indent=2, sort_keys=True) + "\n")
            or wrote_stdout
        )
    if not wrote_stdout:
        sys.stdout.write(
            f"sasskit graph [OK]: arch={arch} total={res['predicted_total_ms']:.4f} ms "
            f"(launch={res['launch_overhead_ms'] * 1000.0:.2f} us) "
            f"seq={' -> '.join(res['best_sequence'])}\n"
        )
        for adv in res["advisories"]:
            sys.stdout.write(f"  [advisory] {adv}\n")
    return 0


# ---------------------------------------------------------------------------
# Argument Parser Construction
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sasskit",
        description="sasskit v2 — Post-compilation Blackwell SASS auditor, rewriter, TDP/DVFS physics engine (sasskit.physics), tuner, and .nvlop factory",
    )
    parser.add_argument("--version", action="version", version=f"sasskit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. audit
    p_audit = sub.add_parser(
        "audit",
        help="Static 56-rule silicon-law audit of .sass / .cubin / .o / .so / .whl / .nvlop",
    )
    p_audit.add_argument("input", help="Path to .sass, .cubin, .o, .so, .whl, or .nvlop file")
    p_audit.add_argument(
        "--arch",
        default="auto",
        help="Target SM architecture (auto, sm_120, sm_103a, sm_100a, sm_121a)",
    )
    p_audit.add_argument("-k", "--kernel", default=None, help="Filter to kernel name (exact or substring)")
    p_audit.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit JSON report to stdout (bare --json) or write to PATH",
    )
    p_audit.add_argument(
        "--markdown",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit Markdown report to stdout (bare --markdown) or write to PATH",
    )
    p_audit.add_argument(
        "--rules",
        default=None,
        help="Comma-separated allowlist of rule IDs (e.g. COM-001,S103-001)",
    )
    p_audit.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated denylist of rule IDs",
    )
    p_audit.add_argument(
        "--fail-on",
        choices=("critical", "high", "medium", "low", "info"),
        default=None,
        help="Exit with code 1 if any finding meets or exceeds this severity",
    )
    p_audit.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal output")
    p_audit.set_defaults(func=_cmd_audit)

    # 2. rewrite
    p_rewrite = sub.add_parser(
        "rewrite",
        help="Run deterministic SASS->SASS silicon-law rewrite passes with Gate 0+1 atomic rollback",
    )
    p_rewrite.add_argument("input", help="Path to .sass, .frozen.sass, .cubin, .o, .so, or .whl file")
    p_rewrite.add_argument("-k", "--kernel", default=None, help="Target kernel name (exact or substring)")
    p_rewrite.add_argument("--arch", default="auto", help="Target SM architecture (default: auto)")
    p_rewrite.add_argument(
        "--passes",
        default=None,
        help="Comma-separated pass list (e.g. reuse-inject,l2-policy:evict-first,b300-ffma2-ur)",
    )
    p_rewrite.add_argument(
        "--profile",
        default=None,
        help="Preset profile name from rules/profiles/ (e.g. sm120_llm_decode, b300_attn_tcgen05)",
    )
    p_rewrite.add_argument("-o", "--output", default=None, metavar="OUT", help="Write rewritten .sass or .cubin to OUT")
    p_rewrite.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit JSON pass summary to stdout (bare --json) or write to PATH",
    )
    p_rewrite.set_defaults(func=_cmd_rewrite)

    # 3. tune
    p_tune = sub.add_parser(
        "tune",
        help="Two-stage certified SchedConfig portfolio + M4.7 window replay search",
    )
    p_tune.add_argument("input", help="Path to .cubin, .o, .so, .whl, or .sass input")
    p_tune.add_argument("-k", "--kernel", default=None, help="Target kernel name")
    p_tune.add_argument("--arch", default="auto", help="Target SM architecture (default: auto)")
    p_tune.add_argument("--profile", default=None, help="Preset portfolio profile name")
    p_tune.add_argument(
        "--bench-cmd",
        default=None,
        metavar="CMD",
        help="External benchmark command template supporting {cubin}, {kernel}, {device}, {power_mode}",
    )
    p_tune.add_argument(
        "--bench-daemon",
        action="store_true",
        default=False,
        help="Keep --bench-cmd alive as a persistent line-delimited JSON-RPC daemon across AB/BA pairs (~10x faster Gate 3)",
    )
    p_tune.add_argument(
        "--device",
        type=int,
        default=0,
        metavar="ID",
        help="Logical CUDA device ordinal for local executor (default: 0, honors CUDA_VISIBLE_DEVICES)",
    )
    p_tune.add_argument(
        "--executor",
        choices=("local", "zone-b", "cpu-only"),
        default=None,
        help="Gate 3 silicon executor (default: zone-b if --trayd-sock, local if --bench-cmd, else cpu-only)",
    )
    p_tune.add_argument("--trayd-sock", default=None, metavar="PATH", help="nvl-trayd Unix socket path for Zone B")
    p_tune.add_argument("--sm-slice", type=int, default=None, metavar="N", help="SM slice count for Zone B / metadata")
    p_tune.add_argument(
        "--power-mode",
        choices=("iso-clock", "power-cap", "both"),
        default="iso-clock",
        help="Silicon power discipline mode (default: iso-clock)",
    )
    p_tune.add_argument(
        "--physics-model",
        choices=("none", "physics", "hybrid"),
        default="none",
        help="Built-in sasskit.physics TDP/DVFS/RF-bank Gate 2 triage model (default: none)",
    )
    p_tune.add_argument("--top-k", type=int, default=8, metavar="N", help="Top-K Stage 1 candidates to keep/evaluate")
    p_tune.add_argument("--workers", type=int, default=6, metavar="N", help="Parallel CPU worker count")
    p_tune.add_argument(
        "--stage2",
        action="store_true",
        default=False,
        help="Enable Stage 2 M4.7 windowed instruction replay search",
    )
    p_tune.add_argument(
        "--rewrite-only",
        "--skip-stage1-portfolio",
        dest="rewrite_only",
        action="store_true",
        default=False,
        help="Skip Stage 1 23-config SchedConfig portfolio and run only fast Stage 1b deterministic rewrites",
    )
    p_tune.add_argument(
        "--stage1-large-limit",
        type=int,
        default=5000,
        metavar="N",
        help="Auto-skip Stage 1 portfolio when kernel exceeds N instructions (default: 5000; 0 disables auto-skip)",
    )
    p_tune.add_argument("-o", "--output", default=None, metavar="OUT", help="Write winning .cubin (or .sass) to OUT")
    p_tune.add_argument("--cert", default=None, metavar="CERT_JSON", help="Write full certification JSON to CERT_JSON")
    p_tune.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit tune result JSON to stdout (bare --json) or write to PATH",
    )
    p_tune.set_defaults(func=_cmd_tune)

    # 4. build-nvlop
    p_nvlop = sub.add_parser(
        "build-nvlop",
        help="Compile, V1-V6 repair via live nvl-verify, and Ed25519-sign MegaVM .nvlop tasklets",
    )
    p_nvlop.add_argument("input", help="Path to .cubin, .sass, or raw 128-bit .sass.bin tasklet")
    p_nvlop.add_argument("--symbol", default=None, metavar="SYM", help="Target kernel/__device__ symbol name")
    p_nvlop.add_argument("--name", default=None, metavar="NAME", help="Tasklet name stored in .nvlop manifest")
    p_nvlop.add_argument("--arch", default="sm_103a", help="Target SM architecture (default: sm_103a)")
    p_nvlop.add_argument("--max-regs", type=int, default=168, help="Register envelope limit (default: 168)")
    p_nvlop.add_argument(
        "--max-uregs",
        type=int,
        default=BLACKWELL_MAX_UREGS,
        help=f"Uniform register envelope limit (default: {BLACKWELL_MAX_UREGS})",
    )
    p_nvlop.add_argument(
        "--ret-mode",
        choices=("abs", "rel"),
        default="abs",
        help="MegaVM return ABI mode: abs (RET.ABS.NODEC) or rel (RET.REL.NODEC)",
    )
    p_nvlop.add_argument(
        "--strict-tma-sfi",
        action="store_true",
        default=False,
        help="Enforce V6 TMA software-fault-isolation verification gate",
    )
    p_nvlop.add_argument(
        "--sign-key",
        default=None,
        metavar="SEED_FILE_OR_HEX",
        help="Ed25519 64-hex signing seed or path to seed/JSON key file (default: ephemeral keygen)",
    )
    p_nvlop.add_argument(
        "--trayd-sock",
        default=None,
        metavar="PATH",
        help="Optional nvl-trayd Unix socket path for TrayRequest::VerifyPackage admission",
    )
    p_nvlop.add_argument(
        "-o",
        "--output",
        required=True,
        metavar="OUT.nvlop",
        help="Destination path for signed .nvlop JSON package",
    )
    p_nvlop.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit structured build/repair/signing JSON report",
    )
    p_nvlop.set_defaults(func=_cmd_build_nvlop)

    # 5. forge (extract | compile)
    p_forge = sub.add_parser(
        "forge",
        help="Hot-loop contract extraction and symbolic SASS compilation (cubit ra --mode full)",
    )
    forge_sub = p_forge.add_subparsers(dest="forge_command", required=True)

    p_f_ext = forge_sub.add_parser(
        "extract",
        help="Extract hot-loop register/barrier contract and re-assemblable template JSON",
    )
    p_f_ext.add_argument("input", help="Path to .sass, .frozen.sass, .cubin, .o, .so, or .whl file")
    p_f_ext.add_argument("-k", "--kernel", default=None, help="Target kernel name")
    p_f_ext.add_argument("--loop", type=int, default=0, help="Ranked natural loop index (0 = largest hot loop)")
    p_f_ext.add_argument("--arch", default="auto", help="Target SM architecture (default: auto)")
    p_f_ext.add_argument("-o", "--output", default=None, metavar="SPEC.json", help="Write contract JSON to SPEC.json")
    p_f_ext.set_defaults(func=_cmd_forge_extract)

    p_f_cmp = forge_sub.add_parser(
        "compile",
        help="Allocate symbolic SASS registers (`cubit ra --mode full`) and assemble standalone/template cubin",
    )
    p_f_cmp.add_argument("input", metavar="symbolic.sass", help="Path to symbolic SASS input file")
    p_f_cmp.add_argument("--arch", default="sm_120", help="Target SM architecture (default: sm_120)")
    p_f_cmp.add_argument(
        "--no-share",
        action="store_true",
        default=False,
        help="Pass --no-share to `cubit ra --mode full` (disable register sharing)",
    )
    p_f_cmp.add_argument(
        "--template",
        default=None,
        metavar="TPL.cubin",
        help="Optional template .cubin for `cubit.asm_template`",
    )
    p_f_cmp.add_argument("-o", "--output", default=None, metavar="OUT.cubin", help="Write compiled .cubin (or .sass)")
    p_f_cmp.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit JSON compilation/RA report",
    )
    p_f_cmp.set_defaults(func=_cmd_forge_compile)

    # 6. patch
    p_patch = sub.add_parser(
        "patch",
        help="Static binary surgeon for patching cubins inside .cubin / .o / .so / .fatbin / .whl",
    )
    p_patch.add_argument("input", help="Path to .cubin, .o, .so, .fatbin, or .whl container")
    p_patch.add_argument(
        "--replace",
        action="append",
        required=True,
        metavar="ORIG_OR_SHA=NEW_CUBIN",
        help="Replacement mapping (repeatable): orig.cubin=opt.cubin, <sha256>=opt.cubin, or *=opt.cubin",
    )
    p_patch.add_argument("-o", "--output", default=None, metavar="OUT", help="Output patched binary path")
    p_patch.add_argument(
        "--skip-disasm-check",
        action="store_true",
        default=False,
        help="Skip cubit.disassemble_frozen validation of replacement cubin bytes",
    )
    p_patch.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit JSON patch report",
    )
    p_patch.set_defaults(func=_cmd_patch)

    # 7. store (register | list | verify | captured)
    p_store = sub.add_parser(
        "store",
        help="Manage content-addressed optimized cubin artifact registry & hook captures",
    )
    store_sub = p_store.add_subparsers(dest="store_command", required=True)

    p_st_reg = store_sub.add_parser("register", help="Register an optimized cubin in the artifact store")
    p_st_reg.add_argument("orig", metavar="orig.cubin", help="Original .cubin path or 64-hex SHA-256")
    p_st_reg.add_argument("opt", metavar="opt.cubin", help="Optimized .cubin path")
    p_st_reg.add_argument("--store", default=None, metavar="DIR", help="Store root directory (or $SASSKIT_STORE)")
    p_st_reg.add_argument("--arch", default="auto", help="Target SM architecture (default: auto-detect)")
    p_st_reg.add_argument("--kernel", default="", metavar="NAME", help="Kernel name metadata")
    p_st_reg.add_argument("--sm-slice", type=int, default=0, metavar="N", help="SM slice key (default: 0 = global)")
    p_st_reg.add_argument("--cert", default=None, metavar="CERT_JSON", help="Optional certification JSON path")
    p_st_reg.add_argument("--speedup", type=float, default=None, help="Optional measured speedup multiplier")
    p_st_reg.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH", help="Emit JSON entry")
    p_st_reg.set_defaults(func=_cmd_store_register)

    p_st_ls = store_sub.add_parser("list", help="List registered optimized cubin entries")
    p_st_ls.add_argument("--store", default=None, metavar="DIR", help="Store root directory (or $SASSKIT_STORE)")
    p_st_ls.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH", help="Emit JSON list")
    p_st_ls.set_defaults(func=_cmd_store_list)

    p_st_ver = store_sub.add_parser("verify", help="Verify SHA-256 integrity of blobs, certs, and index.tsv")
    p_st_ver.add_argument("--store", default=None, metavar="DIR", help="Store root directory (or $SASSKIT_STORE)")
    p_st_ver.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH", help="Emit JSON report")
    p_st_ver.set_defaults(func=_cmd_store_verify)

    p_st_cap = store_sub.add_parser("captured", help="List runtime cubins captured by libsasskit_hook.so")
    p_st_cap.add_argument("--store", default=None, metavar="DIR", help="Store root directory (or $SASSKIT_STORE)")
    p_st_cap.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH", help="Emit JSON list")
    p_st_cap.set_defaults(func=_cmd_store_captured)

    # 8. fleet-watch
    p_fleet = sub.add_parser(
        "fleet-watch",
        help="Build prioritized Zone B nightly queue from MegaVM Flight Recorder and captured store",
    )
    p_fleet.add_argument(
        "--flight-ring",
        default=None,
        metavar="FILE",
        help="Path to binary 32-byte-record MegaVM Flight Recorder dump",
    )
    p_fleet.add_argument("--store", default=None, metavar="DIR", help="Path to $SASSKIT_STORE root directory")
    p_fleet.add_argument("--arch", default="sm_103a", help="Default SM architecture (default: sm_103a)")
    p_fleet.add_argument("--max-items", type=int, default=10, help="Maximum queued items (default: 10)")
    p_fleet.add_argument("--nvlop-dir", default=None, metavar="DIR", help="Optional directory containing op_<id>.nvlop")
    p_fleet.add_argument("-o", "--output", default=None, metavar="QUEUE.json", help="Write queue manifest JSON")
    p_fleet.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH", help="Emit JSON queue manifest")
    p_fleet.set_defaults(func=_cmd_fleet_watch)

    # 9. harvest-laws
    p_harvest = sub.add_parser(
        "harvest-laws",
        help="Verify nvl-harvest calibration JSON and derive Day-1 <arch>_laws.toml",
    )
    p_harvest.add_argument("input", metavar="harvest_profile.json", help="Path to nvl-harvest JSON profile")
    p_harvest.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="ARCH_LAWS.toml",
        help="Write derived silicon-law TOML to ARCH_LAWS.toml (default: stdout)",
    )
    p_harvest.add_argument(
        "--base-laws",
        default=None,
        metavar="TOML",
        help="Optional prior-arch laws TOML template to inherit from",
    )
    p_harvest.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit derived laws as JSON to stdout (bare --json) or write to PATH",
    )
    p_harvest.set_defaults(func=_cmd_harvest_laws)

    # 10. graph (Track G)
    p_graph = sub.add_parser(
        "graph",
        help="Track G multi-kernel graph sequence composition & PDL carveout/dispatch optimizer",
    )
    p_graph.add_argument("input", metavar="graph_spec.json", help="Path to Track G graph stages JSON spec")
    p_graph.add_argument("--arch", default=None, help="Target SM architecture override (sm_120, sm_103a)")
    p_graph.add_argument("--beam-width", type=int, default=16, help="Graph beam width (default: 16)")
    p_graph.add_argument("--init-h-fast", type=float, default=0.0, help="Initial fast governor state [0..1]")
    p_graph.add_argument("--init-h-slow", type=float, default=0.0, help="Initial slow thermal state [0..1]")
    p_graph.add_argument("--terminal-weight", type=float, default=0.0, help="Terminal governor penalty weight")
    p_graph.add_argument("--b300-local-die", action="store_true", help="B300 home-die local MegaVM barrier")
    p_graph.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit Track G plan JSON to stdout (bare --json) or write to PATH",
    )
    p_graph.set_defaults(func=_cmd_graph)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd_label = str(getattr(args, "command", "cli"))
    try:
        return int(args.func(args))
    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        IndexError,
        PatchError,
        HarvestIntegrityError,
        NvlopBuildError,
        NvlBridgeError,
        CubitUnavailableError,
        FatbinError,
    ) as exc:
        _err(cmd_label, str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
