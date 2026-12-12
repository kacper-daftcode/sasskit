"""Day-1 architecture onboarding (`sm_107` Vera Rubin, `sm_103a`, etc.) from `nvl-harvest` profiles.

Loads and fail-closed verifies ``nvl_harvest_<arch>_profile.json`` (SHA-256 integrity
matching ``nvl-os/tools/nvl_harvest.py`` and ``guard_qualification_verdict == "PASS"``),
then derives Day-1 ``sasskit`` silicon-law thresholds (including the Note #007
``<= 0.4 * l2_bytes`` 16-way L2 persistence ceiling, SM slice candidates for ``tune``,
unified L1/SMEM spill cliff thresholds, and ``nvl-verify`` defaults) guided by
``rules/schema_harvest.toml``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.audit.engine import default_rules_dir
from sasskit.backend.cubit_bridge import canonical_arch


class HarvestIntegrityError(ValueError):
    """Raised fail-closed when an ``nvl-harvest`` profile is tampered or fails Guard checks."""


@dataclass
class HarvestProfile:
    """Validated calibration profile ingested from ``nvl-harvest`` JSON output."""

    schema_version: int
    tool: str
    guard_qualification_verdict: str
    elapsed_sec: float
    device_name: str
    arch_sm: str
    raw_arch_sm: str
    total_sms: int
    l2_bytes: int
    max_persist_l2_bytes: int
    vmm_granularity_bytes: int
    total_hbm_gib: float
    sustained_hbm_bw_gbs: float
    bf16_gemm_8192_tflops: float
    sdc_max_drift: float
    sdc_nonfinite_detected: bool
    guard_compute_pass: bool
    vmm_handle_leaks: int
    green_ctx_comm_sms: int | None
    green_ctx_compute_sms: int | None
    green_ctx_overlap_bits: int | None
    recommended_p0_sms: int
    recommended_be_micro_sms: int
    recommended_persist_l2_bytes: int
    recommended_p0_max_slowdown_pct: float
    profile_sha256: str
    hardware_discovery: dict[str, Any] = field(default_factory=dict)
    guard_qualification_sweep: dict[str, Any] = field(default_factory=dict)
    calibrated_2d_qos_defaults: dict[str, Any] = field(default_factory=dict)
    host_readiness: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tool": self.tool,
            "guard_qualification_verdict": self.guard_qualification_verdict,
            "elapsed_sec": self.elapsed_sec,
            "device_name": self.device_name,
            "arch_sm": self.arch_sm,
            "raw_arch_sm": self.raw_arch_sm,
            "total_sms": self.total_sms,
            "l2_bytes": self.l2_bytes,
            "max_persist_l2_bytes": self.max_persist_l2_bytes,
            "vmm_granularity_bytes": self.vmm_granularity_bytes,
            "total_hbm_gib": self.total_hbm_gib,
            "sustained_hbm_bw_gbs": self.sustained_hbm_bw_gbs,
            "bf16_gemm_8192_tflops": self.bf16_gemm_8192_tflops,
            "recommended_p0_sms": self.recommended_p0_sms,
            "recommended_be_micro_sms": self.recommended_be_micro_sms,
            "recommended_persist_l2_bytes": self.recommended_persist_l2_bytes,
            "recommended_p0_max_slowdown_pct": self.recommended_p0_max_slowdown_pct,
            "profile_sha256": self.profile_sha256,
        }


def compute_profile_sha256(raw_profile: dict[str, Any]) -> str:
    """Compute canonical SHA-256 matching ``nvl-os/tools/nvl_harvest.py`` byte for byte."""
    payload = {k: v for k, v in raw_profile.items() if k != "profile_sha256"}
    canonical = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_schema(schema_path: Path | None = None) -> dict[str, Any]:
    path = schema_path or (default_rules_dir() / "schema_harvest.toml")
    if path.is_file():
        with path.open("rb") as fh:
            return tomllib.load(fh)
    return {}


def load_harvest_profile(
    path: Path | str,
    *,
    verify_integrity: bool = True,
    schema_path: Path | None = None,
) -> HarvestProfile:
    """Load and fail-closed verify an ``nvl-harvest`` JSON calibration profile."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"nvl-harvest profile not found: {p}")

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HarvestIntegrityError(f"Malformed JSON in harvest profile {p}: {exc}") from exc

    if not isinstance(raw, dict):
        raise HarvestIntegrityError(f"Harvest profile {p} must be a JSON object.")

    schema = _load_schema(schema_path)
    integ = schema.get("integrity", {})

    # Validate required sections
    for req_sec in ("hardware_discovery", "guard_qualification_sweep", "calibrated_2d_qos_defaults"):
        if not isinstance(raw.get(req_sec), dict):
            raise HarvestIntegrityError(f"Harvest profile {p} is missing required section {req_sec!r}.")

    claimed_sha = str(raw.get("profile_sha256", "")).strip().lower()
    verdict = str(raw.get("guard_qualification_verdict", "")).strip()
    hw = dict(raw["hardware_discovery"])
    gs = dict(raw["guard_qualification_sweep"])
    qos = dict(raw["calibrated_2d_qos_defaults"])
    host = dict(raw.get("host_readiness", {})) if isinstance(raw.get("host_readiness"), dict) else {}
    gctx = gs.get("green_ctx_disjoint_probe") if isinstance(gs.get("green_ctx_disjoint_probe"), dict) else {}

    if verify_integrity:
        if integ.get("verify_sha256", True):
            if not claimed_sha:
                raise HarvestIntegrityError(f"Harvest profile {p} is missing 'profile_sha256'.")
            expected_sha = compute_profile_sha256(raw)
            if claimed_sha != expected_sha:
                raise HarvestIntegrityError(
                    f"Harvest profile SHA-256 mismatch (tampered payload): "
                    f"claimed={claimed_sha[:16]}... != computed={expected_sha[:16]}..."
                )

        if integ.get("require_guard_pass", True) and verdict != "PASS":
            raise HarvestIntegrityError(
                f"Harvest Guard qualification rejected: guard_qualification_verdict={verdict!r} (expected 'PASS')."
            )

        if integ.get("require_guard_compute_pass", True) and gs.get("guard_compute_pass") is False:
            raise HarvestIntegrityError("Harvest Guard compute sweep failed (guard_compute_pass=False).")

        if integ.get("require_no_sdc_nonfinite", True) and bool(gs.get("sdc_nonfinite_detected", False)):
            raise HarvestIntegrityError("Harvest Guard detected non-finite SDC output.")

        if integ.get("require_zero_sdc_drift", True) and float(gs.get("sdc_max_drift", 0.0)) != 0.0:
            raise HarvestIntegrityError(
                f"Harvest Guard detected non-zero SDC drift: {gs.get('sdc_max_drift')}."
            )

        if integ.get("require_zero_vmm_leaks", True) and int(gs.get("vmm_handle_leaks", 0)) > 0:
            raise HarvestIntegrityError(
                f"Harvest Guard detected VMM handle leaks: {gs.get('vmm_handle_leaks')}."
            )

        overlap = gctx.get("overlap_bits")
        if integ.get("require_zero_green_ctx_overlap", True) and overlap not in (None, 0):
            raise HarvestIntegrityError(
                f"Harvest Guard detected Green Context SM overlap: overlap_bits={overlap}."
            )

    raw_arch = str(hw.get("arch_sm") or gs.get("compute_capability") or "unknown")
    canon_arch = canonical_arch(raw_arch)

    return HarvestProfile(
        schema_version=int(raw.get("schema_version", 1)),
        tool=str(raw.get("tool", "nvl-harvest")),
        guard_qualification_verdict=verdict,
        elapsed_sec=float(raw.get("elapsed_sec", 0.0)),
        device_name=str(hw.get("device_name", "Unknown GPU")),
        arch_sm=canon_arch,
        raw_arch_sm=raw_arch,
        total_sms=int(hw["total_sms"]),
        l2_bytes=int(hw["l2_bytes"]),
        max_persist_l2_bytes=int(hw["max_persist_l2_bytes"]),
        vmm_granularity_bytes=int(hw.get("vmm_granularity_bytes", 2 * 1024 * 1024)),
        total_hbm_gib=float(hw.get("total_hbm_gib", gs.get("total_memory_gib", 0.0))),
        sustained_hbm_bw_gbs=float(gs.get("sustained_hbm_bw_gbs", 0.0)),
        bf16_gemm_8192_tflops=float(gs.get("bf16_gemm_8192_tflops", 0.0)),
        sdc_max_drift=float(gs.get("sdc_max_drift", 0.0)),
        sdc_nonfinite_detected=bool(gs.get("sdc_nonfinite_detected", False)),
        guard_compute_pass=bool(gs.get("guard_compute_pass", True)),
        vmm_handle_leaks=int(gs.get("vmm_handle_leaks", 0)),
        green_ctx_comm_sms=int(gctx["comm_sms"]) if gctx.get("comm_sms") is not None else None,
        green_ctx_compute_sms=int(gctx["compute_sms"]) if gctx.get("compute_sms") is not None else None,
        green_ctx_overlap_bits=int(gctx["overlap_bits"]) if gctx.get("overlap_bits") is not None else None,
        recommended_p0_sms=int(qos.get("recommended_p0_sms", hw["total_sms"])),
        recommended_be_micro_sms=int(qos.get("recommended_be_micro_sms", 0)),
        recommended_persist_l2_bytes=int(qos.get("recommended_persist_l2_bytes", 0)),
        recommended_p0_max_slowdown_pct=float(qos.get("recommended_p0_max_slowdown_pct", 15.0)),
        profile_sha256=claimed_sha,
        hardware_discovery=hw,
        guard_qualification_sweep=gs,
        calibrated_2d_qos_defaults=qos,
        host_readiness=host,
        source_path=p,
    )


def _family_for_arch(arch: str) -> str:
    canon = canonical_arch(arch)
    if canon == "sm_107":
        return "vera_rubin"
    if canon in ("sm_103a", "sm_100a"):
        return "b300"
    if canon in ("sm_120", "sm_121a"):
        return "gb202"
    return canon


def _default_base_laws_path(arch: str) -> Path:
    rdir = default_rules_dir()
    canon = canonical_arch(arch)
    if canon in ("sm_120", "sm_121a"):
        return rdir / "sm120_laws.toml"
    return rdir / "sm103a_laws.toml"


def _compute_sm_slices(profile: HarvestProfile, tune_schema: dict[str, Any]) -> list[int]:
    total = max(1, profile.total_sms)
    gran = max(1, int(tune_schema.get("sm_slice_granularity", 4)))
    fracs = tune_schema.get("sm_slice_fractions", [0.25, 0.50, 0.78, 1.00])

    cands: set[int] = {total}
    for explicit in (
        profile.green_ctx_comm_sms,
        profile.green_ctx_compute_sms,
        profile.recommended_be_micro_sms,
        profile.recommended_p0_sms,
    ):
        if explicit is not None and 0 < explicit <= total:
            cands.add(int(explicit))

    for frac in fracs:
        raw = int(round(total * float(frac)))
        aligned = max(gran, (raw // gran) * gran)
        if 0 < aligned <= total:
            cands.add(aligned)

    return sorted(cands)


def derive_arch_laws(
    profile: HarvestProfile,
    base_laws_path: Path | None = None,
    *,
    schema_path: Path | None = None,
) -> dict[str, Any]:
    """Derive a complete Day-1 `<arch>_laws.toml` dictionary from a verified `HarvestProfile`."""
    schema = _load_schema(schema_path)
    derivation = schema.get("derivation", {})
    l2_schema = derivation.get("l2_policy", {})
    tune_schema = derivation.get("tune_defaults", {})
    nvl_schema = derivation.get("nvl_verify_defaults", {})
    spill_priors = derivation.get("spill_cliff", {})

    # Load base laws TOML (closest prior arch if none specified)
    base_path = base_laws_path or _default_base_laws_path(profile.arch_sm)
    if base_path is not None and base_path.is_file():
        with base_path.open("rb") as fh:
            laws: dict[str, Any] = copy.deepcopy(tomllib.load(fh))
    else:
        laws = {"meta": {}, "common": {}}

    canon_arch = canonical_arch(profile.arch_sm)
    prior_key = canon_arch if canon_arch in spill_priors else (
        "sm_120" if canon_arch in ("sm_120", "sm_121a") else "sm_103a"
    )
    prior = dict(spill_priors.get(prior_key, {}))

    # 1. L2 persistence ceiling <= 0.40 * l2_bytes (avoiding Note #007 16-way eviction cliff)
    max_l2_frac = float(l2_schema.get("persist_l2_max_l2_fraction", 0.40))
    align_bytes = max(1, int(l2_schema.get("persist_l2_align_bytes", 1048576)))
    raw_ceiling = min(profile.max_persist_l2_bytes, int(profile.l2_bytes * max_l2_frac))
    if raw_ceiling >= align_bytes:
        safe_persist_l2_bytes = (raw_ceiling // align_bytes) * align_bytes
    else:
        safe_persist_l2_bytes = raw_ceiling

    flush_mult = float(l2_schema.get("cold_l2_flush_l2_multiplier", 2.0))
    flush_min_mb = int(l2_schema.get("cold_l2_flush_min_mb", 128))
    cold_l2_flush_mb = max(
        flush_min_mb,
        int(math.ceil((flush_mult * profile.l2_bytes) / (1024 * 1024))),
    )

    # 2. Unified L1/SMEM spill cliff thresholds
    unified_l1_smem = int(
        profile.hardware_discovery.get(
            "unified_l1_smem_bytes",
            prior.get("unified_l1_smem_bytes", laws.get("meta", {}).get("unified_l1_smem_bytes", 262144)),
        )
    )
    smem_max = int(
        profile.hardware_discovery.get(
            "smem_max_bytes",
            prior.get("smem_max_bytes", laws.get("meta", {}).get("smem_max_bytes", int(unified_l1_smem * 0.89))),
        )
    )
    cliff_frac = float(prior.get("spill_cliff_smem_fraction", 0.875))
    spill_cliff_smem_bytes = int((unified_l1_smem * cliff_frac) // 4096) * 4096
    spill_cliff_regs = int(prior.get("spill_cliff_regs", laws.get("common", {}).get("spill_cliff_regs", 56)))
    spill_cliff_mult = float(prior.get("spill_cliff_multiplier", laws.get("common", {}).get("spill_cliff_multiplier", 5.04)))

    # 3. Populate [meta]
    meta = dict(laws.get("meta", {}))
    aliases = [canon_arch]
    if profile.raw_arch_sm and profile.raw_arch_sm not in aliases:
        aliases.append(profile.raw_arch_sm)
    meta.update({
        "arch": canon_arch,
        "family": _family_for_arch(canon_arch),
        "device_name": profile.device_name,
        "aliases": aliases,
        "total_sms": profile.total_sms,
        "l2_bytes": profile.l2_bytes,
        "max_persist_l2_bytes": profile.max_persist_l2_bytes,
        "safe_persist_l2_bytes": safe_persist_l2_bytes,
        "vmm_granularity_bytes": profile.vmm_granularity_bytes,
        "total_hbm_gib": round(profile.total_hbm_gib, 2),
        "unified_l1_smem_bytes": unified_l1_smem,
        "smem_max_bytes": smem_max,
        "reg_granule": int(meta.get("reg_granule", 8)),
        "max_regs_per_thread": int(meta.get("max_regs_per_thread", 255)),
        "warps_per_sm_max": int(prior.get("warps_per_sm_max", meta.get("warps_per_sm_max", 64))),
        "warmup_min_us": int(tune_schema.get("warmup_min_us", meta.get("warmup_min_us", 250))),
        "tdp_watts": int(prior.get("tdp_watts", meta.get("tdp_watts", 1100))),
        "code_loader_mode": str(profile.hardware_discovery.get("code_loader_mode", "vmm_rwx")),
        "fabric_supported": bool(profile.hardware_discovery.get("fabric_supported", False)),
        "multicast_supported": bool(profile.hardware_discovery.get("multicast_supported", False)),
        "posix_fd_supported": bool(profile.hardware_discovery.get("posix_fd_supported", False)),
        "harvest_profile_sha256": profile.profile_sha256,
    })
    laws["meta"] = meta

    # 4. Update [common] spill cliff thresholds
    common = dict(laws.get("common", {}))
    common["spill_cliff_smem_bytes"] = spill_cliff_smem_bytes
    common["spill_cliff_regs"] = spill_cliff_regs
    common["spill_cliff_multiplier"] = spill_cliff_mult
    laws["common"] = common

    # 5. Populate [l2_policy]
    laws["l2_policy"] = {
        "l2_bytes": profile.l2_bytes,
        "max_persist_l2_bytes": profile.max_persist_l2_bytes,
        "persist_l2_ceiling_bytes": safe_persist_l2_bytes,
        "persist_l2_max_l2_fraction": max_l2_frac,
        "recommended_persist_l2_bytes": min(profile.recommended_persist_l2_bytes, safe_persist_l2_bytes),
        "harvest_recommended_persist_l2_bytes": profile.recommended_persist_l2_bytes,
        "cold_l2_flush_mb": cold_l2_flush_mb,
    }

    # 6. Populate [guard] qualification & roofline metrics
    ridge_ops_per_byte = (
        round((profile.bf16_gemm_8192_tflops * 1_000.0) / profile.sustained_hbm_bw_gbs, 2)
        if profile.sustained_hbm_bw_gbs > 0.0
        else 0.0
    )
    laws["guard"] = {
        "verdict": profile.guard_qualification_verdict,
        "sustained_hbm_bw_gbs": round(profile.sustained_hbm_bw_gbs, 2),
        "bf16_gemm_8192_tflops": round(profile.bf16_gemm_8192_tflops, 2),
        "roofline_bf16_ops_per_byte": ridge_ops_per_byte,
        "vmm_scrub_bw_gbs": round(float(profile.guard_qualification_sweep.get("vmm_scrub_bw_gbs", 0.0)), 2),
        "sdc_max_drift": profile.sdc_max_drift,
        "vmm_handle_leaks": profile.vmm_handle_leaks,
    }

    # 7. Populate [tune] SM slices & AB/BA defaults
    sm_slices = _compute_sm_slices(profile, tune_schema)
    laws["tune"] = {
        "sm_slice_candidates": sm_slices,
        "recommended_p0_sms": profile.recommended_p0_sms,
        "recommended_be_micro_sms": profile.recommended_be_micro_sms,
        "recommended_p0_max_slowdown_pct": profile.recommended_p0_max_slowdown_pct,
        "abba_reps": int(tune_schema.get("abba_reps", 15)),
        "abba_min_wins": int(tune_schema.get("abba_min_wins", 13)),
        "abba_min_gain_pct": float(tune_schema.get("abba_min_gain_pct", 1.0)),
        "warmup_min_us": int(tune_schema.get("warmup_min_us", 250)),
        "l2_flush_mb": cold_l2_flush_mb,
    }

    # 8. Populate [nvl_verify] Day-1 MegaVM defaults
    laws["nvl_verify"] = {
        "arch": canon_arch,
        "max_regs": int(nvl_schema.get("max_regs", 168)),
        "max_uregs": int(nvl_schema.get("max_uregs", 64)),
        "ret_mode": str(nvl_schema.get("ret_mode", "RET.REL.NODEC")),
        "strict_dep_floors": bool(nvl_schema.get("strict_dep_floors", True)),
        "strict_tma_sfi": bool(nvl_schema.get("strict_tma_sfi", True)),
        "code_loader_mode": str(profile.hardware_discovery.get("code_loader_mode", "vmm_rwx")),
    }

    return laws


def _toml_key(key: str) -> str:
    if key and all(ch.isalnum() or ch in ("_", "-") for ch in key):
        return key
    return json.dumps(key)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Non-finite float cannot be serialized to TOML: {val}")
        s = repr(val)
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in val) + "]"
    if isinstance(val, dict):
        pairs = ", ".join(f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in val.items())
        return "{ " + pairs + " }"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def render_laws_toml(laws: dict[str, Any]) -> str:
    """Serialize a derived arch-laws dictionary to clean, round-trip-exact TOML text."""
    arch = laws.get("meta", {}).get("arch", "unknown")
    dev = laws.get("meta", {}).get("device_name", "")
    lines: list[str] = [
        f"# Auto-generated sasskit silicon-law thresholds for {arch}"
        + (f" ({dev})" if dev else ""),
        "# Derived from verified nvl-harvest calibration profile + rules/schema_harvest.toml.",
        "",
    ]

    def _emit_table(prefix: list[str], tbl: dict[str, Any]) -> None:
        scalars: list[tuple[str, Any]] = []
        subtables: list[tuple[str, dict[str, Any]]] = []
        for k, v in tbl.items():
            if v is None:
                continue
            if isinstance(v, dict):
                subtables.append((str(k), v))
            else:
                scalars.append((str(k), v))

        if prefix and (scalars or not subtables):
            header = ".".join(_toml_key(p) for p in prefix)
            lines.append(f"[{header}]")
            for k, v in scalars:
                lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
            lines.append("")
        elif not prefix and scalars:
            for k, v in scalars:
                lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
            lines.append("")

        for k, sub in subtables:
            _emit_table(prefix + [k], sub)

    _emit_table([], laws)
    return "\n".join(lines).rstrip() + "\n"
