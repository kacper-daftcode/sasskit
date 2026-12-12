"""Ed25519 `.nvlop` Signing, Trusted-Pubkey Verification & 1-SM Shadow Canary (`T14`).

Completes the MegaVM tasklet certification pipeline:
1. Signs verified raw 128-bit Blackwell SASS bytes into a `.nvlop` JSON package via
   ``nvl-verify --sign-pkg`` (RFC 8032 Ed25519).
2. Verifies the emitted `.nvlop` via ``nvl-verify --verify-pkg --trusted-pubkey <pk>``
   (fail-closed signature + SHA-256 + static V1–V6 gates).
3. Optionally submits ``TrayRequest::VerifyPackage`` to :class:`NvlTraydClient`.
4. Runs a pluggable 1-SM Shadow Canary determinism check requiring ``3x`` identical
   output SHA-256 digests before promotion to MegaVM RCU hot-swap.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.nvl_bridge import (
    BLACKWELL_MAX_UREGS,
    NvlTraydClient,
    NvlVerifyDaemon,
    keygen,
    sign_package,
    verify_package,
)
from sasskit.certify.correctness import sha256_hex, verify_determinism

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Pluggable 1-SM Shadow Canary callback: (raw_sass, run_idx) -> raw output bytes or SHA-256 hex digest
CanaryRunner = Callable[[bytes, int], bytes | str]


@dataclass
class CanaryVerdict:
    """End-to-end signing, package verification, trayd admission, and 1-SM canary verdict."""

    ok: bool
    nvlop_path: str
    name: str
    arch: str
    pubkey_hex: str
    sass_sha256: str
    verify_pkg_ok: bool
    verify_pkg_report: dict[str, Any]
    trayd_verify_ok: bool | None = None
    trayd_verify_report: dict[str, Any] | None = None
    canary_ok: bool | None = None
    canary_runs: int = 0
    canary_sha256_digests: list[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "nvlop_path": self.nvlop_path,
            "name": self.name,
            "arch": self.arch,
            "pubkey_hex": self.pubkey_hex,
            "sass_sha256": self.sass_sha256,
            "verify_pkg_ok": self.verify_pkg_ok,
            "verify_pkg_report": dict(self.verify_pkg_report),
            "trayd_verify_ok": self.trayd_verify_ok,
            "trayd_verify_report": dict(self.trayd_verify_report)
            if self.trayd_verify_report is not None
            else None,
            "canary_ok": self.canary_ok,
            "canary_runs": self.canary_runs,
            "canary_sha256_digests": list(self.canary_sha256_digests),
            "detail": self.detail,
        }


def verify_nvlop_package(
    pkg_path: str | Path,
    *,
    trusted_pubkey_hex: str | None = None,
    nvl_verify_bin: str | Path | None = None,
    isa_path: str | Path | None = None,
    dep_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify a `.nvlop` package on disk via ``nvl-verify --verify-pkg``."""
    return verify_package(
        pkg_path,
        trusted_pubkey=trusted_pubkey_hex,
        binary=nvl_verify_bin,
        isa_path=isa_path,
        dep_path=dep_path,
    )


def _run_shadow_canary(
    raw_sass: bytes,
    runner: CanaryRunner,
    *,
    runs: int = 3,
) -> tuple[bool, list[str], str]:
    """Execute 1-SM Shadow Canary ``runs`` times and verify 100% identical SHA-256 outputs."""
    n_runs = max(1, int(runs))
    raw_outputs: list[bytes] = []
    str_digests: list[str] = []

    for run_idx in range(n_runs):
        try:
            out = runner(raw_sass, run_idx)
        except Exception as exc:
            return False, str_digests, f"1-SM shadow canary fault on run {run_idx + 1}/{n_runs}: {exc}"

        if isinstance(out, (bytes, bytearray, memoryview)):
            b = bytes(out)
            raw_outputs.append(b)
            str_digests.append(sha256_hex(b))
        elif isinstance(out, str):
            s = out.strip()
            if _SHA256_HEX_RE.match(s):
                str_digests.append(s.lower())
            else:
                str_digests.append(hashlib.sha256(s.encode("utf-8")).hexdigest())
        else:
            return (
                False,
                str_digests,
                f"1-SM shadow canary returned unsupported output type {type(out).__name__}",
            )

    if len(raw_outputs) == n_runs:
        det = verify_determinism(raw_outputs, min_runs=n_runs)
        return det.ok, det.sha256_digests, det.detail

    unique = set(str_digests)
    if len(str_digests) < n_runs or len(unique) != 1:
        return (
            False,
            str_digests,
            f"1-SM shadow canary non-deterministic across {len(str_digests)} runs "
            f"({len(unique)} distinct SHA-256 digests)",
        )
    return (
        True,
        str_digests,
        f"1-SM shadow canary PASS ({n_runs}x identical sha256={str_digests[0][:16]}...)",
    )


def sign_and_certify_nvlop(
    raw_sass: bytes,
    out_path: str | Path,
    *,
    name: str = "tasklet",
    arch: str = "sm_103a",
    max_regs: int = 128,
    max_uregs: int = BLACKWELL_MAX_UREGS,
    ret_mode: str = "abs",
    strict_tma_sfi: bool = False,
    seed_hex: str | None = None,
    trusted_pubkey_hex: str | None = None,
    trayd_client: NvlTraydClient | None = None,
    canary_runner: CanaryRunner | None = None,
    canary_runs: int = 3,
    nvl_verify_bin: str | Path | None = None,
    isa_path: str | Path | None = None,
    dep_path: str | Path | None = None,
) -> CanaryVerdict:
    """Sign raw SASS bytes into `.nvlop`, verify with pinned pubkey, optional trayd RPC & 3x canary.

    Args:
        raw_sass: Verified raw 128-bit Blackwell SASS tasklet bytes.
        out_path: Destination `.nvlop` JSON package path.
        name: Tasklet name stored in the `.nvlop` manifest.
        arch: Target SM architecture (default ``"sm_103a"``).
        max_regs: Declared register envelope in manifest (default ``128``).
        max_uregs: Declared uniform register envelope in manifest (default ``255``).
        ret_mode: Return ABI mode (``"abs"`` | ``"rel"`` | ``"any"``).
        strict_tma_sfi: Enforce V6 hardware-bounds TMA-SFI gate.
        seed_hex: 64-hex Ed25519 signing seed. If omitted, a fresh keypair is generated.
        trusted_pubkey_hex: Expected 64-hex Ed25519 pubkey pin. Defaults to signer's pubkey.
        trayd_client: Optional :class:`NvlTraydClient` to run ``TrayRequest::VerifyPackage``.
        canary_runner: Optional pluggable 1-SM Shadow Canary callable ``(raw_sass, run_idx) -> bytes | sha256_hex``.
        canary_runs: Number of canary runs required to match bit-identically (default ``3``).
    """
    out = Path(out_path)
    raw = bytes(raw_sass)

    if seed_hex is None:
        kp = keygen(binary=nvl_verify_bin)
        eff_seed = kp["seed_hex"]
    else:
        eff_seed = seed_hex.strip()

    # 1. Sign into Ed25519 `.nvlop` JSON package
    sign_info = sign_package(
        raw,
        out,
        eff_seed,
        name=name,
        arch=arch,
        max_regs=max_regs,
        max_uregs=max_uregs,
        ret_mode=ret_mode,
        strict_tma_sfi=strict_tma_sfi,
        binary=nvl_verify_bin,
    )
    pubkey_hex = str(sign_info["pubkey_hex"])
    sass_sha256 = str(sign_info["sass_sha256"])
    pinned_pk = trusted_pubkey_hex.strip() if trusted_pubkey_hex is not None else pubkey_hex

    # 2. Fail-closed verification via `nvl-verify --verify-pkg --trusted-pubkey <pinned_pk>`
    verify_rep = NvlVerifyDaemon.verify_package(
        out,
        trusted_pubkey=pinned_pk,
        binary=nvl_verify_bin,
        isa_path=isa_path,
        dep_path=dep_path,
    )
    verify_ok = bool(
        verify_rep.get("ok")
        and verify_rep.get("signature_valid")
        and verify_rep.get("pubkey_trusted")
        and verify_rep.get("sha256_valid")
    )
    if not verify_ok:
        err_msg = verify_rep.get("error") or "nvl-verify --verify-pkg rejected package"
        return CanaryVerdict(
            ok=False,
            nvlop_path=str(out),
            name=name,
            arch=arch,
            pubkey_hex=pubkey_hex,
            sass_sha256=sass_sha256,
            verify_pkg_ok=False,
            verify_pkg_report=verify_rep,
            detail=f"REJECTED by nvl-verify --verify-pkg: {err_msg}",
        )

    # 3. Optional `TrayRequest::VerifyPackage` admission check through `nvl-trayd`
    trayd_ok: bool | None = None
    trayd_rep: dict[str, Any] | None = None
    if trayd_client is not None:
        resp = trayd_client.verify_package(out, trusted_pubkey_hex=pinned_pk)
        trayd_rep = resp
        if resp.get("status") == "verify_result":
            verdict_body = resp.get("verdict", {})
            trayd_ok = bool(isinstance(verdict_body, dict) and verdict_body.get("ok"))
        else:
            trayd_ok = False
        if not trayd_ok:
            return CanaryVerdict(
                ok=False,
                nvlop_path=str(out),
                name=name,
                arch=arch,
                pubkey_hex=pubkey_hex,
                sass_sha256=sass_sha256,
                verify_pkg_ok=True,
                verify_pkg_report=verify_rep,
                trayd_verify_ok=False,
                trayd_verify_report=trayd_rep,
                detail=f"REJECTED by nvl-trayd VerifyPackage: {json.dumps(resp)[:240]}",
            )

    # 4. Optional 1-SM Shadow Canary 3x determinism check
    canary_ok: bool | None = None
    canary_digests: list[str] = []
    canary_detail = ""
    if canary_runner is not None:
        canary_ok, canary_digests, canary_detail = _run_shadow_canary(
            raw, canary_runner, runs=canary_runs
        )
        if not canary_ok:
            return CanaryVerdict(
                ok=False,
                nvlop_path=str(out),
                name=name,
                arch=arch,
                pubkey_hex=pubkey_hex,
                sass_sha256=sass_sha256,
                verify_pkg_ok=True,
                verify_pkg_report=verify_rep,
                trayd_verify_ok=trayd_ok,
                trayd_verify_report=trayd_rep,
                canary_ok=False,
                canary_runs=len(canary_digests),
                canary_sha256_digests=canary_digests,
                detail=f"REJECTED by 1-SM Shadow Canary: {canary_detail}",
            )

    parts = [
        f"CERTIFIED `.nvlop` `{name}` ({arch}, sha256={sass_sha256[:16]}..., pubkey={pubkey_hex[:12]}...)",
        "verify-pkg=PASS",
    ]
    if trayd_ok is not None:
        parts.append("trayd=PASS")
    if canary_ok is not None:
        parts.append(canary_detail)

    return CanaryVerdict(
        ok=True,
        nvlop_path=str(out),
        name=name,
        arch=arch,
        pubkey_hex=pubkey_hex,
        sass_sha256=sass_sha256,
        verify_pkg_ok=True,
        verify_pkg_report=verify_rep,
        trayd_verify_ok=trayd_ok,
        trayd_verify_report=trayd_rep,
        canary_ok=canary_ok,
        canary_runs=len(canary_digests),
        canary_sha256_digests=canary_digests,
        detail="; ".join(parts),
    )


__all__ = [
    "CanaryRunner",
    "CanaryVerdict",
    "sign_and_certify_nvlop",
    "verify_nvlop_package",
]
