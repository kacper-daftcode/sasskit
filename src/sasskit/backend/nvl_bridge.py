"""Bridge to NVL-OS `nvl-trayd` Unix-socket IPC, persistent `nvl-verify --daemon`, and MegaVM Flight Recorder.

Provides:
- :class:`NvlTraydClient`: exact ``<IB`` 5-byte length/fd-flag framing + UTF-8 JSON payload
  matching ``nvl-os/crates/nvl-proto/src/ipc.rs`` and ``nvl-os/tools/nvl_harvest.py``.
- :class:`NvlVerifyDaemon`: persistent subprocess wrapper around ``nvl-verify --daemon``
  (sub-millisecond per-tasklet verification) plus one-shot ``keygen``, ``sign_package``,
  and ``verify_package`` helpers.
- :class:`FlightRecorderEntry` and :func:`read_flight_recorder`: exact 32-byte ``<QIIIIQ``
  binary decoder matching ``nvl-os/kernels/megavm/nvl_megavm_abi.h``.
"""

from __future__ import annotations

import json
import math
import os
import select
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Wire Framing & Flight Recorder Constants (NVL-OS ABI)
# ---------------------------------------------------------------------------

_IPC_HEADER_STRUCT = struct.Struct("<IB")
_MAX_IPC_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB cap (nvl-proto/src/ipc.rs)

# MegaVM Flight Recorder event types (nvl_megavm_abi.h)
NVL_FE_WAVE_START = 1
NVL_FE_TILE_DONE = 2
NVL_FE_RCU_SWAP = 3
NVL_FE_PREEMPT_TRAIN = 4
NVL_FE_CANARY_OK = 5

_FLIGHT_EVENT_NAMES: dict[int, str] = {
    NVL_FE_WAVE_START: "WAVE_START",
    NVL_FE_TILE_DONE: "TILE_DONE",
    NVL_FE_RCU_SWAP: "RCU_SWAP",
    NVL_FE_PREEMPT_TRAIN: "PREEMPT_TRAIN",
    NVL_FE_CANARY_OK: "CANARY_OK",
}

FLIGHT_RECORDER_STRUCT = struct.Struct("<QIIIIQ")
FLIGHT_RECORDER_ENTRY_BYTES = FLIGHT_RECORDER_STRUCT.size  # 32 bytes

BLACKWELL_MAX_UREGS = 255


class NvlBridgeError(RuntimeError):
    """Base error for NVL-OS IPC or `nvl-verify` bridge failures."""


class NvlTraydError(NvlBridgeError):
    """Raised on `nvl-trayd` socket / protocol failures."""


class NvlVerifyError(NvlBridgeError):
    """Raised on `nvl-verify` discovery, startup, or CLI failures."""


# ---------------------------------------------------------------------------
# Enum / Wire Normalizers (match `nvl-proto` serde `rename_all = "snake_case"`)
# ---------------------------------------------------------------------------

_ZONE_ALIASES: dict[str, str] = {
    "zone_a": "zone_a",
    "zonea": "zone_a",
    "a": "zone_a",
    "zone_b": "zone_b",
    "zoneb": "zone_b",
    "b": "zone_b",
}

_PRIORITY_ALIASES: dict[str, str] = {
    "p0_rt_decode": "p0_rt_decode",
    "p0rtdecode": "p0_rt_decode",
    "p0": "p0_rt_decode",
    "p1_chunked_prefill": "p1_chunked_prefill",
    "p1chunkedprefill": "p1_chunked_prefill",
    "p1": "p1_chunked_prefill",
    "p2_online_train": "p2_online_train",
    "p2onlinetrain": "p2_online_train",
    "p2": "p2_online_train",
    "p3_standalone_train": "p3_standalone_train",
    "p3standalonetrain": "p3_standalone_train",
    "p3": "p3_standalone_train",
}

_SPATIAL_MODE_ALIASES: dict[str, str] = {
    "hard_isolated_greenctx": "hard_isolated_greenctx",
    "hard_isolated_green_ctx": "hard_isolated_greenctx",
    "hardisolatedgreenctx": "hard_isolated_greenctx",
    "greenctx": "hard_isolated_greenctx",
    "trusted_spatial_mps": "trusted_spatial_mps",
    "trustedspatialmps": "trusted_spatial_mps",
    "mps": "trusted_spatial_mps",
    "sfi_spatial_mps": "sfi_spatial_mps",
    "sfi-spatial-mps": "sfi_spatial_mps",
    "sfispatialmps": "sfi_spatial_mps",
    "sfi_mps": "sfi_spatial_mps",
    "sfi": "sfi_spatial_mps",
}


def _normalize_zone(zone: str) -> str:
    key = zone.strip().lower().replace("-", "_")
    return _ZONE_ALIASES.get(key, key)


def _normalize_priority(priority: str) -> str:
    key = priority.strip().lower().replace("-", "_")
    return _PRIORITY_ALIASES.get(key, key)


def _normalize_spatial_mode(spatial_mode: str) -> str:
    key = spatial_mode.strip().lower().replace("-", "_")
    return _SPATIAL_MODE_ALIASES.get(key, key)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``sock`` or raise :class:`NvlTraydError` on EOF."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise NvlTraydError(
                f"nvl-trayd peer closed connection after {len(buf)}/{n} bytes"
            )
        buf.extend(chunk)
    return bytes(buf)


def encode_ipc_frame(msg: dict[str, Any], fd_flag: int = 0) -> bytes:
    """Pack a JSON dict into the exact 5-byte ``<IB`` NVL-OS IPC wire frame."""
    payload = json.dumps(msg).encode("utf-8")
    if len(payload) > _MAX_IPC_FRAME_BYTES:
        raise NvlTraydError(
            f"IPC payload size {len(payload)} exceeds {_MAX_IPC_FRAME_BYTES} byte cap"
        )
    return _IPC_HEADER_STRUCT.pack(len(payload), fd_flag & 0xFF) + payload


def recv_ipc_frame(sock: socket.socket) -> dict[str, Any]:
    """Read one ``<IB`` length-prefixed JSON frame from ``sock``."""
    hdr = _recv_exact(sock, _IPC_HEADER_STRUCT.size)
    length, _fd_flag = _IPC_HEADER_STRUCT.unpack(hdr)
    if length > _MAX_IPC_FRAME_BYTES:
        raise NvlTraydError(
            f"Incoming IPC frame length {length} exceeds {_MAX_IPC_FRAME_BYTES} byte cap"
        )
    body = _recv_exact(sock, length)
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NvlTraydError(f"Malformed JSON in nvl-trayd IPC frame: {exc}") from exc
    if not isinstance(parsed, dict):
        raise NvlTraydError(f"Expected JSON object in IPC frame, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# NvlTraydClient (AF_UNIX `<IB` JSON IPC)
# ---------------------------------------------------------------------------


class NvlTraydClient:
    """Unix-socket IPC client for NVL-OS ``nvl-trayd`` using exact ``<IB`` framing."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        timeout: float = 15.0,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.timeout = float(timeout)

    def rpc(
        self,
        req: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send one ``TrayRequest`` JSON object and receive the framed ``TrayResponse``."""
        frame = encode_ipc_frame(req, fd_flag=0)
        eff_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(eff_timeout)
                sock.connect(str(self.socket_path))
                sock.sendall(frame)
                return recv_ipc_frame(sock)
        except NvlTraydError:
            raise
        except OSError as exc:
            raise NvlTraydError(
                f"nvl-trayd IPC call op={req.get('op')!r} on {self.socket_path} failed: {exc}"
            ) from exc

    def ping(self) -> dict[str, Any]:
        """Send ``TrayRequest::Ping``."""
        return self.rpc({"op": "ping"})

    def status(self) -> dict[str, Any]:
        """Send ``TrayRequest::Status`` returning full ``DaemonStatus`` telemetry."""
        return self.rpc({"op": "status"})

    def job_spawn(
        self,
        name: str,
        cmd: list[str],
        *,
        zone: str = "zone_b",
        priority: str = "p3_standalone_train",
        spatial_mode: str = "hard_isolated_greenctx",
        sm_budget: int = 32,
        tenant_id: str = "sasskit",
        device_id: int = 0,
        profile: str | None = None,
        timeout_sec: float | int | None = None,
        env: dict[str, str] | list[tuple[str, str]] | None = None,
        cwd: str | Path | None = None,
        stdout_path: str | Path | None = None,
        stderr_path: str | Path | None = None,
        limits: dict[str, Any] | None = None,
        preempt_lower: bool = False,
        queue_if_busy: bool = False,
        vmm_bootstrap: bool = False,
        greenctx_bootstrap: bool = False,
        extra_opts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Spawn a supervised job via ``TrayRequest::JobSpawn``."""
        if not cmd:
            raise ValueError("job_spawn requires a non-empty `cmd` list")

        req: dict[str, Any] = {
            "op": "job_spawn",
            "name": name,
            "zone": _normalize_zone(zone),
            "priority": _normalize_priority(priority),
            "tenant_id": tenant_id,
            "device_id": int(device_id),
            "sm_budget": int(sm_budget),
            "spatial_mode": _normalize_spatial_mode(spatial_mode),
            "cmd": [str(tok) for tok in cmd],
            "preempt_lower": bool(preempt_lower),
            "queue_if_busy": bool(queue_if_busy),
            "vmm_bootstrap": bool(vmm_bootstrap),
            "greenctx_bootstrap": bool(greenctx_bootstrap),
        }
        if profile is not None:
            req["profile"] = str(profile)
        if timeout_sec is not None:
            req["max_runtime_sec"] = max(1, int(math.ceil(float(timeout_sec))))
        if env is not None:
            if isinstance(env, dict):
                req["env"] = [[str(k), str(v)] for k, v in env.items()]
            else:
                req["env"] = [[str(k), str(v)] for k, v in env]
        if cwd is not None:
            req["cwd"] = str(cwd)
        if stdout_path is not None:
            req["stdout_path"] = str(stdout_path)
        if stderr_path is not None:
            req["stderr_path"] = str(stderr_path)
        if limits is not None:
            req["limits"] = dict(limits)
        if extra_opts:
            for k, v in extra_opts.items():
                req[k] = v

        return self.rpc(req)

    def job_get(self, job_id: int) -> dict[str, Any]:
        """Fetch live or completed ``JobInfo`` via ``TrayRequest::JobGet``."""
        return self.rpc({"op": "job_get", "job_id": int(job_id)})

    def job_receipt(self, job_id: int) -> dict[str, Any]:
        """Fetch atomic ``JobReceipt`` via ``TrayRequest::JobReceiptGet``."""
        return self.rpc({"op": "job_receipt_get", "job_id": int(job_id)})

    def job_logs(
        self,
        job_id: int,
        *,
        tail_lines: int = 200,
        stderr: bool = False,
    ) -> dict[str, Any]:
        """Fetch stdout/stderr log tail via ``TrayRequest::JobLogs``."""
        return self.rpc({
            "op": "job_logs",
            "job_id": int(job_id),
            "tail_lines": int(tail_lines),
            "stderr": bool(stderr),
        })

    def job_cancel(
        self,
        job_id: int,
        *,
        hard_immediate: bool = False,
        grace_period_sec: int | None = None,
    ) -> dict[str, Any]:
        """Cancel a queued or running job via ``TrayRequest::JobCancel``."""
        req: dict[str, Any] = {
            "op": "job_cancel",
            "job_id": int(job_id),
            "hard_immediate": bool(hard_immediate),
        }
        if grace_period_sec is not None:
            req["grace_period_sec"] = int(grace_period_sec)
        return self.rpc(req)

    def verify_package(
        self,
        path: str | Path,
        *,
        trusted_pubkey_hex: str | None = None,
    ) -> dict[str, Any]:
        """Submit a signed ``.nvlop`` package to ``TrayRequest::VerifyPackage``."""
        req: dict[str, Any] = {
            "op": "verify_package",
            "path": str(path),
        }
        if trusted_pubkey_hex is not None:
            req["trusted_pubkey_hex"] = trusted_pubkey_hex
        return self.rpc(req)

    def verify_tasklet(
        self,
        *,
        raw_sass: bytes | None = None,
        path: str | Path | None = None,
        max_regs: int = 128,
        max_uregs: int = BLACKWELL_MAX_UREGS,
        ret_mode: str = "abs",
        strict_dep_floors: bool = True,
        require_ret_drain_all: bool = True,
        strict_tma_sfi: bool = False,
    ) -> dict[str, Any]:
        """Submit raw SASS bytes or a file path to ``TrayRequest::VerifyTasklet``."""
        if raw_sass is None and path is None:
            raise ValueError("verify_tasklet requires `raw_sass` or `path`")
        req: dict[str, Any] = {
            "op": "verify_tasklet",
            "max_regs": int(max_regs),
            "max_uregs": int(max_uregs),
            "ret_mode": str(ret_mode),
            "strict_dep_floors": bool(strict_dep_floors),
            "require_ret_drain_all": bool(require_ret_drain_all),
            "strict_tma_sfi": bool(strict_tma_sfi),
        }
        if raw_sass is not None:
            req["hex_bytes"] = raw_sass.hex()
        if path is not None:
            req["path"] = str(path)
        return self.rpc(req)

    def sass_hot_kernels(self, limit: int = 64) -> dict[str, Any]:
        """Export captured hot-kernel records via ``TrayRequest::SassHotKernels``."""
        return self.rpc({
            "op": "sass_hot_kernels",
            "limit": int(limit),
        })

    def jit_compile_nccl_bpf(
        self,
        policy_name: str,
        *,
        target_sm: int | None = None,
        publish_to_job_id: int | None = None,
    ) -> dict[str, Any]:
        """Compile and verify an ``NCCLbpf`` policy via ``TrayRequest::JitCompileNcclBpf``."""
        req: dict[str, Any] = {
            "op": "jit_compile_nccl_bpf",
            "policy_name": str(policy_name),
        }
        if target_sm is not None:
            req["target_sm"] = int(target_sm)
        if publish_to_job_id is not None:
            req["publish_to_job_id"] = int(publish_to_job_id)
        return self.rpc(req)

    def jit_cache_stats(self) -> dict[str, Any]:
        """Fetch daemon-side ``nvl-jit`` compilation cache telemetry via ``TrayRequest::JitCacheStats``."""
        return self.rpc({"op": "jit_cache_stats"})


# ---------------------------------------------------------------------------
# nvl-verify Binary & Table Discovery
# ---------------------------------------------------------------------------


def find_nvl_verify_bin(explicit: str | Path | None = None) -> Path:
    """Discover the compiled ``nvl-verify`` binary in priority order."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("NVL_VERIFY_BIN")
    if env_bin:
        candidates.append(Path(env_bin))

    on_path = shutil.which("nvl-verify")
    if on_path:
        candidates.append(Path(on_path))

    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend([
        repo_root.parent / "nvl-os" / "target" / "release" / "nvl-verify",
        repo_root.parent / "nvl-os" / "target" / "debug" / "nvl-verify",
    ])

    for cand in candidates:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
        except OSError:
            continue

    tried = ", ".join(str(p) for p in candidates)
    raise NvlVerifyError(
        f"Could not locate executable `nvl-verify` binary (checked: {tried}). "
        "Build it via `cargo build --release -p nvl-verify` or set NVL_VERIFY_BIN."
    )


_VERIFY_ARCH_SPECS: dict[str, tuple[tuple[str, ...], str, str, str]] = {
    "sm_100a": (("sm100a.json.gz", "sm100a.json"), "dep_latency_sm103a.json", "NVL_SM100A_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm_100": (("sm100a.json.gz", "sm100a.json"), "dep_latency_sm103a.json", "NVL_SM100A_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm100a": (("sm100a.json.gz", "sm100a.json"), "dep_latency_sm103a.json", "NVL_SM100A_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm100": (("sm100a.json.gz", "sm100a.json"), "dep_latency_sm103a.json", "NVL_SM100A_ISA_TABLE", "NVL_DEP_LATENCY"),
    "100": (("sm100a.json.gz", "sm100a.json"), "dep_latency_sm103a.json", "NVL_SM100A_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm_103a": (("sm103a.json.gz", "sm103a.json"), "dep_latency_sm103a.json", "NVL_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm_103": (("sm103a.json.gz", "sm103a.json"), "dep_latency_sm103a.json", "NVL_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm103a": (("sm103a.json.gz", "sm103a.json"), "dep_latency_sm103a.json", "NVL_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm103": (("sm103a.json.gz", "sm103a.json"), "dep_latency_sm103a.json", "NVL_ISA_TABLE", "NVL_DEP_LATENCY"),
    "103": (("sm103a.json.gz", "sm103a.json"), "dep_latency_sm103a.json", "NVL_ISA_TABLE", "NVL_DEP_LATENCY"),
    "sm_120": (("sm120.json.gz", "sm120.json"), "dep_latency_sm120.json", "NVL_SM120_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm_120a": (("sm120.json.gz", "sm120.json"), "dep_latency_sm120.json", "NVL_SM120_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm120": (("sm120.json.gz", "sm120.json"), "dep_latency_sm120.json", "NVL_SM120_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm120a": (("sm120.json.gz", "sm120.json"), "dep_latency_sm120.json", "NVL_SM120_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "120": (("sm120.json.gz", "sm120.json"), "dep_latency_sm120.json", "NVL_SM120_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm_121a": (("sm121a.json.gz", "sm121a.json"), "dep_latency_sm120.json", "NVL_SM121A_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm_121": (("sm121a.json.gz", "sm121a.json"), "dep_latency_sm120.json", "NVL_SM121A_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm121a": (("sm121a.json.gz", "sm121a.json"), "dep_latency_sm120.json", "NVL_SM121A_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "sm121": (("sm121a.json.gz", "sm121a.json"), "dep_latency_sm120.json", "NVL_SM121A_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
    "121": (("sm121a.json.gz", "sm121a.json"), "dep_latency_sm120.json", "NVL_SM121A_ISA_TABLE", "NVL_SM120_DEP_LATENCY"),
}


def default_verify_tables(
    arch: str | Path | None = "sm_103a",
    dep_path: str | Path | None = None,
    *,
    isa_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve ``(<arch>.json[.gz], dep_latency_sm{103a,120}.json)`` table paths.

    Supports all 4 Blackwell architectures (``sm_100a``, ``sm_103a``, ``sm_120``/``sm_120a``,
    ``sm_121a``) as well as explicit ``isa_path`` / ``dep_path`` overrides (including legacy
    positional ``default_verify_tables(isa_path, dep_path)`` invocations).
    """
    eff_isa_path: str | Path | None = isa_path
    eff_arch = "sm_103a"

    if arch is None:
        eff_arch = "sm_103a"
    elif isinstance(arch, Path):
        if eff_isa_path is None:
            eff_isa_path = arch
    else:
        arch_str = str(arch).strip()
        arch_key = arch_str.lower().replace("-", "_")
        if arch_key in _VERIFY_ARCH_SPECS:
            eff_arch = arch_key
        elif (
            eff_isa_path is None
            and (
                dep_path is not None
                or os.sep in arch_str
                or arch_str.endswith((".json", ".json.gz"))
            )
        ):
            eff_isa_path = arch_str
        else:
            raise NvlVerifyError(
                f"Unsupported Blackwell architecture {arch!r} "
                "(supported: sm_100a, sm_103a, sm_120, sm_120a, sm_121a)"
            )

    isa_names, dep_filename, isa_env, dep_env = _VERIFY_ARCH_SPECS[eff_arch]

    table_dirs: list[Path] = []
    env_dir = os.environ.get("CUBIT_TABLES_DIR")
    if env_dir:
        table_dirs.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parents[3]
    table_dirs.extend([
        repo_root.parent / "cubit" / "tables",
        Path("/root/work/cubit/tables"),
        Path("/workspace/cubit/tables"),
        Path("/root/workspace/cubit/tables"),
        Path("/opt/nvl-os/tables"),
    ])

    resolved_isa: Path | None = Path(eff_isa_path) if eff_isa_path is not None else None
    if resolved_isa is None:
        env_isa = os.environ.get(isa_env, "").strip()
        if env_isa:
            cand = Path(env_isa)
            if not cand.is_file():
                raise NvlVerifyError(f"{isa_env}={env_isa!r} does not exist or is not a regular file")
            resolved_isa = cand
    if resolved_isa is None:
        for d in table_dirs:
            for fname in isa_names:
                cand = d / fname
                try:
                    if cand.is_file():
                        resolved_isa = cand
                        break
                except OSError:
                    continue
            if resolved_isa is not None:
                break

    resolved_dep: Path | None = Path(dep_path) if dep_path is not None else None
    if resolved_dep is None:
        env_dep = os.environ.get(dep_env, "").strip()
        if env_dep:
            cand = Path(env_dep)
            if not cand.is_file():
                raise NvlVerifyError(f"{dep_env}={env_dep!r} does not exist or is not a regular file")
            resolved_dep = cand
    if resolved_dep is None:
        for d in table_dirs:
            cand = d / dep_filename
            try:
                if cand.is_file():
                    resolved_dep = cand
                    break
            except OSError:
                continue

    if resolved_isa is None or not resolved_isa.is_file():
        raise NvlVerifyError(
            f"Could not locate {eff_arch} ISA table ({', '.join(isa_names)}) "
            f"(checked: {[str(d) for d in table_dirs]})"
        )
    if resolved_dep is None or not resolved_dep.is_file():
        raise NvlVerifyError(
            f"Could not locate {dep_filename} for {eff_arch} "
            f"(checked: {[str(d) for d in table_dirs]})"
        )
    return resolved_isa, resolved_dep


# ---------------------------------------------------------------------------
# Persistent NvlVerifyDaemon + One-Shot Ed25519 / Package Helpers
# ---------------------------------------------------------------------------


class NvlVerifyDaemon:
    """Persistent subprocess wrapper over ``nvl-verify --daemon`` (<1 ms/query)."""

    def __init__(
        self,
        *,
        binary: str | Path | None = None,
        arch: str = "sm_103a",
        isa_path: str | Path | None = None,
        dep_path: str | Path | None = None,
        startup_timeout: float = 30.0,
        request_timeout: float = 15.0,
        auto_start: bool = True,
    ) -> None:
        self.binary = find_nvl_verify_bin(binary)
        self.arch = arch
        self.isa_path, self.dep_path = default_verify_tables(
            arch=arch, isa_path=isa_path, dep_path=dep_path
        )
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.load_ms: float | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        if auto_start:
            self.start()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _readline_with_timeout(self, timeout: float) -> str:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise NvlVerifyError("nvl-verify daemon process is not running")
        fd = proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            raise NvlVerifyError(f"Timed out after {timeout:.1f}s waiting for nvl-verify --daemon")
        line = proc.stdout.readline()
        if not line:
            stderr_out = ""
            if proc.stderr is not None:
                try:
                    stderr_out = proc.stderr.read().strip()
                except Exception:
                    stderr_out = ""
            rc = proc.poll()
            raise NvlVerifyError(
                f"nvl-verify --daemon exited unexpectedly (rc={rc}): {stderr_out}"
            )
        return line

    def start(self) -> None:
        """Start ``nvl-verify --daemon`` and wait for its ``{"ready": true}`` banner."""
        with self._lock:
            if self.is_running:
                return
            cmd = [
                str(self.binary),
                "--isa",
                str(self.isa_path),
                "--dep",
                str(self.dep_path),
                "--daemon",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                banner_line = self._readline_with_timeout(self.startup_timeout)
                banner = json.loads(banner_line)
                if not isinstance(banner, dict) or not banner.get("ready"):
                    raise NvlVerifyError(f"Unexpected nvl-verify daemon banner: {banner_line!r}")
                self.load_ms = float(banner.get("load_ms", 0.0))
            except Exception:
                self._terminate_locked()
                raise

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass

    def close(self) -> None:
        """Cleanly shut down the persistent ``nvl-verify --daemon`` subprocess."""
        with self._lock:
            self._terminate_locked()

    def __enter__(self) -> NvlVerifyDaemon:
        if not self.is_running:
            self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _send_request(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not self.is_running:
                self.start()
            proc = self._proc
            if proc is None or proc.stdin is None:
                raise NvlVerifyError("nvl-verify daemon stdin unavailable")
            line = json.dumps(req) + "\n"
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except OSError as exc:
                self._terminate_locked()
                raise NvlVerifyError(f"Failed writing request to nvl-verify daemon: {exc}") from exc
            resp_line = self._readline_with_timeout(self.request_timeout)
            try:
                verdict = json.loads(resp_line)
            except json.JSONDecodeError as exc:
                raise NvlVerifyError(
                    f"Invalid JSON verdict from nvl-verify daemon: {resp_line[:200]!r}"
                ) from exc
            if not isinstance(verdict, dict):
                raise NvlVerifyError(f"Expected dict verdict, got {type(verdict).__name__}")
            return verdict

    def verify_bytes(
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
    ) -> dict[str, Any]:
        """Verify raw 128-bit Blackwell SASS tasklet bytes against gates V1–V6."""
        req: dict[str, Any] = {
            "hex_bytes": bytes(raw_sass).hex(),
            "max_regs": int(max_regs),
            "max_uregs": int(max_uregs),
            "ret_mode": str(ret_mode),
            "strict_dep_floors": bool(strict_dep_floors),
            "require_ret_drain_all": bool(require_ret_drain_all),
            "strict_tma_sfi": bool(strict_tma_sfi),
            "legacy_ban_guarded_atomics": bool(legacy_ban_guarded_atomics),
        }
        return self._send_request(req)

    def verify_file(
        self,
        path: str | Path,
        *,
        max_regs: int = 128,
        max_uregs: int = BLACKWELL_MAX_UREGS,
        ret_mode: str = "abs",
        strict_dep_floors: bool = True,
        require_ret_drain_all: bool = True,
        strict_tma_sfi: bool = False,
        legacy_ban_guarded_atomics: bool = False,
    ) -> dict[str, Any]:
        """Verify a raw ``.sass.bin`` file on disk against gates V1–V6."""
        req: dict[str, Any] = {
            "path": str(path),
            "max_regs": int(max_regs),
            "max_uregs": int(max_uregs),
            "ret_mode": str(ret_mode),
            "strict_dep_floors": bool(strict_dep_floors),
            "require_ret_drain_all": bool(require_ret_drain_all),
            "strict_tma_sfi": bool(strict_tma_sfi),
            "legacy_ban_guarded_atomics": bool(legacy_ban_guarded_atomics),
        }
        return self._send_request(req)

    # --- One-shot Ed25519 / .nvlop CLI helpers ---

    @staticmethod
    def keygen(*, binary: str | Path | None = None) -> dict[str, str]:
        """Generate a fresh RFC 8032 Ed25519 keypair via ``nvl-verify --keygen``."""
        return keygen(binary=binary)

    @staticmethod
    def sign_package(
        raw_sass: bytes | str | Path,
        out_path: str | Path,
        seed_hex: str,
        *,
        name: str = "tasklet",
        arch: str = "sm_103a",
        max_regs: int = 128,
        max_uregs: int = BLACKWELL_MAX_UREGS,
        ret_mode: str = "abs",
        strict_tma_sfi: bool = False,
        binary: str | Path | None = None,
    ) -> dict[str, Any]:
        """Sign raw SASS tasklet bytes into a ``.nvlop`` JSON package via ``nvl-verify --sign-pkg``."""
        return sign_package(
            raw_sass,
            out_path,
            seed_hex,
            name=name,
            arch=arch,
            max_regs=max_regs,
            max_uregs=max_uregs,
            ret_mode=ret_mode,
            strict_tma_sfi=strict_tma_sfi,
            binary=binary,
        )

    @staticmethod
    def verify_package(
        pkg_path: str | Path,
        *,
        trusted_pubkey: str | None = None,
        binary: str | Path | None = None,
        arch: str = "sm_103a",
        isa_path: str | Path | None = None,
        dep_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Verify a signed ``.nvlop`` package via ``nvl-verify --verify-pkg``."""
        return verify_package(
            pkg_path,
            trusted_pubkey=trusted_pubkey,
            binary=binary,
            arch=arch,
            isa_path=isa_path,
            dep_path=dep_path,
        )


def keygen(*, binary: str | Path | None = None) -> dict[str, str]:
    """Generate a fresh Ed25519 keypair (`seed_hex`, `pubkey_hex`) via ``nvl-verify --keygen``."""
    exe = find_nvl_verify_bin(binary)
    proc = subprocess.run(
        [str(exe), "--keygen"],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    if proc.returncode != 0:
        raise NvlVerifyError(
            f"nvl-verify --keygen failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    data = json.loads(proc.stdout)
    return {
        "seed_hex": str(data["seed_hex"]),
        "pubkey_hex": str(data["pubkey_hex"]),
    }


def sign_package(
    raw_sass: bytes | str | Path,
    out_path: str | Path,
    seed_hex: str,
    *,
    name: str = "tasklet",
    arch: str = "sm_103a",
    max_regs: int = 128,
    max_uregs: int = BLACKWELL_MAX_UREGS,
    ret_mode: str = "abs",
    strict_tma_sfi: bool = False,
    binary: str | Path | None = None,
) -> dict[str, Any]:
    """Sign raw SASS bytes (or a `.sass.bin` path) into an Ed25519 `.nvlop` package."""
    exe = find_nvl_verify_bin(binary)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp_sass: Path | None = None
    if isinstance(raw_sass, (bytes, bytearray, memoryview)):
        fd, tmp_name = tempfile.mkstemp(prefix="sasskit_nvlop_", suffix=".sass.bin")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(bytes(raw_sass))
        except Exception:
            os.unlink(tmp_name)
            raise
        tmp_sass = Path(tmp_name)
        sass_in = tmp_sass
    else:
        sass_in = Path(raw_sass)

    try:
        cmd = [
            str(exe),
            "--sign-pkg",
            str(out),
            "--seed-hex",
            seed_hex.strip(),
            "--name",
            str(name),
            "--arch",
            str(arch),
            "--max-regs",
            str(int(max_regs)),
            "--max-uregs",
            str(int(max_uregs)),
            "--ret-mode",
            str(ret_mode),
        ]
        if strict_tma_sfi:
            cmd.append("--strict-tma-sfi")
        cmd.append(str(sass_in))

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if proc.returncode != 0:
            raise NvlVerifyError(
                f"nvl-verify --sign-pkg failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return dict(json.loads(proc.stdout))
    finally:
        if tmp_sass is not None:
            tmp_sass.unlink(missing_ok=True)


def verify_package(
    pkg_path: str | Path,
    *,
    trusted_pubkey: str | None = None,
    binary: str | Path | None = None,
    arch: str = "sm_103a",
    isa_path: str | Path | None = None,
    dep_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify a `.nvlop` JSON package (Ed25519 + SHA-256 + V1–V6 gates) via `nvl-verify --verify-pkg`.

    Returns the parsed ``PackageVerifyReport`` dict even when verification fails
    (``nvl-verify`` exits with code 2 after printing structured JSON on rejection).
    """
    exe = find_nvl_verify_bin(binary)
    isa, dep = default_verify_tables(arch=arch, isa_path=isa_path, dep_path=dep_path)
    cmd = [
        str(exe),
        "--isa",
        str(isa),
        "--dep",
        str(dep),
        "--verify-pkg",
        str(pkg_path),
    ]
    if trusted_pubkey is not None:
        cmd.extend(["--trusted-pubkey", trusted_pubkey.strip()])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    out_txt = proc.stdout.strip()
    if out_txt:
        try:
            rep = json.loads(out_txt)
            if isinstance(rep, dict):
                return rep
        except json.JSONDecodeError:
            pass

    raise NvlVerifyError(
        f"nvl-verify --verify-pkg failed (rc={proc.returncode}): "
        f"{proc.stderr.strip() or out_txt}"
    )


# ---------------------------------------------------------------------------
# MegaVM Lock-Free Flight Recorder Binary Decoder (`<QIIIIQ`, 32 bytes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlightRecorderEntry:
    """Exact 32-byte MegaVM Flight Recorder record (``nvl_megavm_abi.h``)."""

    globaltimer_ns: int
    sm_id: int
    event_type: int
    op_epoch: int
    tile_idx: int
    duration_ns: int

    @property
    def event_name(self) -> str:
        return _FLIGHT_EVENT_NAMES.get(self.event_type, f"UNKNOWN({self.event_type})")

    def to_bytes(self) -> bytes:
        """Pack back into exact 32-byte little-endian ``<QIIIIQ`` binary form."""
        return FLIGHT_RECORDER_STRUCT.pack(
            self.globaltimer_ns,
            self.sm_id,
            self.event_type,
            self.op_epoch,
            self.tile_idx,
            self.duration_ns,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "globaltimer_ns": self.globaltimer_ns,
            "sm_id": self.sm_id,
            "event_type": self.event_type,
            "event_name": self.event_name,
            "op_epoch": self.op_epoch,
            "tile_idx": self.tile_idx,
            "duration_ns": self.duration_ns,
        }


def read_flight_recorder(
    path_or_bytes: str | Path | bytes | bytearray | memoryview,
    *,
    skip_empty: bool = False,
) -> list[FlightRecorderEntry]:
    """Unpack exact 32-byte ``<QIIIIQ`` MegaVM ``FlightRecorderEntry`` records.

    Args:
        path_or_bytes: Either a filesystem path to a binary dump or raw bytes.
        skip_empty: When True, skips all-zero unused ring slots
            (``globaltimer_ns == 0 and event_type == 0``).
    """
    if isinstance(path_or_bytes, (str, Path)):
        raw = Path(path_or_bytes).read_bytes()
    else:
        raw = bytes(path_or_bytes)

    if len(raw) % FLIGHT_RECORDER_ENTRY_BYTES != 0:
        raise ValueError(
            f"Flight recorder payload length {len(raw)} is not a multiple of "
            f"{FLIGHT_RECORDER_ENTRY_BYTES} bytes"
        )

    entries: list[FlightRecorderEntry] = []
    for ts, sm_id, event_type, op_epoch, tile_idx, duration_ns in FLIGHT_RECORDER_STRUCT.iter_unpack(raw):
        if skip_empty and ts == 0 and event_type == 0:
            continue
        entries.append(
            FlightRecorderEntry(
                globaltimer_ns=ts,
                sm_id=sm_id,
                event_type=event_type,
                op_epoch=op_epoch,
                tile_idx=tile_idx,
                duration_ns=duration_ns,
            )
        )
    return entries


__all__ = [
    "BLACKWELL_MAX_UREGS",
    "FLIGHT_RECORDER_ENTRY_BYTES",
    "FLIGHT_RECORDER_STRUCT",
    "NVL_FE_CANARY_OK",
    "NVL_FE_PREEMPT_TRAIN",
    "NVL_FE_RCU_SWAP",
    "NVL_FE_TILE_DONE",
    "NVL_FE_WAVE_START",
    "FlightRecorderEntry",
    "NvlBridgeError",
    "NvlTraydClient",
    "NvlTraydError",
    "NvlVerifyDaemon",
    "NvlVerifyError",
    "default_verify_tables",
    "encode_ipc_frame",
    "find_nvl_verify_bin",
    "keygen",
    "read_flight_recorder",
    "recv_ipc_frame",
    "sign_package",
    "verify_package",
]
