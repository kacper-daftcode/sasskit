"""Unit tests for multi-arch NVL-OS bridge enhancements in `sasskit.backend.nvl_bridge`."""

from __future__ import annotations

import socket
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from sasskit.backend.nvl_bridge import (
    _SPATIAL_MODE_ALIASES,
    _normalize_spatial_mode,
    NvlTraydClient,
    NvlVerifyError,
    default_verify_tables,
    encode_ipc_frame,
    recv_ipc_frame,
)


class _MockTraydServer:
    """Minimal AF_UNIX `<IB` framed JSON echo/capture server matching `nvl-proto`."""

    def __init__(self, sock_path: Path, response_fn: Any) -> None:
        self.sock_path = sock_path
        self.response_fn = response_fn
        self.requests: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(sock_path))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockTraydServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()
        self.sock_path.unlink(missing_ok=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                req = recv_ipc_frame(conn)
                self.requests.append(req)
                resp = self.response_fn(req)
                conn.sendall(encode_ipc_frame(resp, fd_flag=0))


class TestNvlBridgeMultiArch(unittest.TestCase):
    def test_sfi_spatial_mps_aliases_resolve_cleanly(self) -> None:
        for alias in (
            "sfi_spatial_mps",
            "sfi-spatial-mps",
            "sfi_mps",
            "sfi",
            "SFI",
            "SFI-SPATIAL-MPS",
            "  sfi_mps  ",
        ):
            self.assertEqual(
                _normalize_spatial_mode(alias),
                "sfi_spatial_mps",
                f"alias {alias!r} failed to normalize to 'sfi_spatial_mps'",
            )
        for key in ("sfi_spatial_mps", "sfi-spatial-mps", "sfi_mps", "sfi"):
            self.assertEqual(_SPATIAL_MODE_ALIASES[key], "sfi_spatial_mps")
        # Existing modes remain intact
        self.assertEqual(_normalize_spatial_mode("greenctx"), "hard_isolated_greenctx")
        self.assertEqual(_normalize_spatial_mode("mps"), "trusted_spatial_mps")

    def test_default_verify_tables_all_four_blackwell_arches(self) -> None:
        expected = [
            ("sm_100a", "sm100a.json", "dep_latency_sm103a.json"),
            ("sm_103a", "sm103a.json", "dep_latency_sm103a.json"),
            ("sm_120", "sm120.json", "dep_latency_sm120.json"),
            ("sm_120a", "sm120.json", "dep_latency_sm120.json"),
            ("sm_121a", "sm121a.json", "dep_latency_sm120.json"),
        ]
        for arch, isa_prefix, dep_name in expected:
            isa, dep = default_verify_tables(arch)
            self.assertTrue(isa.is_file(), f"{arch}: ISA file missing at {isa}")
            self.assertTrue(dep.is_file(), f"{arch}: dep file missing at {dep}")
            self.assertTrue(
                isa.name.startswith(isa_prefix),
                f"{arch}: expected {isa_prefix}*, got {isa.name}",
            )
            self.assertEqual(
                dep.name,
                dep_name,
                f"{arch}: expected {dep_name}, got {dep.name}",
            )

        # Default (no args) resolves sm_103a
        isa_def, dep_def = default_verify_tables()
        self.assertTrue(isa_def.name.startswith("sm103a.json"))
        self.assertEqual(dep_def.name, "dep_latency_sm103a.json")

        # Legacy positional (isa_path, dep_path) override continues to work
        isa_120, dep_120 = default_verify_tables("sm_120")
        isa_pos, dep_pos = default_verify_tables(isa_120, dep_120)
        self.assertEqual((isa_pos, dep_pos), (isa_120, dep_120))
        isa_kw, dep_kw = default_verify_tables(isa_path=isa_120, dep_path=dep_120)
        self.assertEqual((isa_kw, dep_kw), (isa_120, dep_120))

        # Unsupported arch fails closed with NvlVerifyError
        with self.assertRaises(NvlVerifyError):
            default_verify_tables("sm_80")

    def test_sass_hot_kernels_and_jit_compile_nccl_bpf_serialization(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nvl_bridge_multiarch_") as tmpdir:
            sock_path = Path(tmpdir) / "trayd.sock"

            def handle(req: dict[str, Any]) -> dict[str, Any]:
                op = req.get("op")
                if op == "sass_hot_kernels":
                    return {
                        "op": "sass_hot_kernels",
                        "records": [
                            {
                                "cubin_sha256": "a" * 64,
                                "arch_sm": 120,
                                "kernel_count": 3,
                                "rewrite_count": 17,
                                "cold_rewrite_us": 1234.5,
                                "last_seen_unix_ms": 1_766_840_000_000,
                                "tenant_id": "zone-b-worker",
                            }
                        ],
                    }
                if op == "jit_compile_nccl_bpf":
                    return {
                        "op": "jit_compiled",
                        "policy_name": req["policy_name"],
                        "target_sm": req.get("target_sm", 103),
                        "raw_sass_bytes": 512,
                        "vm_gprs_used": 0,
                        "compile_us": 420.0,
                        "verify_us": 180.0,
                        "cache_hit": False,
                        "published_epoch": 1 if req.get("publish_to_job_id") is not None else None,
                    }
                if op == "jit_cache_stats":
                    return {
                        "op": "jit_cache_stats",
                        "enabled": True,
                        "cached_entries": 2,
                        "compiles_ok": 2,
                        "compiles_failed": 0,
                        "cache_hits": 4,
                        "supported_arches": [100, 103, 120, 121],
                    }
                if op == "job_spawn":
                    return {"op": "job_spawned", "job_id": 7}
                return {"op": "error", "code": "UNKNOWN", "message": f"unexpected {op}"}

            with _MockTraydServer(sock_path, handle) as srv:
                client = NvlTraydClient(sock_path, timeout=5.0)

                # 1. sass_hot_kernels default limit=64 and custom limit=16
                resp_hot_default = client.sass_hot_kernels()
                self.assertEqual(len(resp_hot_default["records"]), 1)
                self.assertEqual(resp_hot_default["records"][0]["arch_sm"], 120)

                resp_hot_16 = client.sass_hot_kernels(limit=16)
                self.assertEqual(len(resp_hot_16["records"]), 1)

                # 2. jit_compile_nccl_bpf minimal and full arguments
                resp_jit_min = client.jit_compile_nccl_bpf("collective_tuner")
                self.assertEqual(resp_jit_min["vm_gprs_used"], 0)

                resp_jit_full = client.jit_compile_nccl_bpf(
                    "pcie_gen5_collective_tuner",
                    target_sm=120,
                    publish_to_job_id=99,
                )
                self.assertEqual(resp_jit_full["target_sm"], 120)
                self.assertEqual(resp_jit_full["published_epoch"], 1)

                # 3. jit_cache_stats
                resp_stats = client.jit_cache_stats()
                self.assertTrue(resp_stats["enabled"])
                self.assertIn(120, resp_stats["supported_arches"])

                # 4. job_spawn with sfi-spatial-mps alias normalizes to sfi_spatial_mps
                client.job_spawn(
                    "sfi_test_job",
                    ["/bin/true"],
                    zone="zone_b",
                    spatial_mode="sfi-spatial-mps",
                )

                self.assertEqual(
                    srv.requests[0],
                    {"op": "sass_hot_kernels", "limit": 64},
                )
                self.assertEqual(
                    srv.requests[1],
                    {"op": "sass_hot_kernels", "limit": 16},
                )
                self.assertEqual(
                    srv.requests[2],
                    {
                        "op": "jit_compile_nccl_bpf",
                        "policy_name": "collective_tuner",
                    },
                )
                self.assertEqual(
                    srv.requests[3],
                    {
                        "op": "jit_compile_nccl_bpf",
                        "policy_name": "pcie_gen5_collective_tuner",
                        "target_sm": 120,
                        "publish_to_job_id": 99,
                    },
                )
                self.assertEqual(
                    srv.requests[4],
                    {"op": "jit_cache_stats"},
                )
                self.assertEqual(srv.requests[5]["spatial_mode"], "sfi_spatial_mps")


if __name__ == "__main__":
    unittest.main()
