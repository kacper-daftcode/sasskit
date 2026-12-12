"""Fleet Watch (`sasskit fleet-watch`): MegaVM Flight Recorder + captured store -> Zone B nightly queue.

Unpacks host-mapped 32-byte ``FlightRecorderEntry`` binary rings per
``nvl-os/kernels/megavm/nvl_megavm_abi.h`` (`<QIIIIQ`), scans ``libsasskit_hook.so``
``captured/events.jsonl`` & ``captured/*.cubin`` while skipping SHA-256 digests already
registered in ``index.json``, and builds a prioritized Zone B nightly optimization queue
with JSON manifest export.
"""

from __future__ import annotations

import json
import math
import struct
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sasskit.backend.cubit_bridge import canonical_arch
from sasskit.backend.fatbin import detect_cubin_arch

# Exact ABI constants from `nvl-os/kernels/megavm/nvl_megavm_abi.h`
FLIGHT_ENTRY_FMT = "<QIIIIQ"
FLIGHT_ENTRY_SIZE = struct.calcsize(FLIGHT_ENTRY_FMT)  # 32 bytes
NVL_FLIGHT_RING_CAP = 4096

NVL_FE_WAVE_START = 1
NVL_FE_TILE_DONE = 2
NVL_FE_RCU_SWAP = 3
NVL_FE_PREEMPT_TRAIN = 4
NVL_FE_CANARY_OK = 5

_SM120_ARCHES = frozenset({"sm_120", "sm_120a", "sm_121a"})


@dataclass
class OpHotspot:
    """Aggregated MegaVM op hotspot extracted from ``NVL_FE_TILE_DONE`` flight records."""

    op_id: int
    total_duration_ns: int
    tile_count: int
    mean_ns: float
    p99_ns: float
    sm_count: int
    last_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "total_duration_ns": self.total_duration_ns,
            "tile_count": self.tile_count,
            "mean_ns": round(self.mean_ns, 3),
            "p99_ns": round(self.p99_ns, 3),
            "sm_count": self.sm_count,
            "last_epoch": self.last_epoch,
        }


@dataclass
class CapturedKernelHotspot:
    """Unoptimized binary cubin hotspot captured by ``libsasskit_hook.so`` (`record` mode)."""

    sha256: str
    seen_count: int
    size_bytes: int
    cubin_path: Path | None
    apis: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "seen_count": self.seen_count,
            "size_bytes": self.size_bytes,
            "cubin_path": str(self.cubin_path) if self.cubin_path is not None else None,
            "apis": list(self.apis),
        }


@dataclass
class FleetWorkItem:
    """Single prioritized Zone B nightly optimization task (`.nvlop` tasklet or `.cubin`)."""

    kind: Literal["nvlop", "cubin"]
    identifier: str
    priority_score: float
    arch: str
    recommended_passes: list[str]
    source_path: Path | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "identifier": self.identifier,
            "priority_score": round(self.priority_score, 4),
            "arch": self.arch,
            "recommended_passes": list(self.recommended_passes),
            "source_path": str(self.source_path) if self.source_path is not None else None,
            "metadata": dict(self.metadata),
        }


def _percentile_nearest_rank(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    rank = max(1, min(len(sorted_vals), math.ceil(q * len(sorted_vals))))
    return float(sorted_vals[rank - 1])


def _extract_registered_sha256s(index_path: Path) -> set[str]:
    """Read `$SASSKIT_STORE/index.json` across supported dict/list schemas and return known SHA-256s."""
    if not index_path.is_file():
        return set()
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()

    registered: set[str] = set()

    def _add_if_sha(val: Any) -> None:
        if not isinstance(val, str):
            return
        tok = val.strip().lower()
        # Handle composite keys like "<sha256>:<arch>:<sm_slice>" or "<sha256>|..."
        for sep in (":", "|", "/"):
            if sep in tok:
                tok = tok.split(sep, 1)[0]
        if len(tok) == 64 and all(c in "0123456789abcdef" for c in tok):
            registered.add(tok)

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _add_if_sha(k)
                if k in ("sha256", "orig_sha256", "source_sha256", "input_sha256", "cubin_sha256"):
                    _add_if_sha(v)
                elif isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, str):
                    _add_if_sha(item)
                else:
                    _walk(item)

    _walk(raw)
    return registered


def _default_passes_for(kind: Literal["nvlop", "cubin"], arch: str) -> list[str]:
    canon = canonical_arch(arch)
    if canon in _SM120_ARCHES:
        if kind == "nvlop":
            return ["build-nvlop", "rewrite:reuse-inject", "tune:sm120_llm_decode"]
        return ["audit", "rewrite:l2-policy", "rewrite:sm120-port-balance", "tune"]
    # Datacenter Blackwell (B300 / B200) and Vera Rubin (sm_107)
    if kind == "nvlop":
        return [
            "build-nvlop",
            "rewrite:b300-ffma2-ur",
            "rewrite:reuse-inject",
            "tune:b300_megavm_nvlop",
        ]
    return ["audit", "rewrite:coexec-polite", "rewrite:reuse-inject", "tune"]


def _captured_rank_score(seen_count: int, size_bytes: int) -> float:
    return float(seen_count) * (1.0 + math.log2(max(1, size_bytes) / 1024.0 + 1.0))


class FleetWatcher:
    """Ingests MegaVM Flight Recorder rings and captured cubin stores into Zone B work queues."""

    def parse_flight_recorder(
        self,
        data: bytes,
        *,
        op_metadata: dict[Any, int] | Callable[[int, int], int] | None = None,
    ) -> list[OpHotspot]:
        """Unpack 32-byte ``FlightRecorderEntry`` structs (`<QIIIIQ`), filter ``NVL_FE_TILE_DONE`` (2), and aggregate per ``op_id``.

        If ``NVL_FE_RCU_SWAP`` (`event_type == 3`) entries are present in the ring, their
        ``(op_epoch -> tile_idx=op_id)`` mapping (per ``nvl_megavm.cu``) is automatically
        used unless overridden by ``op_metadata``.
        """
        n_records = len(data) // FLIGHT_ENTRY_SIZE
        if n_records == 0:
            return []

        entries = [
            struct.unpack_from(FLIGHT_ENTRY_FMT, data, idx * FLIGHT_ENTRY_SIZE)
            for idx in range(n_records)
        ]

        # Extract epoch -> op_id associations emitted by RCU hot-swap records (`NVL_FE_RCU_SWAP == 3`)
        rcu_epoch_to_op: dict[int, int] = {}
        for _ts, _sm_id, ev_type, op_epoch, tile_idx, _dur_ns in entries:
            if ev_type == NVL_FE_RCU_SWAP:
                rcu_epoch_to_op[int(op_epoch)] = int(tile_idx)

        durations_by_op: dict[int, list[int]] = defaultdict(list)
        sms_by_op: dict[int, set[int]] = defaultdict(set)
        last_epoch_by_op: dict[int, int] = {}

        for _ts, sm_id, ev_type, op_epoch, tile_idx, dur_ns in entries:
            if ev_type != NVL_FE_TILE_DONE:
                continue

            if callable(op_metadata):
                op_id = int(op_metadata(int(op_epoch), int(tile_idx)))
            elif isinstance(op_metadata, dict):
                if (int(op_epoch), int(tile_idx)) in op_metadata:
                    op_id = int(op_metadata[(int(op_epoch), int(tile_idx))])
                elif int(op_epoch) in op_metadata:
                    op_id = int(op_metadata[int(op_epoch)])
                elif int(tile_idx) in op_metadata:
                    op_id = int(op_metadata[int(tile_idx)])
                else:
                    op_id = rcu_epoch_to_op.get(int(op_epoch), int(op_epoch))
            elif int(op_epoch) in rcu_epoch_to_op:
                op_id = rcu_epoch_to_op[int(op_epoch)]
            else:
                op_id = int(op_epoch)

            durations_by_op[op_id].append(int(dur_ns))
            sms_by_op[op_id].add(int(sm_id))
            prev_ep = last_epoch_by_op.get(op_id, -1)
            if int(op_epoch) > prev_ep:
                last_epoch_by_op[op_id] = int(op_epoch)

        hotspots: list[OpHotspot] = []
        for op_id, durs in durations_by_op.items():
            sorted_durs = sorted(durs)
            total_ns = sum(sorted_durs)
            count = len(sorted_durs)
            mean_ns = total_ns / count if count > 0 else 0.0
            p99_ns = _percentile_nearest_rank(sorted_durs, 0.99)
            hotspots.append(
                OpHotspot(
                    op_id=op_id,
                    total_duration_ns=total_ns,
                    tile_count=count,
                    mean_ns=mean_ns,
                    p99_ns=p99_ns,
                    sm_count=len(sms_by_op[op_id]),
                    last_epoch=last_epoch_by_op[op_id],
                )
            )

        hotspots.sort(key=lambda h: (-h.total_duration_ns, -h.p99_ns, h.op_id))
        return hotspots

    def scan_captured_store(self, store_root: Path | str) -> list[CapturedKernelHotspot]:
        """Scan ``captured/events.jsonl`` and ``captured/*.cubin``, skipping SHA-256s in ``index.json``."""
        root = Path(store_root)
        captured_dir = root / "captured"
        registered = _extract_registered_sha256s(root / "index.json")

        seen_counts: dict[str, int] = defaultdict(int)
        sizes: dict[str, int] = {}
        paths: dict[str, Path | None] = {}
        apis: dict[str, set[str]] = defaultdict(set)

        events_file = captured_dir / "events.jsonl"
        if events_file.is_file():
            for raw_line in events_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                sha = str(
                    rec.get("sha256")
                    or rec.get("orig_sha256")
                    or rec.get("cubin_sha256")
                    or rec.get("hash")
                    or ""
                ).strip().lower()
                if not sha:
                    continue
                inc = int(rec.get("count", 1))
                seen_counts[sha] += max(1, inc)
                sz = rec.get("size_bytes", rec.get("size", rec.get("bytes")))
                if sz is not None:
                    sizes[sha] = max(sizes.get(sha, 0), int(sz))
                api = rec.get("api") or rec.get("hook") or rec.get("loader_api")
                if api:
                    apis[sha].add(str(api))
                cpath = rec.get("cubin_path") or rec.get("path")
                if cpath:
                    cand = Path(str(cpath))
                    if not cand.is_absolute():
                        cand = root / cand
                    paths[sha] = cand

        # Discover captured `.cubin` blobs on disk and resolve authoritative sizes
        if captured_dir.is_dir():
            for cubin_file in sorted(captured_dir.glob("*.cubin")):
                sha = cubin_file.stem.strip().lower()
                if not sha:
                    continue
                try:
                    fsize = cubin_file.stat().st_size
                except OSError:
                    fsize = 0
                paths[sha] = cubin_file
                sizes[sha] = max(sizes.get(sha, 0), fsize)
                if seen_counts[sha] == 0:
                    seen_counts[sha] = 1

        hotspots: list[CapturedKernelHotspot] = []
        for sha, count in seen_counts.items():
            if sha in registered:
                continue
            cpath = paths.get(sha)
            if cpath is None:
                cand = captured_dir / f"{sha}.cubin"
                if cand.is_file():
                    cpath = cand
            sz = sizes.get(sha, 0)
            if sz == 0 and cpath is not None and cpath.is_file():
                try:
                    sz = cpath.stat().st_size
                except OSError:
                    sz = 0
            hotspots.append(
                CapturedKernelHotspot(
                    sha256=sha,
                    seen_count=count,
                    size_bytes=sz,
                    cubin_path=cpath,
                    apis=sorted(apis.get(sha, set())),
                )
            )

        hotspots.sort(
            key=lambda h: (
                -_captured_rank_score(h.seen_count, h.size_bytes),
                -h.seen_count,
                -h.size_bytes,
                h.sha256,
            )
        )
        return hotspots

    def build_nightly_queue(
        self,
        flight_data: bytes | Path | None = None,
        store_root: Path | str | None = None,
        arch: str = "sm_103a",
        max_items: int = 10,
        *,
        op_metadata: dict[Any, int] | Callable[[int, int], int] | None = None,
        nvlop_dir: Path | str | None = None,
        manifest_path: Path | str | None = None,
    ) -> list[FleetWorkItem]:
        """Prioritize MegaVM op hotspots and unoptimized captured cubins into a Zone B queue."""
        canon_arch = canonical_arch(arch)
        if canon_arch in ("auto", "unknown"):
            canon_arch = "sm_103a"

        items: list[FleetWorkItem] = []

        # 1. MegaVM Flight Recorder hotspots (`kind="nvlop"`)
        if flight_data is not None:
            raw_bytes = Path(flight_data).read_bytes() if isinstance(flight_data, (str, Path)) else flight_data
            op_hotspots = self.parse_flight_recorder(raw_bytes, op_metadata=op_metadata)
            nvlop_base = Path(nvlop_dir) if nvlop_dir is not None else None
            for hs in op_hotspots:
                # Microsecond-scaled total GPU time + p99 tail pressure + SM spread
                score = (
                    (hs.total_duration_ns / 1_000.0) * (1.0 + 0.02 * float(hs.sm_count))
                    + 0.25 * (hs.p99_ns / 1_000.0)
                )
                src_path: Path | None = None
                if nvlop_base is not None:
                    cand = nvlop_base / f"op_{hs.op_id}.nvlop"
                    if cand.is_file():
                        src_path = cand
                items.append(
                    FleetWorkItem(
                        kind="nvlop",
                        identifier=f"op_{hs.op_id}",
                        priority_score=round(score, 4),
                        arch=canon_arch,
                        recommended_passes=_default_passes_for("nvlop", canon_arch),
                        source_path=src_path,
                        metadata=hs.to_dict(),
                    )
                )

        # 2. Captured runtime cubin hotspots (`kind="cubin"`)
        if store_root is not None:
            cap_hotspots = self.scan_captured_store(store_root)
            for ch in cap_hotspots:
                item_arch = canon_arch
                if ch.cubin_path is not None and ch.cubin_path.is_file():
                    try:
                        det = detect_cubin_arch(ch.cubin_path.read_bytes())
                        if det not in ("auto", "unknown"):
                            item_arch = canonical_arch(det)
                    except Exception:
                        pass
                score = _captured_rank_score(ch.seen_count, ch.size_bytes)
                items.append(
                    FleetWorkItem(
                        kind="cubin",
                        identifier=ch.sha256,
                        priority_score=round(score, 4),
                        arch=item_arch,
                        recommended_passes=_default_passes_for("cubin", item_arch),
                        source_path=ch.cubin_path,
                        metadata=ch.to_dict(),
                    )
                )

        items.sort(key=lambda it: (-it.priority_score, it.kind, it.identifier))
        queue = items[: max(0, int(max_items))]

        if manifest_path is not None:
            self.export_manifest(queue, manifest_path, arch=canon_arch)

        return queue

    def export_manifest(
        self,
        items: list[FleetWorkItem],
        out_path: Path | str | None = None,
        *,
        zone: str = "zone_b",
        arch: str | None = None,
    ) -> dict[str, Any]:
        """Export a Zone B nightly optimization queue as a structured JSON manifest."""
        payload: dict[str, Any] = {
            "schema_version": "sasskit-fleet-queue-1",
            "zone": zone,
            "arch": canonical_arch(arch) if arch else (items[0].arch if items else "sm_103a"),
            "item_count": len(items),
            "items": [it.to_dict() for it in items],
        }
        if out_path is not None:
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
            tmp.replace(dest)
        return payload
