"""Content-addressed artifact store for optimized cubins, certs, and runtime captures.

Layout under ``root``:
- ``blobs/<opt_sha256>.cubin``: content-addressed optimized cubin bytes
- ``certs/<opt_sha256>.json``: optional certification / benchmark report JSON
- ``index.json``: canonical store metadata index
- ``index.tsv``: flat tab-separated lookup table atomically exported for ``libsasskit_hook.so``
  (format: ``<orig_sha256>\\t<arch>\\t<sm_slice>\\t<rel_replacement_path>\\n``)
- ``captured/<sha256>.cubin`` + ``captured/events.jsonl``: populated by ``libsasskit_hook.so``
  when ``SASSKIT_MODE=record``
- ``applied_events.jsonl``: populated by ``libsasskit_hook.so`` when ``SASSKIT_MODE=apply``
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import canonical_arch
from sasskit.backend.fatbin import detect_cubin_arch

INDEX_SCHEMA_VERSION = 1


def _is_hex64(value: str) -> bool:
    if len(value) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in value)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write bytes to ``dest`` via a sibling temp file + ``os.replace``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fp:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(dest: Path, text: str) -> None:
    _atomic_write_bytes(dest, text.encode("utf-8"))


def _resolve_cubin_input(
    value: bytes | bytearray | memoryview | str | Path,
    *,
    allow_sha256_str: bool = False,
) -> tuple[bytes | None, str]:
    """Return ``(raw_bytes_or_None, sha256_hex)`` from raw bytes, file path, or sha256 string."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return raw, hashlib.sha256(raw).hexdigest()
    if isinstance(value, (str, Path)):
        if isinstance(value, str) and allow_sha256_str and _is_hex64(value) and not Path(value).exists():
            return None, value.lower()
        p = Path(value)
        raw = p.read_bytes()
        return raw, hashlib.sha256(raw).hexdigest()
    raise TypeError(f"Expected bytes or Path for cubin input, got {type(value).__name__}")


def _normalize_cert(cert: Any) -> dict[str, Any]:
    """Convert a certification object, dict, JSON string, or JSON path into a JSON-serializable dict."""
    if isinstance(cert, dict):
        return cert
    if dataclasses.is_dataclass(cert) and not isinstance(cert, type):
        return dataclasses.asdict(cert)
    if hasattr(cert, "to_dict") and callable(cert.to_dict):
        res = cert.to_dict()
        if isinstance(res, dict):
            return res
    if isinstance(cert, Path):
        return dict(json.loads(cert.read_text(encoding="utf-8")))
    if isinstance(cert, str):
        p = Path(cert)
        if p.is_file():
            return dict(json.loads(p.read_text(encoding="utf-8")))
        return dict(json.loads(cert))
    raise TypeError(f"Unsupported cert type: {type(cert).__name__}")


@dataclass(frozen=True)
class StoreEntry:
    """One registered mapping from an original cubin SHA-256 to an optimized artifact."""

    orig_sha256: str
    opt_sha256: str
    arch: str
    kernel_name: str = ""
    sm_slice: int = 0
    rel_path: str = ""
    cert_path: str | None = None
    speedup: float | None = None
    registered_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "orig_sha256": self.orig_sha256,
            "opt_sha256": self.opt_sha256,
            "arch": self.arch,
            "kernel_name": self.kernel_name,
            "sm_slice": self.sm_slice,
            "rel_path": self.rel_path,
            "cert_path": self.cert_path,
            "speedup": self.speedup,
            "registered_at": self.registered_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoreEntry:
        return cls(
            orig_sha256=str(data["orig_sha256"]).lower(),
            opt_sha256=str(data["opt_sha256"]).lower(),
            arch=str(data["arch"]),
            kernel_name=str(data.get("kernel_name", "")),
            sm_slice=int(data.get("sm_slice", 0)),
            rel_path=str(data["rel_path"]),
            cert_path=str(data["cert_path"]) if data.get("cert_path") is not None else None,
            speedup=float(data["speedup"]) if data.get("speedup") is not None else None,
            registered_at=str(data.get("registered_at", "")),
            metadata=dict(data.get("metadata") or {}),
        )


class ArtifactStore:
    """Content-addressed store backing both offline management and ``libsasskit_hook.so``."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.blobs_dir = self.root / "blobs"
        self.certs_dir = self.root / "certs"
        self.captured_dir = self.root / "captured"
        self.index_json_path = self.root / "index.json"
        self.index_tsv_path = self.root / "index.tsv"
        self.applied_events_path = self.root / "applied_events.jsonl"

    def _load_entries(self) -> list[StoreEntry]:
        if not self.index_json_path.is_file():
            return []
        payload = json.loads(self.index_json_path.read_text(encoding="utf-8"))
        raw_entries = payload.get("entries", []) if isinstance(payload, dict) else []
        return [StoreEntry.from_dict(item) for item in raw_entries]

    def _save_indices(self, entries: list[StoreEntry]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        index_obj = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "entries": [e.to_dict() for e in entries],
        }
        _atomic_write_text(
            self.index_json_path,
            json.dumps(index_obj, indent=2, sort_keys=True) + "\n",
        )
        tsv_lines = [
            "# sasskit ArtifactStore index (consumed by libsasskit_hook.so)",
            "# orig_sha256\tarch\tsm_slice\trel_path",
        ]
        for e in entries:
            tsv_lines.append(f"{e.orig_sha256}\t{e.arch}\t{e.sm_slice}\t{e.rel_path}")
        _atomic_write_text(self.index_tsv_path, "\n".join(tsv_lines) + "\n")

    def register(
        self,
        orig_cubin: bytes | bytearray | Path | str,
        opt_cubin: bytes | bytearray | Path | str,
        arch: str = "auto",
        kernel_name: str = "",
        sm_slice: int = 0,
        cert: Any | None = None,
        speedup: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StoreEntry:
        """Register an optimized cubin keyed by ``(orig_sha256, arch, sm_slice)``."""
        _orig_bytes, orig_sha = _resolve_cubin_input(orig_cubin, allow_sha256_str=True)
        opt_bytes, opt_sha = _resolve_cubin_input(opt_cubin, allow_sha256_str=False)
        if opt_bytes is None or len(opt_bytes) == 0:
            raise ValueError("opt_cubin must be non-empty cubin bytes or a valid file path")

        canon_arch = canonical_arch(arch)
        if canon_arch in ("auto", "unknown", ""):
            detected = detect_cubin_arch(opt_bytes)
            canon_arch = canonical_arch(detected) if detected != "unknown" else "unknown"

        rel_path = f"blobs/{opt_sha}.cubin"
        blob_dest = self.root / rel_path
        _atomic_write_bytes(blob_dest, opt_bytes)

        cert_rel_path: str | None = None
        if cert is not None:
            cert_dict = _normalize_cert(cert)
            cert_rel_path = f"certs/{opt_sha}.json"
            _atomic_write_text(
                self.root / cert_rel_path,
                json.dumps(cert_dict, indent=2, sort_keys=True) + "\n",
            )

        slice_int = int(sm_slice)
        entry = StoreEntry(
            orig_sha256=orig_sha.lower(),
            opt_sha256=opt_sha.lower(),
            arch=canon_arch,
            kernel_name=str(kernel_name),
            sm_slice=slice_int,
            rel_path=rel_path,
            cert_path=cert_rel_path,
            speedup=float(speedup) if speedup is not None else None,
            registered_at=datetime.now(timezone.utc).isoformat(),
            metadata=dict(metadata or {}),
        )

        entries = self._load_entries()
        key = (entry.orig_sha256, entry.arch, entry.sm_slice)
        updated: list[StoreEntry] = []
        replaced = False
        for existing in entries:
            if (existing.orig_sha256, existing.arch, existing.sm_slice) == key:
                updated.append(entry)
                replaced = True
            else:
                updated.append(existing)
        if not replaced:
            updated.append(entry)

        self._save_indices(updated)
        return entry

    def lookup(
        self,
        orig_sha256: str,
        arch: str | None = None,
        sm_slice: int | None = None,
    ) -> StoreEntry | None:
        """Look up a registered replacement by ``orig_sha256`` (and optional ``arch``/``sm_slice``)."""
        target_sha = orig_sha256.strip().lower()
        target_arch = canonical_arch(arch) if arch is not None else None
        matches: list[StoreEntry] = []
        for entry in self._load_entries():
            if entry.orig_sha256 != target_sha:
                continue
            if target_arch is not None and canonical_arch(entry.arch) != target_arch:
                continue
            if sm_slice is not None and entry.sm_slice != int(sm_slice):
                continue
            matches.append(entry)

        if not matches:
            return None
        if sm_slice is None:
            for m in matches:
                if m.sm_slice == 0:
                    return m
        return matches[0]

    def list_entries(self) -> list[StoreEntry]:
        """Return all registered store entries."""
        return self._load_entries()

    def read_blob(self, entry: StoreEntry) -> bytes:
        """Read optimized cubin bytes for ``entry``."""
        return (self.root / entry.rel_path).read_bytes()

    def verify_integrity(self) -> list[str]:
        """Verify every blob's SHA-256 matches ``opt_sha256``, certs parse, and ``index.tsv`` syncs."""
        errors: list[str] = []
        if not self.index_json_path.is_file():
            return errors

        try:
            entries = self._load_entries()
        except Exception as exc:
            return [f"Failed to parse {self.index_json_path}: {exc}"]

        root_resolved = self.root.resolve()
        expected_tsv_rows: set[tuple[str, str, str, str]] = set()

        for entry in entries:
            blob_path = (self.root / entry.rel_path).resolve()
            try:
                blob_path.relative_to(root_resolved)
            except ValueError:
                errors.append(
                    f"Entry {entry.orig_sha256[:12]} has unsafe rel_path outside store: {entry.rel_path}"
                )
                continue

            if not blob_path.is_file():
                errors.append(
                    f"Missing blob for orig={entry.orig_sha256[:12]}: {entry.rel_path}"
                )
            else:
                actual_sha = hashlib.sha256(blob_path.read_bytes()).hexdigest()
                if actual_sha != entry.opt_sha256:
                    errors.append(
                        f"SHA-256 mismatch for {entry.rel_path}: "
                        f"expected={entry.opt_sha256} actual={actual_sha}"
                    )

            if entry.cert_path is not None:
                cert_full = (self.root / entry.cert_path).resolve()
                if not cert_full.is_file():
                    errors.append(
                        f"Missing cert for orig={entry.orig_sha256[:12]}: {entry.cert_path}"
                    )
                else:
                    try:
                        json.loads(cert_full.read_text(encoding="utf-8"))
                    except Exception as exc:
                        errors.append(f"Invalid cert JSON {entry.cert_path}: {exc}")

            expected_tsv_rows.add(
                (entry.orig_sha256, entry.arch, str(entry.sm_slice), entry.rel_path)
            )

        if entries:
            if not self.index_tsv_path.is_file():
                errors.append(f"Missing index.tsv at {self.index_tsv_path}")
            else:
                actual_tsv_rows: set[tuple[str, str, str, str]] = set()
                for raw_line in self.index_tsv_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) != 4:
                        errors.append(f"Malformed index.tsv line: {raw_line!r}")
                        continue
                    actual_tsv_rows.add((parts[0].lower(), parts[1], parts[2], parts[3]))
                if actual_tsv_rows != expected_tsv_rows:
                    errors.append(
                        "index.tsv is out of sync with index.json "
                        f"(expected {len(expected_tsv_rows)} rows, found {len(actual_tsv_rows)})"
                    )

        return errors

    def list_captured(self) -> list[dict[str, Any]]:
        """Read ``captured/events.jsonl`` and ``captured/*.cubin`` into aggregated capture records."""
        records: dict[str, dict[str, Any]] = {}

        events_path = self.captured_dir / "events.jsonl"
        if events_path.is_file():
            for raw_line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sha = str(ev.get("sha256", "")).lower()
                if not sha:
                    continue
                rec = records.setdefault(
                    sha,
                    {
                        "sha256": sha,
                        "path": str(self.captured_dir / f"{sha}.cubin"),
                        "exists": False,
                        "size": int(ev.get("size", 0)),
                        "arch": "unknown",
                        "event_count": 0,
                        "apis": [],
                        "pids": [],
                        "first_ts_ns": None,
                        "last_ts_ns": None,
                        "events": [],
                    },
                )
                rec["event_count"] += 1
                rec["events"].append(ev)
                api = ev.get("api")
                if api and api not in rec["apis"]:
                    rec["apis"].append(api)
                pid = ev.get("pid")
                if pid is not None and pid not in rec["pids"]:
                    rec["pids"].append(int(pid))
                ts = ev.get("ts_ns")
                if ts is not None:
                    ts_int = int(ts)
                    if rec["first_ts_ns"] is None or ts_int < rec["first_ts_ns"]:
                        rec["first_ts_ns"] = ts_int
                    if rec["last_ts_ns"] is None or ts_int > rec["last_ts_ns"]:
                        rec["last_ts_ns"] = ts_int

        if self.captured_dir.is_dir():
            for cubin_file in sorted(self.captured_dir.glob("*.cubin")):
                sha = cubin_file.stem.lower()
                raw = cubin_file.read_bytes()
                arch = detect_cubin_arch(raw)
                rec = records.setdefault(
                    sha,
                    {
                        "sha256": sha,
                        "path": str(cubin_file),
                        "exists": True,
                        "size": len(raw),
                        "arch": arch,
                        "event_count": 0,
                        "apis": [],
                        "pids": [],
                        "first_ts_ns": None,
                        "last_ts_ns": None,
                        "events": [],
                    },
                )
                rec["path"] = str(cubin_file)
                rec["exists"] = True
                rec["size"] = len(raw)
                rec["arch"] = arch

        return [records[k] for k in sorted(records.keys())]

    def list_applied_events(self) -> list[dict[str, Any]]:
        """Read ``applied_events.jsonl`` written by ``libsasskit_hook.so`` in ``apply`` mode."""
        if not self.applied_events_path.is_file():
            return []
        events: list[dict[str, Any]] = []
        for raw_line in self.applied_events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events
