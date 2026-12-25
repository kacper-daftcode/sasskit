"""Single adapter wrapping the `cubit` PyO3 v2 API with clean offline fallbacks.

Contract (PyO3 v2):
- ``select_table(arch)`` / ``current_table() -> str``
- ``cubin_arch(cubin_bytes) -> str``
- ``disassemble_frozen(cubin_bytes, kernel=None, allow_arch_mismatch=False) -> dict[str, str]``
- ``asm_template(sass_text, template_bytes, config=None, kernel=None,
                 allow_regcount_change=False, allow_stale_metadata=False,
                 driver_abi=13) -> tuple[bytes, dict]``
- ``asm_standalone(sass_text, config=None, driver_abi=13) -> tuple[bytes, dict]``
- ``legality_report(sass_text, config=None, flow=True, dep_table=None) -> list[dict]``
- ``legality_diff(seed_report, cand_report) -> dict``
- ``cfg_analyze(sass_text) -> list[dict]``
- Legacy / existing PyO3 functions: ``encode``, ``decode``, ``prof_cubin``, ``ra_full``,
  ``sched_run``, ``sched_apply``, ``stallfix_run``, ``reg_liveness``, ``pred_liveness``, ``render``.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from sasskit.backend.fatbin import detect_cubin_arch

_V2_REQUIRED_FUNCS = (
    "cubin_arch",
    "disassemble_frozen",
    "asm_template",
    "asm_standalone",
    "legality_report",
    "legality_diff",
    "cfg_analyze",
)


class CubitUnavailableError(RuntimeError):
    """Raised when an operation requires the `cubit` PyO3 backend and it is not installed."""


def canonical_arch(arch: str | None) -> str:
    """Normalize architecture strings to canonical ``sm_XXX[a]`` form."""
    if not arch:
        return "unknown"
    raw = arch.strip().lower().replace("-", "_")
    if raw in ("auto", "unknown"):
        return raw
    bare = raw.removeprefix("sm_").removeprefix("sm")
    if bare in ("120", "120a"):
        return "sm_120"
    if bare in ("103", "103a"):
        return "sm_103a"
    if bare in ("100", "100a"):
        return "sm_100a"
    if bare in ("121", "121a"):
        return "sm_121a"
    if bare in ("107", "107a"):
        return "sm_107"
    if bare.endswith("a") and bare[:-1].isdigit():
        return f"sm_{bare}"
    if bare.isdigit():
        return f"sm_{bare}"
    return raw


def table_spec_for_arch(arch: str) -> str:
    """Convert canonical arch name (``sm_120``) to cubit table spec (``sm120``)."""
    canon = canonical_arch(arch)
    if canon.startswith("sm_"):
        return "sm" + canon[3:]
    return canon


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_exec_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _candidate_table_dirs(
    module: Any | None = None,
    *,
    cli_bin: str | Path | None = None,
) -> list[Path]:
    """Locate candidate directories containing ISA, ``dep_latency_*.json``, and ``cost_*.json`` tables."""
    dirs: list[Path] = []
    env_dir = os.environ.get("CUBIT_TABLES_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    if module is not None and getattr(module, "__file__", None):
        mod_path = Path(module.__file__).resolve()
        for parent in (mod_path.parent, mod_path.parent.parent, mod_path.parent.parent.parent):
            cand = parent / "tables"
            if cand not in dirs:
                dirs.append(cand)
    bin_candidates: list[str | Path] = []
    if cli_bin is not None:
        bin_candidates.append(cli_bin)
    on_path = shutil.which("cubit")
    if on_path and str(on_path) != str(cli_bin):
        bin_candidates.append(on_path)
    for cubit_bin in bin_candidates:
        try:
            cur = Path(cubit_bin).resolve().parent
            # Walk up to 4 parent dirs so cubit/target/release/cubit finds cubit/tables/ from any cwd
            for _ in range(4):
                for cand in (cur / "tables", cur / "cubit" / "tables"):
                    if cand not in dirs:
                        dirs.append(cand)
                if cur.parent == cur:
                    break
                cur = cur.parent
        except OSError:
            pass
    # Standard sibling workspace and b300-stack layouts
    repo_root = Path(__file__).resolve().parents[3]
    for cand in (
        Path("/workspace/cubit/tables"),
        repo_root.parent / "cubit" / "tables",
        Path("/b300-stack/cubit/tables"),
        Path("/models/b300-stack/cubit/tables"),
        Path("/root/workspace/cubit/tables"),
    ):
        if cand not in dirs:
            dirs.append(cand)
    return dirs


def _resolve_table_path(
    arch: str,
    *,
    module: Any | None = None,
    cli_bin: str | Path | None = None,
) -> Path | None:
    """Resolve an ISA table file (``<spec>.json`` or ``<spec>.json.gz``) for ``arch``."""
    spec = table_spec_for_arch(arch)
    if spec in ("auto", "unknown", ""):
        specs = ["sm120"]
    else:
        specs = [spec]
        if spec == "sm121a":
            specs.append("sm120")
        elif spec == "sm100a":
            specs.append("sm103a")
        elif spec == "sm103a":
            specs.append("sm100a")

    for directory in _candidate_table_dirs(module, cli_bin=cli_bin):
        if not _safe_is_dir(directory):
            continue
        for sp in specs:
            for suffix in (".json", ".json.gz"):
                cand = directory / f"{sp}{suffix}"
                if _safe_is_file(cand):
                    return cand

    env_table = os.environ.get("CUBIT_TABLE")
    if env_table:
        env_path = Path(env_table)
        if _safe_is_file(env_path):
            return env_path
    return None


class CubitBridge:
    """Adapter around the `cubit` PyO3 extension with auto table selection and offline fallbacks."""

    def __init__(
        self,
        module: Any | None = None,
        *,
        allow_cli_fallback: bool = True,
    ) -> None:
        self._explicit_module = module is not None
        self._mod: Any | None = module
        self._allow_cli_fallback = allow_cli_fallback
        self._active_arch: str | None = None
        self._json_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
        if module is None:
            self._try_import()

    def _try_import(self) -> Any | None:
        if self._explicit_module:
            return self._mod
        if self._mod is not None:
            return self._mod
        try:
            self._mod = importlib.import_module("cubit")
        except ImportError:
            self._mod = None
        return self._mod

    def refresh(self) -> bool:
        """Re-attempt importing `cubit` (useful if installed dynamically)."""
        if self._explicit_module:
            return self._mod is not None
        self._mod = None
        return self._try_import() is not None

    @property
    def available(self) -> bool:
        """True if the `cubit` PyO3 module is loaded."""
        return self._try_import() is not None

    @property
    def has_v2_api(self) -> bool:
        """True if all `cubit` PyO3 v2 functions are present."""
        mod = self._try_import()
        return mod is not None and all(hasattr(mod, fn) for fn in _V2_REQUIRED_FUNCS)

    def has_func(self, name: str) -> bool:
        """Check whether a specific function exists on the loaded `cubit` module."""
        mod = self._try_import()
        return mod is not None and hasattr(mod, name)

    def _require(self, fn_name: str) -> Any:
        mod = self._try_import()
        if mod is None:
            raise CubitUnavailableError(
                f"Operation `{fn_name}` requires the `cubit` PyO3 module, which is not installed."
            )
        fn = getattr(mod, fn_name, None)
        if fn is None:
            raise CubitUnavailableError(
                f"Installed `cubit` module does not expose v2 function `{fn_name}`."
            )
        return fn

    def _find_cli_binary(self) -> str | None:
        if not self._allow_cli_fallback:
            return None
        on_path = shutil.which("cubit")
        if on_path:
            return on_path
        repo_root = Path(__file__).resolve().parents[3]
        for cand in (
            Path("/workspace/cubit/target/release/cubit"),
            repo_root.parent / "cubit" / "target" / "release" / "cubit",
            Path("/root/workspace/cubit/target/release/cubit"),
        ):
            if _safe_is_exec_file(cand):
                return str(cand)
        return None

    def select_table(self, arch: str) -> Any:
        """Select the active ISA table in `cubit` for ``arch`` (no-op if already active)."""
        canon = canonical_arch(arch)
        if canon in ("auto", "unknown"):
            return None
        if self._active_arch == canon and self.available:
            return None
        fn = self._require("select_table")
        spec = table_spec_for_arch(canon)
        try:
            res = fn(spec)
        except Exception:
            # Retry with canonical form in case a v2 build expects underscore form
            if spec != canon:
                res = fn(canon)
            else:
                raise
        self._active_arch = canon
        return res

    def current_table(self) -> str | None:
        """Return currently selected `cubit` table name, or None if unavailable."""
        if not self.has_func("current_table"):
            return self._active_arch
        return str(self._mod.current_table())

    def cubin_arch(self, cubin_bytes: bytes) -> str:
        """Detect canonical SM architecture of ``cubin_bytes``."""
        if self.has_func("cubin_arch"):
            return canonical_arch(str(self._mod.cubin_arch(cubin_bytes)))
        return detect_cubin_arch(cubin_bytes)

    def _auto_select_for_arch(self, arch: str | None) -> None:
        if arch and self.has_func("select_table"):
            canon = canonical_arch(arch)
            if canon not in ("auto", "unknown"):
                self.select_table(canon)

    def disassemble_frozen(
        self,
        cubin_bytes: bytes,
        *,
        kernel: str | None = None,
        allow_arch_mismatch: bool = False,
        arch: str | None = None,
    ) -> dict[str, str]:
        """Disassemble a cubin in memory to ``{kernel_name: frozen_sass_text}``."""
        target_arch = canonical_arch(arch) if arch and arch != "auto" else self.cubin_arch(cubin_bytes)
        if self.has_func("disassemble_frozen"):
            self._auto_select_for_arch(target_arch)
            return dict(
                self._mod.disassemble_frozen(
                    cubin_bytes,
                    kernel=kernel,
                    allow_arch_mismatch=allow_arch_mismatch,
                )
            )

        # Optional CLI fallback when PyO3 v2 isn't built yet
        cli = self._find_cli_binary()
        if cli is not None:
            return self._cli_disassemble_frozen(
                cli, cubin_bytes, target_arch, kernel=kernel, allow_arch_mismatch=allow_arch_mismatch
            )

        raise CubitUnavailableError(
            "Cannot disassemble binary cubin: `cubit` PyO3 v2 (`disassemble_frozen`) is not installed "
            "and no `cubit` CLI binary was found."
        )

    def _resolve_table_path(
        self,
        arch: str,
        *,
        cli_bin: str | Path | None = None,
    ) -> Path | None:
        """Resolve an ISA table file (``<arch>.json`` or ``<arch>.json.gz``) for CLI invocations."""
        return _resolve_table_path(arch, module=self._mod, cli_bin=cli_bin)

    def _cli_disassemble_frozen(
        self,
        cli_bin: str,
        cubin_bytes: bytes,
        arch: str,
        *,
        kernel: str | None,
        allow_arch_mismatch: bool,
    ) -> dict[str, str]:
        from sasskit.ir.model import split_sass_kernels

        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tmp:
            tmp.write(cubin_bytes)
            tmp_path = tmp.name
        try:
            cmd = [cli_bin, "disassemble", "--frozen"]
            table_path = self._resolve_table_path(arch, cli_bin=cli_bin)
            if table_path is not None:
                cmd.extend(["-t", str(table_path)])
            cmd.append(tmp_path)
            if kernel:
                cmd.extend(["-k", kernel])
            if allow_arch_mismatch:
                cmd.append("--allow-arch-mismatch")
            env = dict(os.environ)
            if table_path is not None:
                env.pop("CUBIT_TABLE", None)
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"`cubit disassemble --frozen` failed (rc={proc.returncode}): {proc.stderr.strip()}"
                )
            return split_sass_kernels(proc.stdout)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def asm_template(
        self,
        sass_text: str,
        template_bytes: bytes,
        *,
        config: dict[str, Any] | None = None,
        kernel: str | None = None,
        allow_regcount_change: bool = False,
        allow_stale_metadata: bool = False,
        relocate_metadata: bool = False,
        driver_abi: int = 13,
        arch: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Assemble frozen/editable SASS into a template cubin in memory."""
        target_arch = canonical_arch(arch) if arch and arch != "auto" else self.cubin_arch(template_bytes)
        self._auto_select_for_arch(target_arch)
        fn = self._require("asm_template")
        try:
            out_bytes, report = fn(
                sass_text,
                template_bytes,
                config=config,
                kernel=kernel,
                allow_regcount_change=allow_regcount_change,
                allow_stale_metadata=allow_stale_metadata,
                driver_abi=driver_abi,
                relocate_metadata=relocate_metadata,
            )
        except TypeError:
            out_bytes, report = fn(
                sass_text,
                template_bytes,
                config=config,
                kernel=kernel,
                allow_regcount_change=allow_regcount_change,
                allow_stale_metadata=allow_stale_metadata,
                driver_abi=driver_abi,
            )
        return bytes(out_bytes), dict(report)

    def asm_standalone(
        self,
        sass_text: str,
        *,
        config: dict[str, Any] | None = None,
        driver_abi: int = 13,
        arch: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Assemble standalone SASS into a fresh cubin in memory."""
        self._auto_select_for_arch(arch)
        fn = self._require("asm_standalone")
        out_bytes, report = fn(sass_text, config=config, driver_abi=driver_abi)
        return bytes(out_bytes), dict(report)

    def legality_report(
        self,
        sass_text: str,
        *,
        config: dict[str, Any] | None = None,
        flow: bool = True,
        dep_table: str | None = None,
        arch: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run cubit's formal legality verifier (VERIFY + VERIFY_FLOW + DEP_VERIFY)."""
        self._auto_select_for_arch(arch)
        effective_dep = dep_table
        if effective_dep is None:
            resolved_arch = (
                canonical_arch(arch)
                if arch and canonical_arch(arch) not in ("auto", "unknown")
                else canonical_arch(self.current_table())
            )
            if resolved_arch not in ("auto", "unknown"):
                found = self.find_table_file("dep_latency", resolved_arch)
                if found is not None:
                    effective_dep = str(found)
        fn = self._require("legality_report")
        return list(fn(sass_text, config=config, flow=flow, dep_table=effective_dep))

    def legality_diff(
        self,
        seed_report: dict[str, Any],
        cand_report: dict[str, Any],
    ) -> dict[str, Any]:
        """Compare seed vs candidate legality reports (returns dict with ``"ok": bool``)."""
        fn = self._require("legality_diff")
        return dict(fn(seed_report, cand_report))

    def cfg_analyze(
        self,
        sass_text: str,
        *,
        arch: str | None = None,
    ) -> list[dict[str, Any]]:
        """Analyze CFG and natural loops via `cubit.cfg_analyze`, falling back to pure Python."""
        if self.has_func("cfg_analyze"):
            self._auto_select_for_arch(arch)
            return list(self._mod.cfg_analyze(sass_text))
        from sasskit.ir.model import analyze_cfg_text_python

        return analyze_cfg_text_python(sass_text)

    # --- Existing PyO3 functions ---

    def encode(self, sass: str, addr: int = 0, *, arch: str | None = None) -> tuple[int, int]:
        self._auto_select_for_arch(arch)
        lo, hi = self._require("encode")(sass, addr=addr)
        return int(lo), int(hi)

    def decode(self, lo: int, hi: int, addr: int = 0, *, arch: str | None = None) -> dict[str, Any]:
        self._auto_select_for_arch(arch)
        return dict(self._require("decode")(lo, hi, addr=addr))

    def prof_cubin(
        self,
        cubin_path: str | Path,
        cost_path: str | Path | None = None,
        *,
        arch: str | None = None,
    ) -> list[dict[str, Any]]:
        if arch:
            self._auto_select_for_arch(arch)
        if cost_path is None:
            resolved_arch = arch or "sm_120"
            found = self.find_table_file("cost", resolved_arch)
            if found is None:
                raise FileNotFoundError(f"Could not locate cost_{table_spec_for_arch(resolved_arch)}.json")
            cost_path = found
        return list(self._require("prof_cubin")(str(cubin_path), str(cost_path)))

    def ra_full(
        self,
        sass_text: str,
        *,
        arch: str | None = None,
        target: str | None = None,
        no_share: bool = False,
        allow_uninit_entry: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        self._auto_select_for_arch(arch)
        fn = self._require("ra_full")
        if target is not None or no_share or allow_uninit_entry:
            try:
                out_text, reports = fn(
                    sass_text,
                    target=target,
                    no_share=no_share,
                    allow_uninit_entry=allow_uninit_entry,
                )
            except TypeError:
                out_text, reports = fn(sass_text, target=target, no_share=no_share)
        else:
            out_text, reports = fn(sass_text)
        return str(out_text), list(reports)

    def sched_run(
        self,
        sass_text: str,
        mode: str = "identity",
        *,
        arch: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        self._auto_select_for_arch(arch)
        out_text, reports = self._require("sched_run")(sass_text, mode=mode)
        return str(out_text), list(reports)

    def sched_apply(
        self,
        sass_text: str,
        plan_json: str,
        cost_json: str,
        *,
        arch: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        self._auto_select_for_arch(arch)
        out_text, reports = self._require("sched_apply")(sass_text, plan_json, cost_json)
        return str(out_text), list(reports)

    def stallfix_run(
        self,
        sass_text: str,
        plan_json: str,
        rules_json: str,
        *,
        arch: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        self._auto_select_for_arch(arch)
        out_text, reports = self._require("stallfix_run")(sass_text, plan_json, rules_json)
        return str(out_text), list(reports)

    def reg_liveness(self, sass_text: str, *, arch: str | None = None) -> list[dict[str, Any]]:
        self._auto_select_for_arch(arch)
        return list(self._require("reg_liveness")(sass_text))

    def pred_liveness(
        self,
        sass_text: str,
        mode: str = "strict",
        *,
        arch: str | None = None,
    ) -> list[dict[str, Any]]:
        self._auto_select_for_arch(arch)
        return list(self._require("pred_liveness")(sass_text, mode=mode))

    def render(self, sass_text: str) -> str:
        return str(self._require("render")(sass_text))

    # --- Data-driven table loaders (dep_latency_*.json, cost_*.json) ---

    def find_table_file(self, kind: str, arch: str) -> Path | None:
        """Locate ``<kind>_<arch>.json`` (e.g. ``dep_latency_sm103a.json``) if present."""
        spec = table_spec_for_arch(arch)
        # Family fallbacks: sm121a shares sm120 laws; sm100a shares sm103a laws
        specs = [spec]
        if spec == "sm121a":
            specs.append("sm120")
        elif spec == "sm100a":
            specs.append("sm103a")

        for directory in _candidate_table_dirs(self._mod):
            if not _safe_is_dir(directory):
                continue
            for sp in specs:
                cand = directory / f"{kind}_{sp}.json"
                if _safe_is_file(cand):
                    return cand
        return None

    def load_dep_latency_table(self, arch: str) -> dict[str, Any] | None:
        """Load and cache ``dep_latency_<arch>.json`` if available on disk."""
        key = ("dep_latency", canonical_arch(arch))
        if key not in self._json_cache:
            path = self.find_table_file("dep_latency", key[1])
            if path is not None:
                try:
                    self._json_cache[key] = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    self._json_cache[key] = None
            else:
                self._json_cache[key] = None
        return self._json_cache[key]

    def load_cost_table(self, arch: str) -> dict[str, Any] | None:
        """Load and cache ``cost_<arch>.json`` if available on disk."""
        key = ("cost", canonical_arch(arch))
        if key not in self._json_cache:
            path = self.find_table_file("cost", key[1])
            if path is not None:
                try:
                    self._json_cache[key] = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    self._json_cache[key] = None
            else:
                self._json_cache[key] = None
        return self._json_cache[key]
