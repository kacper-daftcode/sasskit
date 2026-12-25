"""Core audit engine, declarative TOML law loader, AuditFinding/AuditPlan/AuditReport."""

from __future__ import annotations

import os
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.backend.fatbin import extract_cubins
from sasskit.ir.model import KernelIR, parse_frozen_sass
from sasskit.ir.windows import extract_loop_windows

SEVERITY_ORDER = ("critical", "high", "medium", "low", "info")
SEVERITY_RANK = {sev: i for i, sev in enumerate(SEVERITY_ORDER)}

SM120_FAMILY = frozenset({"sm_120", "sm_120a", "sm_121a"})
SM103A_FAMILY = frozenset({"sm_103a", "sm_103", "sm_100a", "sm_100"})


def default_rules_dir() -> Path:
    """Locate the `rules/` directory across env, editable repo, wheel-bundled, and stack paths."""
    env_dir = os.environ.get("SASSKIT_RULES_DIR")
    if env_dir:
        p_env = Path(env_dir)
        if p_env.is_dir():
            return p_env

    # src/sasskit/audit/engine.py -> repo root / rules (editable / source tree)
    here = Path(__file__).resolve()
    pkg_dir = here.parent.parent  # .../sasskit
    candidates: list[Path] = []
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "rules")
    candidates.extend([
        pkg_dir / "_rules",
        pkg_dir / "rules",
        pkg_dir.parent / "share" / "sasskit" / "rules",
        Path(sys.prefix) / "share" / "sasskit" / "rules",
        Path("/b300-stack/sasskit/rules"),
        Path("/models/b300-stack/sasskit/rules"),
        Path.cwd() / "rules",
    ])
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return candidates[0] if candidates else (Path.cwd() / "rules")


def load_laws(arch: str, rules_dir: str | Path | None = None) -> dict[str, Any]:
    """Load declarative silicon-law thresholds TOML for ``arch``."""
    base = Path(rules_dir) if rules_dir is not None else default_rules_dir()
    canon = canonical_arch(arch)
    if canon in SM103A_FAMILY:
        filename = "sm103a_laws.toml"
    else:
        filename = "sm120_laws.toml"
    path = base / filename
    if not path.is_file():
        return {"meta": {"arch": canon}, "common": {}}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_profile(name: str, rules_dir: str | Path | None = None) -> dict[str, Any]:
    """Load a preset optimization profile from ``rules/profiles/<name>.toml``."""
    base = (Path(rules_dir) if rules_dir is not None else default_rules_dir()) / "profiles"
    raw = name.strip()
    if ":" in raw:
        raw = raw.split(":", 1)[0].strip()
    fname = raw if raw.endswith(".toml") else f"{raw}.toml"
    path = base / fname
    if not path.is_file():
        alt = base / fname.replace("-", "_")
        if alt.is_file():
            path = alt
        else:
            raise FileNotFoundError(f"Profile not found: {path}")
    with path.open("rb") as fh:
        return tomllib.load(fh)


@dataclass
class AuditFinding:
    """Single static silicon-law finding emitted by an audit rule."""

    rule_id: str
    severity: str
    arch: str
    kernel: str
    window: tuple[int, int] | None
    insn_indices: list[int]
    title: str
    detail: str
    estimated_impact: str
    recommended_pass: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "arch": self.arch,
            "kernel": self.kernel,
            "window": list(self.window) if self.window is not None else None,
            "insn_indices": list(self.insn_indices),
            "title": self.title,
            "detail": self.detail,
            "estimated_impact": self.estimated_impact,
            "recommended_pass": self.recommended_pass,
            "metadata": dict(self.metadata),
        }


@dataclass
class AuditPlan:
    """Actionable optimization plan derived from a kernel's audit findings and hot loops."""

    kernel: str
    arch: str
    target_windows: list[tuple[int, int]] = field(default_factory=list)
    recommended_passes: list[str] = field(default_factory=list)
    recommended_configs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "arch": self.arch,
            "target_windows": [list(w) for w in self.target_windows],
            "recommended_passes": list(self.recommended_passes),
            "recommended_configs": list(self.recommended_configs),
        }


@dataclass
class AuditReport:
    """Complete static audit output across one or more kernels."""

    source: str
    arch: str
    kernels_audited: list[str]
    findings: list[AuditFinding]
    plans: dict[str, AuditPlan]
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.summary:
            self.summary = self._compute_summary()

    def _compute_summary(self) -> dict[str, Any]:
        by_sev = Counter(f.severity for f in self.findings)
        by_rule = Counter(f.rule_id for f in self.findings)
        return {
            "kernels_count": len(self.kernels_audited),
            "total_findings": len(self.findings),
            "by_severity": {s: by_sev.get(s, 0) for s in SEVERITY_ORDER if by_sev.get(s, 0) > 0},
            "by_rule": dict(sorted(by_rule.items())),
        }

    def has_severity_at_least(self, min_severity: str) -> bool:
        cutoff = SEVERITY_RANK.get(min_severity.lower(), 0)
        return any(SEVERITY_RANK.get(f.severity, 99) <= cutoff for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "sasskit-audit-1",
            "source": self.source,
            "arch": self.arch,
            "kernels_audited": list(self.kernels_audited),
            "summary": dict(self.summary),
            "findings": [f.to_dict() for f in self.findings],
            "plans": {k: p.to_dict() for k, p in self.plans.items()},
        }


@dataclass
class AuditContext:
    """Per-kernel inputs passed to every audit rule."""

    kernel: KernelIR
    arch: str
    laws: dict[str, Any]
    ra_report: dict[str, Any] | None = None
    prof_report: dict[str, Any] | None = None
    dep_table: dict[str, Any] | None = None
    reg_liveness: dict[str, Any] | None = None


class AuditEngine:
    """Orchestrates all 56 Blackwell silicon-law rules (RD1-RD13) and builds per-kernel `AuditPlan`s."""

    def __init__(
        self,
        *,
        bridge: CubitBridge | None = None,
        rules_dir: str | Path | None = None,
        enabled_rules: set[str] | None = None,
        disabled_rules: set[str] | None = None,
    ) -> None:
        self.bridge = bridge or CubitBridge()
        self.rules_dir = Path(rules_dir) if rules_dir is not None else default_rules_dir()
        self.enabled_rules = {r.upper() for r in enabled_rules} if enabled_rules else None
        self.disabled_rules = {r.upper() for r in disabled_rules} if disabled_rules else set()

    def _rule_active(self, rule_id: str) -> bool:
        rid = rule_id.upper()
        if rid in self.disabled_rules:
            return False
        if self.enabled_rules is not None and rid not in self.enabled_rules:
            return False
        return True

    def _build_plan(self, kernel: KernelIR, arch: str, findings: list[AuditFinding]) -> AuditPlan:
        # Collect hot loop windows + any finding-specific windows
        loop_wins = [(w.start, w.end) for w in extract_loop_windows(kernel, policy="merged")]
        windows: list[tuple[int, int]] = list(loop_wins)
        for f in findings:
            if f.window is not None and f.window not in windows:
                windows.append(f.window)
        windows.sort()

        passes: list[str] = []
        for f in findings:
            if f.recommended_pass and f.recommended_pass not in passes:
                passes.append(f.recommended_pass)

        configs: list[dict[str, Any]] = []
        rule_ids = {f.rule_id for f in findings}
        if arch in SM120_FAMILY:
            if rule_ids & {"COM-003", "COM-005", "S120-001", "S120-004"}:
                configs.append({
                    "profile": "sm120_crypto_int" if "S120-001" in rule_ids else "sm120_llm_decode",
                    "CUBIT_SYNC_CLASSES": 1,
                    "CUBIT_WAIT_POLICY": 1,
                    "CUBIT_SM120_PRESET": 1,
                    "CUBIT_SB_SM120": "v5",
                    "CUBIT_SCHED2": 1,
                    "CUBIT_SCHED2_LOWER": 1,
                })
        elif arch in SM103A_FAMILY:
            if rule_ids & {"COM-003", "COM-005", "S103-001", "S103-003"}:
                configs.append({
                    "profile": "b300_attn_tcgen05",
                    "CUBIT_SYNC_CLASSES": 1,
                    "CUBIT_WAIT_POLICY": 1,
                    "CUBIT_SCHED2": 1,
                    "CUBIT_SCHED2_LAT": "sm103a",
                    "CUBIT_SCHED2_LOWER": 1,
                    "CUBIT_FLAG_RULE": 1,
                })

        return AuditPlan(
            kernel=kernel.name,
            arch=arch,
            target_windows=windows,
            recommended_passes=passes,
            recommended_configs=configs,
        )

    def audit_kernel(
        self,
        kernel_ir: KernelIR,
        *,
        arch: str | None = None,
        ra_report: dict[str, Any] | None = None,
        prof_report: dict[str, Any] | None = None,
        dep_table: dict[str, Any] | None = None,
        reg_liveness: dict[str, Any] | None = None,
    ) -> tuple[list[AuditFinding], AuditPlan]:
        """Run all applicable common + arch-specific rules on one `KernelIR`."""
        from sasskit.audit.rules_common import COMMON_RULES
        from sasskit.audit.rules_sm103a import SM103A_RULES
        from sasskit.audit.rules_sm120 import SM120_RULES

        resolved_arch = canonical_arch(arch) if arch and arch != "auto" else canonical_arch(kernel_ir.arch)
        if resolved_arch in ("auto", "unknown"):
            resolved_arch = "sm_120"

        laws = load_laws(resolved_arch, self.rules_dir)
        effective_dep = dep_table if dep_table is not None else self.bridge.load_dep_latency_table(resolved_arch)

        # Opportunistically enrich with cubit.ra_full if installed and caller didn't supply ra_report.
        # Skip on huge kernels (> 5000 insns, e.g. 25k-insn _topk_topp_kernel) where full RA takes
        # ~7s and COM-001 already falls back cleanly to fast IR GPR liveness (~0.3s).
        effective_ra = ra_report
        if (
            effective_ra is None
            and len(kernel_ir.insns) <= 5000
            and self.bridge.has_func("ra_full")
            and kernel_ir.raw_text
        ):
            try:
                _out, reps = self.bridge.ra_full(kernel_ir.raw_text, arch=resolved_arch)
                for r in reps:
                    if r.get("name") == kernel_ir.name:
                        effective_ra = r
                        break
            except Exception:
                effective_ra = None

        ctx = AuditContext(
            kernel=kernel_ir,
            arch=resolved_arch,
            laws=laws,
            ra_report=effective_ra,
            prof_report=prof_report,
            dep_table=effective_dep,
            reg_liveness=reg_liveness,
        )

        selected_rules: list[tuple[str, Any]] = list(COMMON_RULES)
        if resolved_arch in SM120_FAMILY:
            selected_rules.extend(SM120_RULES)
        elif resolved_arch in SM103A_FAMILY:
            selected_rules.extend(SM103A_RULES)

        findings: list[AuditFinding] = []
        for rule_id, rule_fn in selected_rules:
            if not self._rule_active(rule_id):
                continue
            findings.extend(rule_fn(ctx))

        # Defensive per-kernel deduplication: collapse identical (rule_id, title, insn_indices)
        # keeping highest severity, then narrowest window (innermost loop).
        deduped: dict[tuple[str, str, tuple[int, ...]], AuditFinding] = {}
        for f in findings:
            sig = (f.rule_id, f.title, tuple(f.insn_indices))
            prev = deduped.get(sig)
            if prev is None:
                deduped[sig] = f
            else:
                prev_key = (
                    SEVERITY_RANK.get(prev.severity, 99),
                    (prev.window[1] - prev.window[0]) if prev.window is not None else 10**9,
                )
                cur_key = (
                    SEVERITY_RANK.get(f.severity, 99),
                    (f.window[1] - f.window[0]) if f.window is not None else 10**9,
                )
                if cur_key < prev_key:
                    deduped[sig] = f
        findings = list(deduped.values())

        findings.sort(
            key=lambda f: (
                SEVERITY_RANK.get(f.severity, 99),
                f.rule_id,
                f.insn_indices[0] if f.insn_indices else -1,
            )
        )
        plan = self._build_plan(kernel_ir, resolved_arch, findings)
        return findings, plan

    def audit_sass(
        self,
        sass_text: str,
        *,
        arch: str = "auto",
        source: str = "<sass>",
        kernel: str | None = None,
        ra_reports: dict[str, dict[str, Any]] | None = None,
        prof_reports: dict[str, dict[str, Any]] | None = None,
    ) -> AuditReport:
        """Audit one or more kernels directly from frozen SASS text."""
        resolved_arch = canonical_arch(arch)
        cfg_reports = None
        if self.bridge.has_func("cfg_analyze"):
            try:
                cfg_reports = self.bridge.cfg_analyze(
                    sass_text,
                    arch=None if resolved_arch in ("auto", "unknown") else resolved_arch,
                )
            except Exception:
                cfg_reports = None

        kernels = parse_frozen_sass(sass_text, arch=resolved_arch, cfg_reports=cfg_reports)
        if kernel:
            kernels = [k for k in kernels if k.name == kernel or kernel in k.name]

        all_findings: list[AuditFinding] = []
        plans: dict[str, AuditPlan] = {}
        audited_names: list[str] = []
        final_arch = resolved_arch

        for k in kernels:
            k_arch = resolved_arch if resolved_arch not in ("auto", "unknown") else k.arch
            if final_arch in ("auto", "unknown") and k_arch not in ("auto", "unknown"):
                final_arch = k_arch
            findings, plan = self.audit_kernel(
                k,
                arch=k_arch,
                ra_report=(ra_reports or {}).get(k.name),
                prof_report=(prof_reports or {}).get(k.name),
            )
            audited_names.append(k.name)
            all_findings.extend(findings)
            plans[k.name] = plan

        if final_arch in ("auto", "unknown"):
            final_arch = "sm_120"

        return AuditReport(
            source=source,
            arch=final_arch,
            kernels_audited=audited_names,
            findings=all_findings,
            plans=plans,
        )

    def audit_file(
        self,
        path: str | Path,
        *,
        arch: str = "auto",
        kernel: str | None = None,
    ) -> AuditReport:
        """Audit a `.sass`, `.frozen.sass`, `.cubin`, `.o`, `.so`, `.whl`, or `.nvlop` file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Audit input not found: {p}")

        suffixes = "".join(p.suffixes).lower()
        if suffixes.endswith((".sass", ".cuasm", ".txt")):
            return self.audit_sass(
                p.read_text(encoding="utf-8"),
                arch=arch,
                source=str(p),
                kernel=kernel,
            )

        extracted = extract_cubins(p)
        if not extracted:
            return AuditReport(
                source=str(p),
                arch=canonical_arch(arch) if arch != "auto" else "unknown",
                kernels_audited=[],
                findings=[],
                plans={},
            )

        requested_arch = canonical_arch(arch)
        if requested_arch not in ("auto", "unknown") and len(extracted) > 1:
            matching = [
                c for c in extracted if canonical_arch(c.arch) in (requested_arch, "unknown")
            ]
            if matching:
                extracted = matching

        all_findings: list[AuditFinding] = []
        plans: dict[str, AuditPlan] = {}
        audited_names: list[str] = []
        arches_seen: list[str] = []

        for item in extracted:
            item_arch = requested_arch if requested_arch not in ("auto", "unknown") else canonical_arch(item.arch)
            if item_arch not in ("auto", "unknown"):
                arches_seen.append(item_arch)

            if item.kind == "nvlop":
                sass_text = self._decode_nvlop_to_frozen_sass(item.data, item.member_name, item_arch, item.manifest)
                sub = self.audit_sass(
                    sass_text,
                    arch=item_arch,
                    source=f"{p}::{item.member_name}",
                    kernel=kernel,
                )
            else:
                kmap = self.bridge.disassemble_frozen(
                    item.data,
                    kernel=kernel,
                    arch=item_arch,
                )
                combined_sass = "\n\n".join(kmap.values())
                sub = self.audit_sass(
                    combined_sass,
                    arch=item_arch,
                    source=f"{p}::{item.member_name}",
                    kernel=kernel,
                )

            audited_names.extend(sub.kernels_audited)
            all_findings.extend(sub.findings)
            for kname, plan in sub.plans.items():
                key = kname if kname not in plans else f"{kname}@{item_arch}"
                plans[key] = plan

        final_arch = (
            canonical_arch(arch)
            if arch != "auto"
            else (arches_seen[0] if arches_seen else "unknown")
        )
        return AuditReport(
            source=str(p),
            arch=final_arch,
            kernels_audited=audited_names,
            findings=all_findings,
            plans=plans,
        )

    def _decode_nvlop_to_frozen_sass(
        self,
        raw_sass: bytes,
        name: str,
        arch: str,
        manifest: dict[str, Any] | None,
    ) -> str:
        """Decode raw 128-bit instruction words from an `.nvlop` tasklet via `cubit.decode`."""
        import struct

        entry_name = str(manifest["name"]) if (manifest and manifest.get("name")) else name
        lines = [f".entry {entry_name}"]
        if manifest and manifest.get("max_regs"):
            lines.append(f"    .regcount {int(manifest['max_regs'])}")
        offset = 0
        while offset + 16 <= len(raw_sass):
            lo, hi = struct.unpack_from("<QQ", raw_sass, offset)
            info = self.bridge.decode(lo, hi, addr=offset, arch=arch)
            sched = info.get("scheduling", {})
            from sasskit.ir.model import ControlWord

            wb = sched.get("write_bar")
            rb = sched.get("read_bar")
            cw = ControlWord(
                wait_mask=int(sched.get("wait_mask", 0)),
                read_bar=None if (rb is None or int(rb) >= 6) else int(rb),
                write_bar=None if (wb is None or int(wb) >= 6) else int(wb),
                yield_flag=bool(sched.get("yield_flag", False)),
                stall=int(sched.get("stall", 1)),
            )
            text_op = str(info.get("opcode", "NOP"))
            if self.bridge.has_func("to_sass"):
                try:
                    text_op = str(self.bridge._mod.to_sass(lo, hi, addr=offset))
                except Exception:
                    pass
            lines.append(f"    {cw.format()} {text_op} ;")
            offset += 16
        lines.append(".endentry")
        return "\n".join(lines) + "\n"
