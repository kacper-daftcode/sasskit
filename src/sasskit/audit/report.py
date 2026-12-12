"""Formatters for `AuditReport`: terminal table, JSON, and Markdown."""

from __future__ import annotations

import json

from sasskit.audit.engine import AuditReport

_ANSI_SEV = {
    "critical": "\033[1;31m",
    "high": "\033[31m",
    "medium": "\033[33m",
    "low": "\033[36m",
    "info": "\033[37m",
}
_ANSI_RESET = "\033[0m"


def _fmt_window(window: tuple[int, int] | None) -> str:
    if window is None:
        return "-"
    return f"[{window[0]},{window[1]})"


def format_terminal(report: AuditReport, *, color: bool = False) -> str:
    """Render a crisp fixed-width terminal summary, findings table, and AuditPlan."""
    lines: list[str] = []
    lines.append(f"sasskit audit — {report.source} (arch={report.arch})")
    lines.append(
        f"Kernels audited: {len(report.kernels_audited)}  |  "
        f"Findings: {len(report.findings)}"
    )
    by_sev = report.summary.get("by_severity", {})
    if by_sev:
        sev_str = ", ".join(f"{k}={v}" for k, v in by_sev.items())
        lines.append(f"By severity: {sev_str}")
    lines.append("")

    if not report.findings:
        lines.append("No silicon-law violations detected.")
        return "\n".join(lines) + "\n"

    headers = ("RULE", "SEV", "KERNEL", "WINDOW", "TITLE", "IMPACT", "PASS")
    rows: list[tuple[str, ...]] = []
    for f in report.findings:
        rows.append((
            f.rule_id,
            f.severity.upper(),
            f.kernel[:28],
            _fmt_window(f.window),
            f.title[:44],
            f.estimated_impact[:26],
            f.recommended_pass or "-",
        ))

    widths = [len(h) for h in headers]
    for row in rows:
        for i, col in enumerate(row):
            widths[i] = max(widths[i], len(col))

    def fmt_row(cols: tuple[str, ...], sev_raw: str | None = None) -> str:
        padded = [c.ljust(widths[i]) for i, c in enumerate(cols)]
        if color and sev_raw and sev_raw in _ANSI_SEV:
            padded[1] = f"{_ANSI_SEV[sev_raw]}{padded[1]}{_ANSI_RESET}"
        return "  ".join(padded)

    lines.append(fmt_row(headers))
    lines.append("  ".join("-" * w for w in widths))
    for f, row in zip(report.findings, rows):
        lines.append(fmt_row(row, sev_raw=f.severity))

    lines.append("")
    lines.append("Details:")
    for idx, f in enumerate(report.findings, 1):
        lines.append(f"  {idx}. [{f.rule_id}/{f.severity.upper()}] {f.kernel}: {f.detail}")

    non_empty_plans = [p for p in report.plans.values() if p.recommended_passes or p.target_windows]
    if non_empty_plans:
        lines.append("")
        lines.append("AuditPlan:")
        for p in non_empty_plans:
            wins = ", ".join(f"[{s},{e})" for s, e in p.target_windows) or "-"
            passes = ", ".join(p.recommended_passes) or "-"
            lines.append(f"  • {p.kernel} ({p.arch}): windows={wins} | passes={passes}")

    return "\n".join(lines) + "\n"


def format_json(report: AuditReport, *, indent: int = 2) -> str:
    """Serialize `AuditReport` to canonical JSON."""
    return json.dumps(report.to_dict(), indent=indent, sort_keys=False) + "\n"


def format_markdown(report: AuditReport) -> str:
    """Export `AuditReport` as a structured Markdown document."""
    lines: list[str] = []
    lines.append(f"# sasskit Audit Report — `{report.source}`")
    lines.append("")
    lines.append(f"- **Architecture:** `{report.arch}`")
    lines.append(f"- **Kernels audited:** {len(report.kernels_audited)} ({', '.join(f'`{k}`' for k in report.kernels_audited) or 'none'})")
    lines.append(f"- **Total findings:** {len(report.findings)}")
    by_sev = report.summary.get("by_severity", {})
    if by_sev:
        sev_str = ", ".join(f"{k}: **{v}**" for k, v in by_sev.items())
        lines.append(f"- **Severity breakdown:** {sev_str}")
    lines.append("")

    if not report.findings:
        lines.append("No silicon-law violations detected.")
        return "\n".join(lines) + "\n"

    lines.append("## Findings")
    lines.append("")
    lines.append("| Rule | Severity | Kernel | Window | Title | Estimated Impact | Recommended Pass |")
    lines.append("|---|---|---|---|---|---|---|")
    for f in report.findings:
        rec = f"`{f.recommended_pass}`" if f.recommended_pass else "-"
        lines.append(
            f"| `{f.rule_id}` | **{f.severity.upper()}** | `{f.kernel}` | "
            f"`{_fmt_window(f.window)}` | {f.title} | {f.estimated_impact} | {rec} |"
        )
    lines.append("")

    lines.append("## Diagnostic Details")
    lines.append("")
    for f in report.findings:
        lines.append(f"### `{f.rule_id}` — {f.title} (`{f.kernel}`)")
        lines.append("")
        lines.append(f.detail)
        if f.insn_indices:
            sample = ", ".join(str(i) for i in f.insn_indices[:16])
            more = f" (+{len(f.insn_indices) - 16} more)" if len(f.insn_indices) > 16 else ""
            lines.append(f"- **Instruction indices:** `{sample}`{more}")
        lines.append("")

    if report.plans:
        lines.append("## Audit Plan")
        lines.append("")
        for kname, plan in report.plans.items():
            wins = ", ".join(f"`[{s}, {e})`" for s, e in plan.target_windows) or "none"
            passes = ", ".join(f"`{p}`" for p in plan.recommended_passes) or "none"
            lines.append(f"- **`{kname}`** (`{plan.arch}`): windows={wins}; passes={passes}")
        lines.append("")

    return "\n".join(lines) + "\n"
