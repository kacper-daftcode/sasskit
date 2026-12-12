"""Composite polite co-execution pass for NVL-os Zone B / P2 alongside Zone A P0.

Minimizes L2/HBM cache pollution and register-file dynamic power for co-resident
Zone B workloads so Zone A P0 tail latency (``p99 ITL``) stays protected:

- **SM120 / SM121a:** composes ``l2-policy:evict-first`` + streaming ``STG.E``
  RFO-bypass cache hint (``.CS`` / ``.NA`` / ``.EF``, verified via ``cubit.encode``)
  + ``reuse-inject``.
- **SM103a / SM100a:** composes streaming ``STG.E`` RFO-bypass cache hint
  (``.CS`` / ``.NA`` / ``.EF``, verified via ``cubit.encode``) + ``b300-ffma2-ur``
  + ``reuse-inject``.
"""

from __future__ import annotations

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import KernelIR, SassInsn, parse_frozen_sass
from sasskit.rewrite.b300_ffma2_ur import B300Ffma2UrPass
from sasskit.rewrite.l2_policy import L2PolicyPass
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_body,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    try_encode,
)
from sasskit.rewrite.reuse_inject import ReuseInjectPass

_SM120_ARCHS = frozenset({"sm_120", "sm_121a"})
_SM103A_ARCHS = frozenset({"sm_103a", "sm_100a"})
_STG_SKIP_MODS = frozenset({"CS", "NA", "EF", "LU", "WT", "STRONG", "MMIO", "CONSTANT"})


def _choose_stg_streaming_opcode(
    ins: SassInsn,
    arch: str,
    bridge: CubitBridge | None,
) -> tuple[str, str] | None:
    """Pick the best encodable RFO-bypass / non-allocating streaming modifier for ``STG.E``."""
    if ins.base_op.upper() != "STG" or not ins.has_modifier("E"):
        return None
    if any(ins.has_modifier(m) for m in _STG_SKIP_MODS):
        return None

    mods = list(ins.modifiers)
    mods_up = [m.upper() for m in mods]
    e_pos = mods_up.index("E")

    # Try .CS (cache-streaming), then .NA (no-allocate RFO bypass), then .EF (evict-first)
    # in both canonical positions (after .E, and at end), selecting the first cubit.encode accepts!
    for hint in ("CS", "NA", "EF"):
        orderings = [
            mods[: e_pos + 1] + [hint] + mods[e_pos + 1 :],
            mods + [hint],
        ]
        for cand_mods in orderings:
            cand_op = f"{ins.base_op}.{'.'.join(cand_mods)}"
            cand_body = format_insn_body(ins.guard, cand_op, ins.operands)
            if try_encode(bridge, cand_body, arch):
                return cand_op, hint

    return None


def _analyze_streaming_stg(kernel: KernelIR, bridge: CubitBridge | None) -> list[Site]:
    sites: list[Site] = []
    for ins in kernel.insns:
        chosen = _choose_stg_streaming_opcode(ins, kernel.arch, bridge)
        if chosen is None:
            continue
        new_op, hint = chosen
        sites.append(
            Site(
                insn_idx=ins.idx,
                end_idx=ins.idx + 1,
                detail=f"Rewrite streaming store {ins.opcode_full} -> {new_op} (RFO bypass .{hint}).",
                metadata={"subpass": "stg-streaming", "new_opcode": new_op, "hint": hint},
            )
        )
    return sites


def _apply_streaming_stg(kernel: KernelIR, sites: list[Site]) -> tuple[str, int]:
    if not sites:
        return kernel.raw_text, 0
    lines = kernel.raw_text.splitlines()
    insn_lines = locate_insn_lines(kernel.raw_text)
    replacements: dict[int, list[str]] = {}
    for s in sites:
        ins = kernel.insns[s.insn_idx]
        new_op = str(s.metadata["new_opcode"])
        indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
        replacements[s.insn_idx] = [
            format_insn_line(
                ins.ctrl,
                ins.guard,
                new_op,
                ins.operands,
                indent=indent,
                inline_label=inline_lbl,
            )
        ]
    return rewrite_insn_lines(kernel.raw_text, replacements), len(replacements)


class CoexecPolitePass:
    """Composite Zone B / P2 polite co-execution pass for SM120 and SM103a."""

    name: str = "coexec-polite"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def _reparse(self, sass_text: str, arch: str, kernel_name: str) -> KernelIR:
        cfg_reports = None
        if self.bridge is not None and self.bridge.has_func("cfg_analyze"):
            try:
                cfg_reports = self.bridge.cfg_analyze(sass_text, arch=arch)
            except Exception:
                cfg_reports = None
        kernels = parse_frozen_sass(sass_text, arch=arch, cfg_reports=cfg_reports)
        for k in kernels:
            if k.name == kernel_name:
                return k
        return kernels[0]

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        arch = canonical_arch(kernel.arch)
        sites: list[Site] = []

        if arch in _SM120_ARCHS:
            for s in L2PolicyPass(mode="evict-first", bridge=self.bridge).analyze(kernel, plan):
                s.metadata["subpass"] = "l2-policy:evict-first"
                sites.append(s)
            sites.extend(_analyze_streaming_stg(kernel, self.bridge))
            for s in ReuseInjectPass(bridge=self.bridge).analyze(kernel, plan):
                s.metadata["subpass"] = "reuse-inject"
                sites.append(s)
        elif arch in _SM103A_ARCHS:
            sites.extend(_analyze_streaming_stg(kernel, self.bridge))
            for s in B300Ffma2UrPass(bridge=self.bridge).analyze(kernel, plan):
                s.metadata["subpass"] = "b300-ffma2-ur"
                sites.append(s)
            for s in ReuseInjectPass(bridge=self.bridge).analyze(kernel, plan):
                s.metadata["subpass"] = "reuse-inject"
                sites.append(s)

        return sites

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No coexec-polite sites found.",
            )

        arch = canonical_arch(kernel.arch)
        cur_sass = kernel.raw_text
        total_applied = 0
        sub_summaries: list[str] = []

        # Step 1: Arch-specific L2 / RF primary rewrite
        if arch in _SM120_ARCHS:
            k1 = self._reparse(cur_sass, arch, kernel.name)
            p_l2 = L2PolicyPass(mode="evict-first", bridge=self.bridge)
            l2_sites = p_l2.analyze(k1)
            if l2_sites:
                r_l2 = p_l2.apply(k1, l2_sites)
                if r_l2.applied:
                    cur_sass = r_l2.sass_text
                    total_applied += r_l2.sites_applied
                    sub_summaries.append(f"l2-evict-first={r_l2.sites_applied}")

        # Step 2: Streaming STG.E -> RFO bypass (.CS/.NA/.EF)
        k_stg = self._reparse(cur_sass, arch, kernel.name)
        stg_sites = _analyze_streaming_stg(k_stg, self.bridge)
        if stg_sites:
            cur_sass, n_stg = _apply_streaming_stg(k_stg, stg_sites)
            total_applied += n_stg
            hints = sorted({str(s.metadata["hint"]) for s in stg_sites})
            sub_summaries.append(f"stg-rfo-bypass({','.join(hints)})={n_stg}")

        # Step 3: B300 FFMA2 UR hoisting on SM103a/SM100a
        if arch in _SM103A_ARCHS:
            k_ff = self._reparse(cur_sass, arch, kernel.name)
            p_ff = B300Ffma2UrPass(bridge=self.bridge)
            ff_sites = p_ff.analyze(k_ff)
            if ff_sites:
                r_ff = p_ff.apply(k_ff, ff_sites)
                if r_ff.applied:
                    cur_sass = r_ff.sass_text
                    total_applied += r_ff.sites_applied
                    sub_summaries.append(f"b300-ffma2-ur={r_ff.sites_applied}")

        # Step 4: Legal .reuse + Y=1 injection (both SM120 and SM103a)
        k_re = self._reparse(cur_sass, arch, kernel.name)
        p_re = ReuseInjectPass(bridge=self.bridge)
        re_sites = p_re.analyze(k_re)
        if re_sites:
            r_re = p_re.apply(k_re, re_sites)
            if r_re.applied:
                cur_sass = r_re.sass_text
                total_applied += r_re.sites_applied
                sub_summaries.append(f"reuse-inject={r_re.sites_applied}")

        if total_applied == 0 or cur_sass == kernel.raw_text:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No coexec-polite modifications materialized.",
            )

        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=total_applied,
            sass_text=cur_sass,
            detail=f"coexec-polite ({arch}): " + ", ".join(sub_summaries) + ".",
        )
