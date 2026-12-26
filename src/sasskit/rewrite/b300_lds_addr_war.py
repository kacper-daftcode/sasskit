"""RD8 P0 Universal Post-FIFO ``LDS_ADDR`` WAR Fixer Pass (``b300-lds-addr-war``).

On Blackwell (``sm_103a``, ``sm_100a``, ``sm_120``, ``sm_121a``), an ``LDS Rd, [Raddr+off]``
that does NOT attach a read barrier ``Rx`` followed by an instruction overwriting ``Raddr``
before waiting on ``Bx`` triggers an RD8 P0 post-FIFO address-register WAR corruption
(``cubit`` ``lds_addr_war`` — 320/320 corruptions behind slow MIO ops, even in vendor cuDNN
cubins such as ``sdpa_fprop_8k``).

This pass surgically attaches a completely free read barrier ``Rx`` (``0..5``) to the
offending ``LDS`` and adds ``Bx`` to the overwriter's ``wait_mask`` — with **zero instruction
insertions/deletions** and strict RD8 P0 ``wx_yield_s01`` safety (never creates a
``[Rx:Y:S01] -> [Bx]`` distance-1 barrier-arm race!).
"""

from __future__ import annotations

from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import KernelIR
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    locate_insn_lines,
    replace_insn_ctrl,
    rewrite_insn_lines,
)


def _used_barriers_in_window(kernel: KernelIR, lo: int, hi: int) -> set[int]:
    used: set[int] = set()
    for i in range(max(0, lo), min(len(kernel.insns), hi + 1)):
        c = kernel.insns[i].ctrl
        if c is None:
            continue
        if c.read_bar is not None:
            used.add(c.read_bar)
        if c.write_bar is not None:
            used.add(c.write_bar)
        for b in range(6):
            if c.wait_mask & (1 << b):
                used.add(b)
    return used


def _stall_distance(kernel: KernelIR, src_idx: int, dst_idx: int) -> int:
    total = 0
    for i in range(src_idx, dst_idx):
        c = kernel.insns[i].ctrl
        total += c.hw_stall() if c is not None else 1
    return total


class B300LdsAddrWarPass:
    """Fix RD8 P0 ``lds_addr_war`` hazards in-place using a free read barrier ``Rx -> Bx``."""

    name: str = "b300-lds-addr-war"
    supported_archs: frozenset[str] = frozenset({"sm_103a", "sm_100a", "sm_120", "sm_121a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []
        if canonical_arch(kernel.arch) not in self.supported_archs:
            return []

        pairs: list[tuple[int, int, str]] = []
        if self.bridge is not None and self.bridge.has_v2_api:
            try:
                reps = self.bridge.legality_report(kernel.raw_text, flow=True, arch=kernel.arch)
                if reps:
                    for item in reps[0].get("lds_addr_war", []):
                        lds_at = int(item["lds_at"])
                        ov_at = int(item["overwriter_at"])
                        reg = str(item.get("register", ""))
                        pairs.append((lds_at, ov_at, reg))
            except Exception:
                pairs = []

        # Fallback pure-IR basic-block detector when bridge is offline
        if not pairs:
            for blk in kernel.blocks:
                for i in range(blk.start, blk.end):
                    ins = kernel.insns[i]
                    if ins.base_op.upper() != "LDS" or ins.ctrl is None or ins.ctrl.read_bar is not None:
                        continue
                    addr_regs = set(ins.src_gprs())
                    if not addr_regs:
                        continue
                    wb = ins.ctrl.write_bar
                    for j in range(i + 1, min(blk.end, i + 12)):
                        j_ins = kernel.insns[j]
                        if wb is not None and j_ins.ctrl is not None and (j_ins.ctrl.wait_mask & (1 << wb)):
                            break
                        hit = addr_regs & set(j_ins.dst_gprs())
                        if hit:
                            pairs.append((i, j, f"R{min(hit)}"))
                            break

        sites: list[Site] = []
        claimed: set[int] = set()
        for lds_at, ov_at, reg in pairs:
            if not (0 <= lds_at < ov_at < len(kernel.insns)):
                continue
            if lds_at in claimed or ov_at in claimed:
                continue
            lds_ins = kernel.insns[lds_at]
            ov_ins = kernel.insns[ov_at]
            if lds_ins.ctrl is None or ov_ins.ctrl is None:
                continue
            if lds_ins.ctrl.read_bar is not None:
                continue
            # Ensure both are in the same basic block so barrier lifetime is strictly local
            blk = kernel.block_of(lds_at)
            if blk is None or not (blk.start <= ov_at < blk.end):
                continue
            # Find a completely free barrier across a generous neighborhood around [lds_at, ov_at]
            used_bars = _used_barriers_in_window(kernel, blk.start, min(len(kernel.insns) - 1, blk.end + 16))
            free_bars = [b for b in range(6) if b not in used_bars]
            if not free_bars:
                continue
            bar = free_bars[0]
            dist = _stall_distance(kernel, lds_at, ov_at)
            # Guard RD8 P0 [Rx:Y:S01] -> [Bx] distance-1 race: if adjacent, clear Y or raise stall to >= 2
            clear_yield = (ov_at == lds_at + 1 and lds_ins.ctrl.yield_flag and lds_ins.ctrl.stall <= 1)
            claimed.update((lds_at, ov_at))
            sites.append(
                Site(
                    insn_idx=lds_at,
                    end_idx=ov_at + 1,
                    detail=(
                        f"Fix RD8 P0 lds_addr_war on {reg} ([{lds_at}] -> [{ov_at}], dist={dist}c) "
                        f"via read barrier R{bar} -> B{bar}"
                    ),
                    metadata={
                        "lds_at": lds_at,
                        "ov_at": ov_at,
                        "bar": bar,
                        "clear_yield": clear_yield,
                    },
                )
            )
        return sites

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="no lds_addr_war hazards found",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        applied = 0

        for site in sites:
            lds_at = int(site.metadata["lds_at"])
            ov_at = int(site.metadata["ov_at"])
            bar = int(site.metadata["bar"])
            clear_yield = bool(site.metadata["clear_yield"])
            lds_ins = kernel.insns[lds_at]
            ov_ins = kernel.insns[ov_at]
            if lds_ins.ctrl is None or ov_ins.ctrl is None:
                continue

            new_lds_ctrl = replace(
                lds_ins.ctrl,
                read_bar=bar,
                yield_flag=(False if clear_yield else lds_ins.ctrl.yield_flag),
                stall=(max(2, lds_ins.ctrl.stall) if clear_yield else lds_ins.ctrl.stall),
            )
            new_ov_ctrl = replace(
                ov_ins.ctrl,
                wait_mask=(ov_ins.ctrl.wait_mask | (1 << bar)),
            )
            replacements[lds_at] = [replace_insn_ctrl(lines[insn_lines[lds_at]], new_lds_ctrl)]
            replacements[ov_at] = [replace_insn_ctrl(lines[insn_lines[ov_at]], new_ov_ctrl)]
            applied += 1

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=applied > 0 and new_sass != kernel.raw_text,
            sites_found=len(sites),
            sites_applied=applied,
            sass_text=new_sass,
            detail=f"b300-lds-addr-war eliminated {applied} RD8 P0 LDS_ADDR WAR hazard(s)",
        )
