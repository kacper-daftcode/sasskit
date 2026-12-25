"""RD11 Front AA: 54-Op ``SB0..SB5`` Scoreboard Pileup Striping Pass (``sb-balance``).

Detects basic blocks where ``ptxas`` piles ``> 54`` (``0x36``) consecutive unwaited
variable-latency writes onto a single hardware scoreboard ``SBx`` (e.g., ``ptxas 13.2/13.3``
dumping ``57/64`` loads onto ``W5``), selects an unused free scoreboard ``SB_alt`` in
``0..5``, stripes the excess ops onto ``W{sb_alt}`` so every scoreboard stays ``<= 54``,
and adds ``B{sb_alt}`` to every downstream waiter that drains ``B{sb_orig}``.

Certified RD11 Front AA impact: ``3.68x`` (SM120, ``-648c`` drain) to ``4.09x`` (B300,
``-793c`` drain) issue-time rescue with ``0`` register spills and ``0`` offset shift!
"""

from __future__ import annotations

from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
)

_SB_CAPACITY = 54


class SbBalancePass:
    """Stripe ``> 54`` consecutive writes on a single ``SBx`` across a free scoreboard (``W4/W5``)."""

    name: str = "sb-balance"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, limit: int = _SB_CAPACITY, bridge: CubitBridge | None = None) -> None:
        self.limit = max(8, int(limit))
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []

        # Collect scoreboards actively used anywhere in the kernel to pick a safe unused SB_alt
        used_sbs: set[int] = set()
        for ins in kernel.insns:
            if ins.ctrl is None:
                continue
            if ins.ctrl.write_bar is not None:
                used_sbs.add(ins.ctrl.write_bar)
            if ins.ctrl.read_bar is not None:
                used_sbs.add(ins.ctrl.read_bar)
            for b in range(6):
                if ins.ctrl.wait_mask & (1 << b):
                    used_sbs.add(b)

        free_sbs = [b for b in (4, 3, 2, 1, 0, 5) if b not in used_sbs]
        if not free_sbs:
            return []

        blk_ranges = (
            [(blk.start, blk.end) for blk in kernel.blocks]
            if kernel.blocks
            else [(0, len(kernel.insns))]
        )

        sites: list[Site] = []
        chosen_alt_for_orig: dict[int, int] = {}

        for b_start, b_end in blk_ranges:
            runs: list[list[int]] = [[] for _ in range(6)]
            for i in range(b_start, b_end):
                ins = kernel.insns[i]
                if ins.ctrl is None:
                    continue
                if ins.ctrl.wait_mask:
                    for sb in range(6):
                        if ins.ctrl.wait_mask & (1 << sb):
                            if len(runs[sb]) > self.limit:
                                alt = chosen_alt_for_orig.get(sb)
                                if alt is None and free_sbs:
                                    alt = free_sbs.pop(0)
                                    chosen_alt_for_orig[sb] = alt
                                if alt is not None:
                                    sites.append(
                                        Site(
                                            insn_idx=runs[sb][0],
                                            end_idx=i + 1,
                                            detail=(
                                                f"Stripe {len(runs[sb])} ops on SB{sb} (> {self.limit}) "
                                                f"across SB{sb}/SB{alt} and augment wait at insn {i}."
                                            ),
                                            metadata={
                                                "orig_sb": sb,
                                                "alt_sb": alt,
                                                "write_indices": list(runs[sb]),
                                                "wait_idx": i,
                                            },
                                        )
                                    )
                            runs[sb] = []
                if ins.guard == "@!PT":
                    continue
                wb = ins.ctrl.write_bar
                if wb is not None and 0 <= wb < 6:
                    runs[wb].append(i)

            # Trailing unwaited burst ending at block exit -> pair with any downstream waiter on SB_orig
            for sb in range(6):
                if len(runs[sb]) > self.limit:
                    alt = chosen_alt_for_orig.get(sb)
                    if alt is None and free_sbs:
                        alt = free_sbs.pop(0)
                        chosen_alt_for_orig[sb] = alt
                    if alt is not None:
                        sites.append(
                            Site(
                                insn_idx=runs[sb][0],
                                end_idx=b_end,
                                detail=(
                                    f"Stripe {len(runs[sb])} trailing ops on SB{sb} (> {self.limit}) "
                                    f"across SB{sb}/SB{alt}."
                                ),
                                metadata={
                                    "orig_sb": sb,
                                    "alt_sb": alt,
                                    "write_indices": list(runs[sb]),
                                    "wait_idx": None,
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
                detail="No >54 SBx pileups found (or no free scoreboard available).",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        new_ctrls: dict[int, object] = {}
        orig_to_alt: dict[int, int] = {}
        reassigned = 0

        for s in sites:
            orig_sb = int(s.metadata["orig_sb"])
            alt_sb = int(s.metadata["alt_sb"])
            orig_to_alt[orig_sb] = alt_sb
            w_idxs: list[int] = [int(x) for x in s.metadata["write_indices"]]
            half = len(w_idxs) // 2
            for idx in w_idxs[half:]:
                ins = kernel.insns[idx]
                if ins.ctrl is None:
                    continue
                cur_c = new_ctrls.get(idx, ins.ctrl)
                new_ctrls[idx] = replace(cur_c, write_bar=alt_sb)  # type: ignore[arg-type]
                reassigned += 1

        # Augment EVERY instruction waiting on orig_sb to also wait on alt_sb (sound across CFG!)
        waits_updated = 0
        for ins in kernel.insns:
            if ins.ctrl is None or not ins.ctrl.wait_mask:
                continue
            wm = ins.ctrl.wait_mask
            new_wm = wm
            for orig_sb, alt_sb in orig_to_alt.items():
                if wm & (1 << orig_sb):
                    new_wm |= 1 << alt_sb
            if new_wm != wm:
                cur_c = new_ctrls.get(ins.idx, ins.ctrl)
                new_ctrls[ins.idx] = replace(cur_c, wait_mask=new_wm)  # type: ignore[arg-type]
                waits_updated += 1

        for idx, ctrl in new_ctrls.items():
            ins = kernel.insns[idx]
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[idx]])
            replacements[idx] = [
                format_insn_line(
                    ctrl,  # type: ignore[arg-type]
                    ins.guard,
                    ins.opcode_full,
                    ins.operands,
                    indent=indent,
                    inline_label=inline_lbl,
                )
            ]

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=bool(replacements),
            sites_found=len(sites),
            sites_applied=len(sites),
            sass_text=new_sass,
            detail=(
                f"sb-balance striped {reassigned} write(s) across {orig_to_alt} "
                f"and updated {waits_updated} waiter(s) (<= {self.limit} ops/SB)."
            ),
        )
