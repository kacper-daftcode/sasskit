"""Extract hot loop scheduling windows ``[start, end)`` in `cubit` `SchedKernelPlan` format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from sasskit.ir.model import KernelIR

NestingPolicy = Literal["merged", "innermost", "outermost"]


@dataclass(frozen=True)
class LoopWindow:
    """Half-open instruction index window ``[start, end)`` suitable for `cubit` scheduling."""

    start: int
    end: int
    depth: int
    loop_header: int
    insn_count: int
    reason: str = "natural_loop"

    def as_pair(self) -> list[int]:
        return [self.start, self.end]


def _clamp_window(start: int, end: int, tail: int) -> tuple[int, int]:
    s = max(0, start)
    e = min(tail, end)
    return s, e


def extract_loop_windows(
    kernel: KernelIR,
    *,
    policy: NestingPolicy = "merged",
    min_insns: int = 4,
    max_insns: int | None = None,
    fallback_whole_kernel: bool = False,
) -> list[LoopWindow]:
    """Extract disjoint, sorted hot loop windows ``[start, end)`` excluding cold tails.

    Policies:
    - ``"merged"``: merges overlapping or nested loop ranges into disjoint sorted windows.
    - ``"innermost"``: keeps innermost hot loops (highest nesting depth where nested).
    - ``"outermost"``: keeps outermost enclosing loops (``depth == 1``).
    """
    tail = kernel.tail if kernel.tail > 0 else len(kernel.insns)
    if tail == 0:
        return []

    raw: list[LoopWindow] = []
    for lp in kernel.loops:
        s, e = _clamp_window(lp.start, lp.end, tail)
        count = e - s
        if count < min_insns:
            continue
        if max_insns is not None and count > max_insns:
            continue
        raw.append(
            LoopWindow(
                start=s,
                end=e,
                depth=lp.depth,
                loop_header=lp.header,
                insn_count=count,
                reason="natural_loop",
            )
        )

    if not raw:
        if fallback_whole_kernel and tail >= min_insns:
            end = min(tail, max_insns) if max_insns is not None else tail
            return [
                LoopWindow(
                    start=0,
                    end=end,
                    depth=0,
                    loop_header=0,
                    insn_count=end,
                    reason="fallback_body",
                )
            ]
        return []

    if policy == "outermost":
        selected = [w for w in raw if w.depth == 1] or raw
        selected.sort(key=lambda w: (w.start, w.end))
        return _merge_overlapping(selected)

    if policy == "innermost":
        # Exclude any window that strictly encloses another candidate window
        inner: list[LoopWindow] = []
        for w in raw:
            encloses_child = any(
                other is not w and w.start <= other.start and other.end <= w.end
                and (other.start > w.start or other.end < w.end)
                for other in raw
            )
            if not encloses_child:
                inner.append(w)
        inner.sort(key=lambda w: (w.start, w.end))
        return _merge_overlapping(inner)

    # Default: "merged"
    raw.sort(key=lambda w: (w.start, -w.insn_count))
    return _merge_overlapping(raw)


def _merge_overlapping(windows: list[LoopWindow]) -> list[LoopWindow]:
    if not windows:
        return []
    merged: list[LoopWindow] = [windows[0]]
    for w in windows[1:]:
        prev = merged[-1]
        if w.start < prev.end:
            new_end = max(prev.end, w.end)
            merged[-1] = LoopWindow(
                start=prev.start,
                end=new_end,
                depth=max(prev.depth, w.depth),
                loop_header=prev.loop_header,
                insn_count=new_end - prev.start,
                reason="merged_loops",
            )
        else:
            merged.append(w)
    return merged


def to_sched_plan(
    kernels_windows: dict[str, list[LoopWindow]],
    *,
    arch: str | None = None,
) -> dict[str, Any]:
    """Serialize extracted windows into `cubit`'s `SchedPlan` / `StallFixPlan` JSON schema."""
    plan: dict[str, Any] = {
        "kernels": {
            kname: {"windows": [w.as_pair() for w in wins]}
            for kname, wins in kernels_windows.items()
            if wins
        }
    }
    if arch and arch not in ("auto", "unknown"):
        plan["arch"] = arch
    return plan
