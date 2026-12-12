"""Semantic diffing between two `KernelIR` objects or two `prof_cubin` reports."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from sasskit.ir.model import ControlWord, KernelIR


@dataclass(frozen=True)
class CtrlChange:
    """One instruction whose scheduling control word changed between before & after."""

    idx: int
    opcode_full: str
    before: ControlWord | None
    after: ControlWord | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "opcode_full": self.opcode_full,
            "before": self.before.format() if self.before else None,
            "after": self.after.format() if self.after else None,
        }


@dataclass(frozen=True)
class KernelDiff:
    """Semantic comparison between two versions of a kernel."""

    kernel_name: str
    insn_count_before: int
    insn_count_after: int
    total_stall_before: int
    total_stall_after: int
    hw_cycles_before: int
    hw_cycles_after: int
    yield_count_before: int
    yield_count_after: int
    reuse_count_before: int
    reuse_count_after: int
    wait_ops_before: int
    wait_ops_after: int
    write_bar_ops_before: int
    write_bar_ops_after: int
    read_bar_ops_before: int
    read_bar_ops_after: int
    regcount_before: int | None
    regcount_after: int | None
    opcode_deltas: dict[str, int] = field(default_factory=dict)
    ctrl_changes: tuple[CtrlChange, ...] = ()

    @property
    def insn_count_delta(self) -> int:
        return self.insn_count_after - self.insn_count_before

    @property
    def stall_delta(self) -> int:
        return self.total_stall_after - self.total_stall_before

    @property
    def hw_cycles_delta(self) -> int:
        return self.hw_cycles_after - self.hw_cycles_before

    @property
    def yield_delta(self) -> int:
        return self.yield_count_after - self.yield_count_before

    @property
    def reuse_delta(self) -> int:
        return self.reuse_count_after - self.reuse_count_before

    @property
    def wait_ops_delta(self) -> int:
        return self.wait_ops_after - self.wait_ops_before

    @property
    def write_bar_delta(self) -> int:
        return self.write_bar_ops_after - self.write_bar_ops_before

    @property
    def read_bar_delta(self) -> int:
        return self.read_bar_ops_after - self.read_bar_ops_before

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "insn_count": {
                "before": self.insn_count_before,
                "after": self.insn_count_after,
                "delta": self.insn_count_delta,
            },
            "total_stall": {
                "before": self.total_stall_before,
                "after": self.total_stall_after,
                "delta": self.stall_delta,
            },
            "hw_cycles": {
                "before": self.hw_cycles_before,
                "after": self.hw_cycles_after,
                "delta": self.hw_cycles_delta,
            },
            "yield_count": {
                "before": self.yield_count_before,
                "after": self.yield_count_after,
                "delta": self.yield_delta,
            },
            "reuse_count": {
                "before": self.reuse_count_before,
                "after": self.reuse_count_after,
                "delta": self.reuse_delta,
            },
            "wait_ops": {
                "before": self.wait_ops_before,
                "after": self.wait_ops_after,
                "delta": self.wait_ops_delta,
            },
            "write_bar_ops": {
                "before": self.write_bar_ops_before,
                "after": self.write_bar_ops_after,
                "delta": self.write_bar_delta,
            },
            "read_bar_ops": {
                "before": self.read_bar_ops_before,
                "after": self.read_bar_ops_after,
                "delta": self.read_bar_delta,
            },
            "regcount": {
                "before": self.regcount_before,
                "after": self.regcount_after,
            },
            "opcode_deltas": dict(self.opcode_deltas),
            "ctrl_changes": [c.to_dict() for c in self.ctrl_changes],
        }

    def summary(self) -> str:
        return (
            f"{self.kernel_name}: insns {self.insn_count_before}->{self.insn_count_after} "
            f"({self.insn_count_delta:+d}), stalls {self.total_stall_before}->{self.total_stall_after} "
            f"({self.stall_delta:+d}), hw_cy {self.hw_cycles_before}->{self.hw_cycles_after} "
            f"({self.hw_cycles_delta:+d}), ctrl_changed={len(self.ctrl_changes)}, "
            f"waits {self.wait_ops_delta:+d}, reuse {self.reuse_delta:+d}"
        )


def _kernel_stats(k: KernelIR) -> dict[str, Any]:
    stalls = 0
    hw_cy = 0
    yields = 0
    reuses = 0
    waits = 0
    wbars = 0
    rbars = 0
    op_counts: Counter[str] = Counter()
    for ins in k.insns:
        op_counts[ins.base_op] += 1
        if ins.has_reuse:
            reuses += 1
        if ins.ctrl is not None:
            stalls += ins.ctrl.stall
            hw_cy += ins.ctrl.hw_stall()
            if ins.ctrl.yield_flag:
                yields += 1
            if ins.ctrl.wait_mask != 0:
                waits += 1
            if ins.ctrl.write_bar is not None:
                wbars += 1
            if ins.ctrl.read_bar is not None:
                rbars += 1
    return {
        "stalls": stalls,
        "hw_cy": hw_cy,
        "yields": yields,
        "reuses": reuses,
        "waits": waits,
        "wbars": wbars,
        "rbars": rbars,
        "op_counts": op_counts,
    }


def diff_kernels(before: KernelIR, after: KernelIR) -> KernelDiff:
    """Compute semantic diff (control words, stalls, barriers, op counts) between two `KernelIR`s."""
    sb = _kernel_stats(before)
    sa = _kernel_stats(after)

    all_ops = set(sb["op_counts"]) | set(sa["op_counts"])
    op_deltas = {
        op: sa["op_counts"][op] - sb["op_counts"][op]
        for op in sorted(all_ops)
        if sa["op_counts"][op] != sb["op_counts"][op]
    }

    ctrl_changes: list[CtrlChange] = []
    common_len = min(len(before.insns), len(after.insns))
    for i in range(common_len):
        ib = before.insns[i]
        ia = after.insns[i]
        if ib.ctrl != ia.ctrl:
            ctrl_changes.append(
                CtrlChange(
                    idx=i,
                    opcode_full=ia.opcode_full,
                    before=ib.ctrl,
                    after=ia.ctrl,
                )
            )

    return KernelDiff(
        kernel_name=after.name or before.name,
        insn_count_before=len(before.insns),
        insn_count_after=len(after.insns),
        total_stall_before=sb["stalls"],
        total_stall_after=sa["stalls"],
        hw_cycles_before=sb["hw_cy"],
        hw_cycles_after=sa["hw_cy"],
        yield_count_before=sb["yields"],
        yield_count_after=sa["yields"],
        reuse_count_before=sb["reuses"],
        reuse_count_after=sa["reuses"],
        wait_ops_before=sb["waits"],
        wait_ops_after=sa["waits"],
        write_bar_ops_before=sb["wbars"],
        write_bar_ops_after=sa["wbars"],
        read_bar_ops_before=sb["rbars"],
        read_bar_ops_after=sa["rbars"],
        regcount_before=before.regcount,
        regcount_after=after.regcount,
        opcode_deltas=op_deltas,
        ctrl_changes=tuple(ctrl_changes),
    )


@dataclass(frozen=True)
class ProfDiff:
    """Semantic comparison between two `cubit.prof_cubin` kernel summary dicts."""

    kernel_name: str
    n_before: int
    n_after: int
    stall_before: int
    stall_after: int
    credits_before: float
    credits_after: float
    yield_before: int
    yield_after: int
    wait_ops_before: int
    wait_ops_after: int
    bar_set_before: int
    bar_set_after: int
    ctrl_changed_count: int
    opcode_deltas: dict[str, int] = field(default_factory=dict)

    @property
    def stall_delta(self) -> int:
        return self.stall_after - self.stall_before

    @property
    def credits_delta(self) -> float:
        return self.credits_after - self.credits_before

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "n_before": self.n_before,
            "n_after": self.n_after,
            "n_delta": self.n_after - self.n_before,
            "stall_before": self.stall_before,
            "stall_after": self.stall_after,
            "stall_delta": self.stall_delta,
            "credits_before": self.credits_before,
            "credits_after": self.credits_after,
            "credits_delta": self.credits_delta,
            "yield_delta": self.yield_after - self.yield_before,
            "wait_ops_delta": self.wait_ops_after - self.wait_ops_before,
            "bar_set_delta": self.bar_set_after - self.bar_set_before,
            "ctrl_changed_count": self.ctrl_changed_count,
            "opcode_deltas": dict(self.opcode_deltas),
        }


def _prof_stats(prof: dict[str, Any]) -> dict[str, Any]:
    rows = prof.get("rows", ())
    stalls = 0
    credits = 0.0
    yields = 0
    waits = 0
    bar_sets = 0
    ops: Counter[str] = Counter()
    for r in rows:
        ops[str(r.get("opcode", ""))] += 1
        stalls += int(r.get("stall", 0))
        credits += float(r.get("credits", 0.0))
        if r.get("yield_flag"):
            yields += 1
        if int(r.get("wait_mask", 0)) != 0:
            waits += 1
        wb = r.get("write_bar")
        rb = r.get("read_bar")
        if (wb is not None and int(wb) < 6) or (rb is not None and int(rb) < 6):
            bar_sets += 1
    return {
        "n": int(prof.get("n", len(rows))),
        "rows": rows,
        "stalls": stalls,
        "credits": credits,
        "yields": yields,
        "waits": waits,
        "bar_sets": bar_sets,
        "ops": ops,
    }


def diff_prof_cubin(before_prof: dict[str, Any], after_prof: dict[str, Any]) -> ProfDiff:
    """Compare two per-kernel dictionaries returned by `cubit.prof_cubin`."""
    sb = _prof_stats(before_prof)
    sa = _prof_stats(after_prof)

    all_ops = set(sb["ops"]) | set(sa["ops"])
    op_deltas = {
        op: sa["ops"][op] - sb["ops"][op]
        for op in sorted(all_ops)
        if sa["ops"][op] != sb["ops"][op]
    }

    ctrl_keys = ("stall", "yield_flag", "write_bar", "read_bar", "wait_mask")
    ctrl_changed = 0
    for rb, ra in zip(sb["rows"], sa["rows"]):
        if any(rb.get(k) != ra.get(k) for k in ctrl_keys):
            ctrl_changed += 1

    return ProfDiff(
        kernel_name=str(after_prof.get("name") or before_prof.get("name") or ""),
        n_before=sb["n"],
        n_after=sa["n"],
        stall_before=sb["stalls"],
        stall_after=sa["stalls"],
        credits_before=sb["credits"],
        credits_after=sa["credits"],
        yield_before=sb["yields"],
        yield_after=sa["yields"],
        wait_ops_before=sb["waits"],
        wait_ops_after=sa["waits"],
        bar_set_before=sb["bar_sets"],
        bar_set_after=sa["bar_sets"],
        ctrl_changed_count=ctrl_changed,
        opcode_deltas=op_deltas,
    )
