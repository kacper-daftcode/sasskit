"""Stage 1 Portfolio Search: silicon-grounded `SchedConfig` + RA sweeps across threads."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.audit.engine import SM103A_FAMILY, SM120_FAMILY, load_profile
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch, table_spec_for_arch
from sasskit.certify.funnel import CandidateCert, CertificationFunnel

logger = logging.getLogger(__name__)

_CTRL_PREFIX_RE = re.compile(r"\[B[0-5-]{6}:R[0-5-]:W[0-5-]:[Y-]:S\d{2}\]\s*")
_INLINE_LABEL_RE = re.compile(r"^(\s*[A-Za-z_.][A-Za-z0-9_.$]*:\s*)(.+)$")
_GUARD_RE = re.compile(r"^@!?U?P(?:[0-6]|T)\s+(.*)$")

# Valid SchedConfig keys accepted by cubit PyO3 (matches cubit/src/sched_config.rs)
_VALID_SCHED_CONFIG_KEYS = frozenset({
    "sync_classes",
    "sb_share",
    "sb_long_keep",
    "rb_chain",
    "mma_src_rb",
    "guarded_reader_settles",
    "waw_wait",
    "wait_policy",
    "load_cover",
    "const_alone",
    "wait_drained",
    "sb_kind",
    "load_top",
    "sb_apart",
    "sb_near",
    "sb_dealias",
    "dram_wave_coalesce",
    "ldg_samebase_rb",
    "shfl_sts_rb_elide",
    "lds_debatch",
    "settle_shfl_mufu",
    "sm120_shfl_ffma_y0",
    "sb_sm120",
    "sb_no_early_alias",
    "rb_skip_immutable",
    "rb_early",
    "elide_membar_fence_rb",
    "sched2",
    "sched2_lat",
    "sched2_strict",
    "mma_ptxas",
    "sched2_memstall",
    "sched2_lower",
    "sched2_pace",
    "sched_tier2",
    "sm120_preset",
    "yield_hold",
    "yield_hold_frame",
    "tensor_yield",
    "flag_rule",
    "dep_uniform_forms",
    "bsync_settle",
    "mma_spacing",
    "mma_acc_latency",
    "keep_barriers",
    "cell_rows",
    "verify_flow",
})


@dataclass(frozen=True)
class PortfolioEntry:
    """One Stage 1 portfolio configuration (``SchedConfig`` dict + RA mode)."""

    name: str
    arch: str
    config: dict[str, Any]
    ra_mode: str = "orig"  # "orig" | "ra_full" | "ra_no_share"
    description: str = ""
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "config": dict(self.config),
            "ra_mode": self.ra_mode,
            "description": self.description,
            "tags": list(self.tags),
        }


@dataclass
class PortfolioSpec:
    """Declarative specification for a Stage 1 portfolio sweep."""

    arch: str
    profile: str | None = None
    entries: list[PortfolioEntry] = field(default_factory=list)
    include_ra_variants: bool = True


@dataclass
class PortfolioCandidate:
    """One Gate 0-2 passing candidate returned by Stage 1 portfolio search."""

    entry: PortfolioEntry
    cert: CandidateCert
    cubin_bytes: bytes
    sass_text: str
    frozen_sass: str | None = None


def _extract_base_opcode(rest: str) -> str:
    s = rest.strip()
    mg = _GUARD_RE.match(s)
    if mg:
        s = mg.group(1).strip()
    tok = s.split(None, 1)[0] if s else ""
    return tok.split(".", 1)[0].upper()


def strip_control_codes(
    frozen_sass: str,
    *,
    keep_indices: set[int] | None = None,
    keep_opcodes: set[str] | None = None,
) -> str:
    """Strip ``[B......:R.:W.:.:S..]`` control-word prefixes from frozen SASS.

    Preserves labels (both standalone and inline ``L_xxx:  [B...] OP ;``), directives,
    comments, and any instruction whose index is in ``keep_indices`` or whose base opcode
    is in ``keep_opcodes``.
    """
    keep_idx = keep_indices or set()
    keep_ops = {op.upper() for op in (keep_opcodes or set())}

    out_lines: list[str] = []
    in_kernel = False
    insn_idx = 0

    for line in frozen_sass.splitlines():
        stripped = line.strip()
        if stripped.startswith((".entry ", ".func ")):
            in_kernel = True
            insn_idx = 0
            out_lines.append(line)
            continue
        if stripped in (".endentry", ".endfunc") or stripped.startswith((".endentry ", ".endfunc ")):
            in_kernel = False
            out_lines.append(line)
            continue

        if not in_kernel or not stripped or stripped.startswith(("//", "#", ";;")):
            out_lines.append(line)
            continue

        # Check for directives or standalone labels
        if stripped.startswith(".") and not _CTRL_PREFIX_RE.search(line):
            out_lines.append(line)
            continue

        # Check if this line carries a frozen control word `[B...:S..]`
        m_ctrl = _CTRL_PREFIX_RE.search(line)
        if m_ctrl is None:
            # Unfrozen instruction or standalone label
            if not stripped.endswith(":") and not stripped.startswith("."):
                insn_idx += 1
            out_lines.append(line)
            continue

        # Determine if this instruction is anchored / pinned by caller
        after_ctrl = line[m_ctrl.end() :]
        base_op = _extract_base_opcode(after_ctrl)
        preserve = (insn_idx in keep_idx) or (base_op in keep_ops)
        insn_idx += 1

        if preserve:
            out_lines.append(line)
        else:
            # Remove only the `[B......:R.:W.:.:S..] ` token, preserving indentation and inline labels
            new_line = line[: m_ctrl.start()] + after_ctrl
            out_lines.append(new_line)

    trailing_nl = "\n" if frozen_sass.endswith("\n") else ""
    return "\n".join(out_lines) + trailing_nl


def _sm120_portfolio() -> list[PortfolioEntry]:
    """~24 silicon-grounded SM120 (GB202 / RTX 5090 / PRO 6000) SchedConfig + RA entries."""
    base_s2: dict[str, Any] = {
        "sync_classes": True,
        "wait_policy": True,
        "sched2": True,
        "sched2_lat": "sm120",
        "sched2_memstall": "table",
    }
    base_lower: dict[str, Any] = {**base_s2, "sched2_lower": True}
    v5_base: dict[str, Any] = {**base_lower, "sb_sm120": "v5"}
    preset_v5: dict[str, Any] = {**v5_base, "sm120_preset": "1"}

    specs: list[tuple[str, dict[str, Any], str, str, tuple[str, ...]]] = [
        (
            "sm120_sc_baseline",
            dict(base_s2),
            "orig",
            "Baseline sync_classes + wait_policy + sched2(sm120, table)",
            ("baseline", "safe"),
        ),
        (
            "sm120_sc_lower",
            dict(base_lower),
            "orig",
            "Baseline + sched2_lower fixed-latency stall tightening",
            ("baseline", "alu", "crypto"),
        ),
        (
            "sm120_preset_v5",
            dict(preset_v5),
            "orig",
            "SM120 Beat-Vendor preset=1 + sb_sm120=v5 + sched2_lower",
            ("preset", "llm", "crypto"),
        ),
        (
            "sm120_preset_beat",
            {**v5_base, "sm120_preset": "beat"},
            "orig",
            "SM120 preset=beat + sb_sm120=v5 + sched2_lower",
            ("preset",),
        ),
        (
            "sm120_v5_only",
            dict(v5_base),
            "orig",
            "sb_sm120=v5 without full preset overrides",
            ("sb",),
        ),
        (
            "sm120_v5_dealias",
            {**v5_base, "sb_dealias": True},
            "orig",
            "sb_sm120=v5 + 2-pass latency-class sb_dealias",
            ("sb", "llm"),
        ),
        (
            "sm120_dealias_lower",
            {**base_lower, "sb_dealias": True},
            "orig",
            "sb_dealias + sched2_lower without v5 colorer",
            ("sb", "safe"),
        ),
        (
            "sm120_load_cover_1",
            {**v5_base, "load_cover": "1"},
            "orig",
            "sb_sm120=v5 + load_cover=1",
            ("mem", "llm"),
        ),
        (
            "sm120_load_cover_all",
            {**v5_base, "load_cover": "all"},
            "orig",
            "sb_sm120=v5 + load_cover=all",
            ("mem", "llm"),
        ),
        (
            "sm120_sb_near_1",
            {**v5_base, "sb_near": "1"},
            "orig",
            "sb_sm120=v5 + sb_near=1",
            ("sb",),
        ),
        (
            "sm120_sb_near_all",
            {**v5_base, "sb_near": "all"},
            "orig",
            "sb_sm120=v5 + sb_near=all",
            ("sb",),
        ),
        (
            "sm120_load_top",
            {**v5_base, "load_top": True},
            "orig",
            "sb_sm120=v5 + loop-top load wait placement (load_top)",
            ("mem", "llm"),
        ),
        (
            "sm120_wait_drained_head",
            {**base_lower, "wait_drained": "head"},
            "orig",
            "wait_drained=head drain policy + sched2_lower",
            ("sb", "safe"),
        ),
        (
            "sm120_wait_drained_paths",
            {**base_lower, "wait_drained": "paths"},
            "orig",
            "wait_drained=paths flow-aware drain + sched2_lower",
            ("sb", "safe"),
        ),
        (
            "sm120_tier2_v5",
            {**preset_v5, "sched_tier2": True},
            "orig",
            "SM120 Tier-2 load-hoisting list scheduler + preset v5",
            ("tier2", "crypto", "llm"),
        ),
        (
            "sm120_tier2_dealias",
            {**base_lower, "sb_dealias": True, "sched_tier2": True},
            "orig",
            "SM120 Tier-2 list scheduler + sb_dealias",
            ("tier2", "crypto"),
        ),
        (
            "sm120_tensor_yield_auto",
            {**preset_v5, "tensor_yield": "auto"},
            "orig",
            "preset v5 + tensor_yield=auto",
            ("yield", "mma"),
        ),
        (
            "sm120_tensor_yield_holds",
            {**preset_v5, "tensor_yield": "holds"},
            "orig",
            "preset v5 + tensor_yield=holds",
            ("yield", "mma"),
        ),
        (
            "sm120_yield_hold_1n_nodiv",
            {**v5_base, "yield_hold": "1n:nodiv"},
            "orig",
            "sb_sm120=v5 + yield_hold=1n:nodiv in non-divergent nests",
            ("yield", "crypto"),
        ),
        (
            "sm120_yield_hold_2n_nodiv",
            {**v5_base, "yield_hold": "2n:nodiv"},
            "orig",
            "sb_sm120=v5 + yield_hold=2n:nodiv in non-divergent nests",
            ("yield", "crypto"),
        ),
        (
            "sm120_flag_rule_1",
            {**base_lower, "flag_rule": "1"},
            "orig",
            "flag_rule=1 + sched2_lower",
            ("yield", "safe"),
        ),
        (
            "sm120_flag_rule_alu",
            {**base_lower, "flag_rule": "alu"},
            "orig",
            "flag_rule=alu (ALU-targeted yield policy) + sched2_lower",
            ("yield", "crypto"),
        ),
        (
            "sm120_flag_rule_none",
            {**base_lower, "flag_rule": "none"},
            "orig",
            "flag_rule=none + sched2_lower",
            ("yield",),
        ),
        (
            "sm120_ra_full_v5",
            dict(preset_v5),
            "ra_full",
            "cubit ra --mode full + SM120 preset v5 + sched2_lower",
            ("ra", "crypto", "llm"),
        ),
        (
            "sm120_ra_no_share_v5",
            dict(preset_v5),
            "ra_no_share",
            "cubit ra --mode full --no-share + SM120 preset v5 + sched2_lower",
            ("ra", "crypto"),
        ),
        # SM120 warp-MMA spacing / TC hardware-interlock entries (only run when kernel has HMMA/QMMA/IMMA/DMMA)
        (
            "sm120_mma_s11_flag_alu",
            {**base_lower, "mma_spacing": 11, "flag_rule": "alu"},
            "orig",
            "FP16 HMMA.16816.F32 ptxas-13.0 S11 spacing (0 NOP pads) + flag_rule=alu",
            ("mma_only", "mma", "yield"),
        ),
        (
            "sm120_mma_s11_preset_v5",
            {**preset_v5, "mma_spacing": 11},
            "orig",
            "FP16 HMMA.16816.F32 ptxas-13.0 S11 spacing (0 NOP pads) + preset v5",
            ("mma_only", "mma", "preset"),
        ),
        (
            "sm120_mma_interlock2_keep_sb_alu",
            {
                "keep_barriers": True,
                "sync_classes": True,
                "sched2": True,
                "sched2_lat": "sm120",
                "sched2_memstall": "table",
                "sched2_lower": True,
                "mma_spacing": 2,
                "mma_acc_latency": 2,
                "flag_rule": "alu",
            },
            "orig",
            "SM120 TC hardware-interlock (spacing=2, acc=2, flag_rule=alu) preserving ptxas [B:R:W] scoreboards (0 recycle_stale delta)",
            ("mma_only", "mma", "yield", "keep_barriers"),
        ),
        (
            "sm120_mma_interlock1_keep_sb_alu",
            {
                "keep_barriers": True,
                "sync_classes": True,
                "sched2": True,
                "sched2_lat": "sm120",
                "sched2_memstall": "table",
                "sched2_lower": True,
                "mma_spacing": 1,
                "mma_acc_latency": 1,
                "flag_rule": "alu",
            },
            "orig",
            "SM120 TC hardware-interlock (spacing=1, acc=1, flag_rule=alu) preserving ptxas [B:R:W] scoreboards (0 recycle_stale delta)",
            ("mma_only", "mma", "yield", "keep_barriers"),
        ),
        (
            "sm120_mma_interlock2_alu",
            {**base_lower, "mma_spacing": 2, "mma_acc_latency": 2, "flag_rule": "alu"},
            "orig",
            "SM120 TC hardware-interlock (spacing=2, acc=2; to_data=28/to_waw=25 kept) + flag_rule=alu",
            ("mma_only", "mma", "yield"),
        ),
        (
            "sm120_mma_interlock2_v5_alu",
            {**preset_v5, "mma_spacing": 2, "mma_acc_latency": 2, "flag_rule": "alu"},
            "orig",
            "SM120 TC hardware-interlock (spacing=2, acc=2) + preset v5 + flag_rule=alu",
            ("mma_only", "mma", "preset", "yield"),
        ),
        (
            "sm120_mma_interlock_alu",
            {**base_lower, "mma_spacing": 1, "mma_acc_latency": 1, "flag_rule": "alu"},
            "orig",
            "SM120 TC hardware-interlock (spacing=1, acc=1; to_data=28/to_waw=25 kept) + flag_rule=alu",
            ("mma_only", "mma", "yield"),
        ),
        (
            "sm120_mma_interlock_none",
            {**base_lower, "mma_spacing": 1, "mma_acc_latency": 1, "flag_rule": "none"},
            "orig",
            "SM120 TC hardware-interlock (spacing=1, acc=1) + flag_rule=none",
            ("mma_only", "mma", "yield"),
        ),
        (
            "sm120_mma_interlock_v5",
            {**preset_v5, "mma_spacing": 1, "mma_acc_latency": 1},
            "orig",
            "SM120 TC hardware-interlock (spacing=1, acc=1) + preset v5",
            ("mma_only", "mma", "preset"),
        ),
    ]

    return [
        PortfolioEntry(name=n, arch="sm_120", config=c, ra_mode=rm, description=desc, tags=tags)
        for n, c, rm, desc, tags in specs
    ]


_SM103A_WARP_SPEC_RE = re.compile(
    r"\b(?:SYNCS|UTCHMMA|UTCQMMA|USETMAXREG|SETMAXREG|LDTM|STTM)\b|__raw__",
    re.IGNORECASE,
)


def is_sm103a_warp_specialized(sass_text: str) -> bool:
    """Detect Blackwell warp-specialized / TMEM / mbarrier / opaque-``__raw__`` kernels.

    Kernels containing cross-warp ``SYNCS``/``UTCHMMA``/``UTCQMMA``/``USETMAXREG``/
    ``LDTM``/``STTM`` mbarrier chains or opaque ``__raw__`` words MUST preserve
    their original ``[B:R:W]`` scoreboards via ``keep_barriers=True`` instead of
    stripping control words.
    """
    return bool(_SM103A_WARP_SPEC_RE.search(sass_text))


def _sm103a_portfolio() -> list[PortfolioEntry]:
    """~26 silicon-grounded SM103a (B300 SXM6) Mode A + keep_barriers SchedConfig entries."""
    keep_sb_base: dict[str, Any] = {
        "keep_barriers": True,
        "sync_classes": True,
        "sched2": True,
        "sched2_lat": "sm103a",
        "sched2_memstall": "table",
    }
    mode_a_base: dict[str, Any] = {
        "sync_classes": True,
        "wait_policy": True,
        "sched2": True,
        "sched2_lat": "sm103a",
        "sched2_memstall": "table",
    }
    mode_a: dict[str, Any] = {**mode_a_base, "sched2_lower": True}

    specs: list[tuple[str, dict[str, Any], str, str, tuple[str, ...]]] = [
        # Barrier-preserving SM103a arms (safe for warp-specialized SYNCS/UTCHMMA/LDTM/STTM & __raw__ kernels)
        (
            "sm103a_keep_sb_mode_a",
            dict(keep_sb_base),
            "orig",
            "B300 Mode A preserving ptxas [B:R:W] scoreboards verbatim (safe for warp-spec / __raw__)",
            ("baseline", "safe", "keep_barriers"),
        ),
        (
            "sm103a_keep_sb_lower",
            {**keep_sb_base, "sched2_lower": True},
            "orig",
            "B300 Mode A + sched2_lower preserving ptxas [B:R:W] scoreboards verbatim",
            ("baseline", "attn", "keep_barriers"),
        ),
        (
            "sm103a_keep_sb_yield_tight",
            {**keep_sb_base, "sched2_lower": True, "flag_rule": "alu"},
            "orig",
            "B300 Mode A + sched2_lower + flag_rule=alu preserving ptxas [B:R:W] scoreboards",
            ("yield", "attn", "keep_barriers"),
        ),
        (
            "sm103a_keep_sb_no_lower",
            {**keep_sb_base, "sched2_lower": False, "flag_rule": "1"},
            "orig",
            "B300 Mode A without stall lowering + flag_rule=1 preserving ptxas [B:R:W] scoreboards",
            ("yield", "safe", "keep_barriers"),
        ),
        (
            "sm103a_keep_sb_yh_1n_nodiv",
            {**keep_sb_base, "sched2_lower": True, "yield_hold": "1n:nodiv"},
            "orig",
            "B300 Mode A + yield_hold=1n:nodiv preserving ptxas [B:R:W] scoreboards",
            ("yield", "attn", "keep_barriers"),
        ),
        (
            "sm103a_keep_sb_pace_tensor",
            {**keep_sb_base, "sched2_lower": True, "sched2_pace": "tensor", "tensor_yield": "auto"},
            "orig",
            "B300 Mode A + tensor pacing + tensor_yield=auto preserving ptxas [B:R:W] scoreboards",
            ("mma", "attn", "keep_barriers"),
        ),
        (
            "sm103a_mode_a_base",
            dict(mode_a_base),
            "orig",
            "B300 Mode A baseline (sync_classes + wait_policy + sched2 sm103a table)",
            ("baseline", "safe"),
        ),
        (
            "sm103a_mode_a_lower",
            dict(mode_a),
            "orig",
            "B300 Mode A + sched2_lower",
            ("baseline", "attn", "safe"),
        ),
        (
            "sm103a_no_early_alias",
            {**mode_a, "sb_no_early_alias": True},
            "orig",
            "Mode A + P0-4e sb_no_early_alias=True",
            ("sb", "attn"),
        ),
        (
            "sm103a_early_alias_off",
            {**mode_a, "sb_no_early_alias": False},
            "orig",
            "Mode A + sb_no_early_alias=False",
            ("sb",),
        ),
        (
            "sm103a_bsync_settle_13",
            {**mode_a, "bsync_settle": 13},
            "orig",
            "Mode A + bsync_settle=13 (strict BSYNC settle floor)",
            ("sync", "attn"),
        ),
        (
            "sm103a_bsync_settle_8",
            {**mode_a, "bsync_settle": 8},
            "orig",
            "Mode A + bsync_settle=8",
            ("sync",),
        ),
        (
            "sm103a_elide_membar_rb",
            {**mode_a, "elide_membar_fence_rb": True},
            "orig",
            "Mode A + elide_membar_fence_rb=True",
            ("mem", "attn"),
        ),
        (
            "sm103a_flag_rule_1",
            {**mode_a, "flag_rule": "1"},
            "orig",
            "Mode A + flag_rule=1",
            ("yield", "attn"),
        ),
        (
            "sm103a_flag_rule_alu",
            {**mode_a, "flag_rule": "alu"},
            "orig",
            "Mode A + flag_rule=alu",
            ("yield",),
        ),
        (
            "sm103a_flag_rule_none",
            {**mode_a, "flag_rule": "none"},
            "orig",
            "Mode A + flag_rule=none",
            ("yield",),
        ),
        (
            "sm103a_pace_tensor",
            {**mode_a, "sched2_pace": "tensor"},
            "orig",
            "Mode A + sched2_pace=tensor (tcgen05 MMA pacing)",
            ("mma", "attn"),
        ),
        (
            "sm103a_sb_kind_wide",
            {**mode_a, "sb_kind": "wide"},
            "orig",
            "Mode A + sb_kind=wide scoreboard partitioning",
            ("sb", "attn"),
        ),
        (
            "sm103a_sb_kind_narrow",
            {**mode_a, "sb_kind": "narrow"},
            "orig",
            "Mode A + sb_kind=narrow scoreboard partitioning",
            ("sb",),
        ),
        (
            "sm103a_wait_drained_paths",
            {**mode_a, "wait_drained": "paths"},
            "orig",
            "Mode A + wait_drained=paths flow-aware draining",
            ("sb", "safe"),
        ),
        (
            "sm103a_wait_drained_head",
            {**mode_a, "wait_drained": "head"},
            "orig",
            "Mode A + wait_drained=head draining",
            ("sb",),
        ),
        (
            "sm103a_sb_apart",
            {**mode_a, "sb_apart": True},
            "orig",
            "Mode A + sb_apart=True (separate short/long uses)",
            ("sb",),
        ),
        (
            "sm103a_dealias_paths",
            {**mode_a, "sb_dealias": True, "wait_drained": "paths", "sb_no_early_alias": True},
            "orig",
            "Mode A + sb_dealias + wait_drained=paths + sb_no_early_alias",
            ("sb", "attn"),
        ),
        (
            "sm103a_rb_skip_imm_elide",
            {**mode_a, "rb_skip_immutable": True, "elide_membar_fence_rb": True},
            "orig",
            "Mode A + rb_skip_immutable + elide_membar_fence_rb",
            ("mem", "coexec"),
        ),
        (
            "sm103a_yh_1n_nodiv_flag1",
            {**mode_a, "yield_hold": "1n:nodiv", "flag_rule": "1"},
            "orig",
            "Mode A + yield_hold=1n:nodiv + flag_rule=1",
            ("yield", "attn"),
        ),
        (
            "sm103a_wide_tensor_auto",
            {**mode_a, "sb_kind": "wide", "sched2_pace": "tensor", "tensor_yield": "auto"},
            "orig",
            "Mode A + wide SB + tensor pacing + tensor_yield=auto",
            ("mma", "attn", "nvlop"),
        ),
    ]

    return [
        PortfolioEntry(name=n, arch="sm_103a", config=c, ra_mode=rm, description=desc, tags=tags)
        for n, c, rm, desc, tags in specs
    ]


def _profile_entry(arch: str, profile: str) -> PortfolioEntry | None:
    try:
        prof = load_profile(profile)
    except FileNotFoundError:
        return None
    raw_cfg = prof.get("cubit_config", {})
    if not isinstance(raw_cfg, dict):
        return None
    filtered = {k: v for k, v in raw_cfg.items() if k in _VALID_SCHED_CONFIG_KEYS}
    # Normalize boolean flag_rule in profile TOML to cubit string mode ("1"/"0")
    if isinstance(filtered.get("flag_rule"), bool):
        filtered["flag_rule"] = "1" if filtered["flag_rule"] else "0"
    if not filtered:
        return None
    return PortfolioEntry(
        name=f"profile_{profile}",
        arch=canonical_arch(arch),
        config=filtered,
        ra_mode="orig",
        description=f"Profile preset from rules/profiles/{profile}.toml",
        tags=("profile",),
    )


# ---------------------------------------------------------------------------
# Named GLM-5.4 Tuning Portfolios & Profiles (SM120a Decode & B300 SM103a)
# ---------------------------------------------------------------------------

GLM54_PROFILES: tuple[str, ...] = ("glm54-sm120-decode", "glm54-sm103a")

# Live SM120 silicon findings (Swarm-6A & Swarm-6B):
# - Routed MoE (> 128 MiB across 28 loop layers): l2-policy:evict-first (l2ef) on BOTH
#   Cycle-0 and Cycle-1 (-28.6 us loop win, 2.18x-3.32x 48 MiB KV protection).
# - Compact looped weights <= 128 MiB ONLY: reserve l2-policy:evict-normal (l2norm).
# - Multi-pass / shared-L2 workloads (e.g. DSA MQA Q16, batched MLA T64): l2-policy OFF.
# - Serial single-CTA latency chains (e.g. DSA FP32 Top-K): l2-policy OFF AND sm120-port-balance OFF.
_GLM54_SM120_PHASE_L2: dict[str, str] = {
    "prelude": "l2-policy:evict-first",
    "coda": "l2-policy:evict-first",
    "cycle-0": "l2-policy:evict-first",
    "cycle0": "l2-policy:evict-first",
    "cycle-1": "l2-policy:evict-first",
    "cycle1": "l2-policy:evict-first",
    "streaming": "l2-policy:evict-first",
    "single-pass": "l2-policy:evict-first",
    "routed-moe": "l2-policy:evict-first",
    # Strictly reserved for compact looped weights <= 128 MiB:
    "compact-loop": "l2-policy:evict-normal",
    "compact-weights": "l2-policy:evict-normal",
    "hot-experts": "l2-policy:evict-normal",
    # Multi-pass / shared-L2 (l2-policy OFF):
    "multi-pass": "",
    "shared-l2": "",
    # Serial single-CTA latency chains (l2-policy OFF & sm120-port-balance OFF):
    "serial-latency": "",
    "single-cta-latency": "",
}

_GLM54_SM120_NO_PORT_BALANCE_PHASES = frozenset({"serial-latency", "single-cta-latency"})


@dataclass(frozen=True)
class Glm54Profile:
    """Named GLM-5.4 optimization profile uniting rewrite passes and Stage 1 ``SchedConfig`` arms."""

    name: str
    arch: str
    passes: tuple[str, ...]
    cubit_config: dict[str, Any]
    entries: tuple[PortfolioEntry, ...]
    keep_barriers: bool = False
    phase: str | None = None
    l2_policy: str = ""
    phase_l2_policies: dict[str, str] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "passes": list(self.passes),
            "cubit_config": dict(self.cubit_config),
            "keep_barriers": self.keep_barriers,
            "phase": self.phase,
            "l2_policy": self.l2_policy,
            "phase_l2_policies": dict(self.phase_l2_policies),
            "description": self.description,
            "entries": [e.to_dict() for e in self.entries],
        }


def _normalize_glm54_profile_key(name: str, phase: str | None = None) -> tuple[str, str | None] | None:
    """Normalize aliases for ``glm54-sm120-decode`` (with optional ``:phase``) and ``glm54-sm103a``."""
    raw = name.strip().lower()
    inline_phase: str | None = None
    if ":" in raw:
        raw, inline_phase = raw.split(":", 1)
        raw = raw.strip()
        inline_phase = inline_phase.strip() or None
    eff_phase = phase.strip().lower() if phase else inline_phase
    key = raw.replace("_", "-")
    if key in ("glm54-sm120-decode", "glm54-sm120a-decode", "glm54-sm120", "glm54-sm120a"):
        return ("glm54-sm120-decode", eff_phase)
    if key in ("glm54-sm103a", "glm54-sm103", "glm54-b300"):
        return ("glm54-sm103a", eff_phase)
    return None


def _glm54_sm120_decode_entries() -> tuple[PortfolioEntry, ...]:
    base_v5: dict[str, Any] = {
        "sync_classes": True,
        "wait_policy": True,
        "sm120_preset": "1",
        "sb_sm120": "v5",
        "sched2": True,
        "sched2_lat": "sm120",
        "sched2_memstall": "table",
        "sched2_lower": True,
    }
    return (
        PortfolioEntry(
            name="glm54_sm120_decode_v5_dealias_alu",
            arch="sm_120",
            config={**base_v5, "sb_dealias": True, "flag_rule": "alu"},
            ra_mode="orig",
            description="GLM-5.4 SM120a decode: preset=1 + sb_sm120=v5 + sb_dealias + flag_rule=alu",
            tags=("glm54", "profile", "llm", "decode", "preset"),
        ),
        PortfolioEntry(
            name="glm54_sm120_decode_v5_load_cover1",
            arch="sm_120",
            config={**base_v5, "load_cover": "1", "sb_dealias": True},
            ra_mode="orig",
            description="GLM-5.4 SM120a decode: preset=1 + sb_sm120=v5 + load_cover=1 + sb_dealias",
            tags=("glm54", "profile", "llm", "decode", "mem"),
        ),
        PortfolioEntry(
            name="glm54_sm120_decode_tier2_v5",
            arch="sm_120",
            config={**base_v5, "sched_tier2": True, "flag_rule": "alu"},
            ra_mode="orig",
            description="GLM-5.4 SM120a decode: Tier-2 load-hoisting + preset=1 + v5 + flag_rule=alu",
            tags=("glm54", "profile", "llm", "decode", "tier2"),
        ),
        PortfolioEntry(
            name="glm54_sm120_decode_keep_sb_alu",
            arch="sm_120",
            config={
                "keep_barriers": True,
                "sync_classes": True,
                "sched2": True,
                "sched2_lat": "sm120",
                "sched2_memstall": "table",
                "sched2_lower": True,
                "flag_rule": "alu",
            },
            ra_mode="orig",
            description="GLM-5.4 SM120a decode barrier-preserving arm (keep_barriers=True + flag_rule=alu)",
            tags=("glm54", "profile", "llm", "decode", "keep_barriers"),
        ),
    )


def _glm54_sm103a_entries() -> tuple[PortfolioEntry, ...]:
    keep_sb_base: dict[str, Any] = {
        "keep_barriers": True,
        "sync_classes": True,
        "sched2": True,
        "sched2_lat": "sm103a",
        "sched2_memstall": "table",
    }
    return (
        PortfolioEntry(
            name="glm54_sm103a_keep_sb_lower_alu",
            arch="sm_103a",
            config={**keep_sb_base, "sched2_lower": True, "flag_rule": "alu"},
            ra_mode="orig",
            description="GLM-5.4 B300 (SM103a): keep_barriers=True + Mode A + sched2_lower + flag_rule=alu",
            tags=("glm54", "profile", "b300", "keep_barriers", "attn"),
        ),
        PortfolioEntry(
            name="glm54_sm103a_keep_sb_lower",
            arch="sm_103a",
            config={**keep_sb_base, "sched2_lower": True},
            ra_mode="orig",
            description="GLM-5.4 B300 (SM103a): keep_barriers=True + Mode A + sched2_lower",
            tags=("glm54", "profile", "b300", "keep_barriers", "baseline"),
        ),
        PortfolioEntry(
            name="glm54_sm103a_keep_sb_tensor_auto",
            arch="sm_103a",
            config={
                **keep_sb_base,
                "sched2_lower": True,
                "sched2_pace": "tensor",
                "tensor_yield": "auto",
            },
            ra_mode="orig",
            description="GLM-5.4 B300 (SM103a): keep_barriers=True + tcgen05 tensor pacing + tensor_yield=auto",
            tags=("glm54", "profile", "b300", "keep_barriers", "mma"),
        ),
        PortfolioEntry(
            name="glm54_sm103a_keep_sb_safe",
            arch="sm_103a",
            config={**keep_sb_base, "sched2_lower": False, "flag_rule": "1"},
            ra_mode="orig",
            description="GLM-5.4 B300 (SM103a): conservative keep_barriers=True + flag_rule=1 (no stall lowering)",
            tags=("glm54", "profile", "b300", "keep_barriers", "safe"),
        ),
    )


def glm54_profile(name: str, *, phase: str | None = None) -> Glm54Profile:
    """Resolve a named GLM-5.4 optimization profile (``glm54-sm120-decode`` or ``glm54-sm103a``).

    For ``glm54-sm120-decode``, ``phase`` selects the live SM120 silicon-validated policy
    (Swarm-6A & Swarm-6B):
    - ``"prelude"``, ``"coda"``, ``"cycle-0"``, ``"cycle-1"``, ``"streaming"``, ``"single-pass"``,
      ``"routed-moe"`` (default): ``l2-policy:evict-first`` ON & ``sm120-port-balance`` ON
      (routed MoE > 128 MiB across 28 loop layers uses ``l2ef`` on BOTH Cycle-0 & Cycle-1:
      -28.6 us loop win, 2.18x-3.32x 48 MiB KV protection).
    - ``"compact-loop"`` / ``"compact-weights"`` / ``"hot-experts"``: ``l2-policy:evict-normal``
      strictly for compact looped weights ``<= 128 MiB``.
    - ``"multi-pass"`` / ``"shared-l2"``: ``l2-policy`` OFF, ``sm120-port-balance`` ON.
    - ``"serial-latency"`` / ``"single-cta-latency"``: ``l2-policy`` OFF AND ``sm120-port-balance`` OFF.
    """
    norm = _normalize_glm54_profile_key(name, phase=phase)
    if norm is None:
        valid = ", ".join(GLM54_PROFILES)
        raise KeyError(f"Unknown GLM-5.4 profile `{name}`; expected one of: {valid}")

    canon_name, eff_phase = norm
    if canon_name == "glm54-sm120-decode":
        resolved_phase = (eff_phase or "prelude").replace("_", "-")
        if resolved_phase not in _GLM54_SM120_PHASE_L2:
            valid_phases = ", ".join(
                sorted(
                    {
                        "prelude",
                        "coda",
                        "cycle-0",
                        "cycle-1",
                        "streaming",
                        "single-pass",
                        "routed-moe",
                        "compact-loop",
                        "compact-weights",
                        "hot-experts",
                        "multi-pass",
                        "shared-l2",
                        "serial-latency",
                        "single-cta-latency",
                    }
                )
            )
            raise ValueError(
                f"Unsupported glm54-sm120-decode phase `{eff_phase}`; expected one of: {valid_phases}"
            )
        l2_pass = _GLM54_SM120_PHASE_L2[resolved_phase]
        pass_list: list[str] = []
        if resolved_phase not in _GLM54_SM120_NO_PORT_BALANCE_PHASES:
            pass_list.append("sm120-port-balance")
        pass_list.extend(
            [
                "reuse-inject",
                "sb-balance",
                "sm120-shfl-ffma-y0",
            ]
        )
        if l2_pass:
            pass_list.append(l2_pass)
        pass_list.extend(
            [
                "fhfma-peephole",
                "pc128-loop-align",
            ]
        )
        passes = tuple(pass_list)
        entries = _glm54_sm120_decode_entries()
        return Glm54Profile(
            name="glm54-sm120-decode",
            arch="sm_120",
            passes=passes,
            cubit_config=dict(entries[0].config),
            entries=entries,
            keep_barriers=False,
            phase=resolved_phase,
            l2_policy=l2_pass,
            phase_l2_policies={
                "prelude": "l2-policy:evict-first",
                "coda": "l2-policy:evict-first",
                "cycle-0": "l2-policy:evict-first",
                "cycle-1": "l2-policy:evict-first",
                "streaming": "l2-policy:evict-first",
                "compact-loop": "l2-policy:evict-normal",
                "multi-pass": "",
                "serial-latency": "",
            },
            description=(
                "GLM-5.4 SM120a decode portfolio grounded in live GB202 silicon "
                "(l2ef on BOTH Cycle-0 & Cycle-1 for >128 MiB routed MoE [-28.6 us loop win, "
                "2.18x-3.32x 48 MiB KV protection]; l2norm strictly for <=128 MiB compact looped "
                "weights; l2-policy OFF for multi-pass/shared-L2; l2-policy & sm120-port-balance "
                "OFF for serial single-CTA latency chains)."
            ),
        )

    # canon_name == "glm54-sm103a"
    passes_103 = (
        "b300-stsm-x2-split",
        "b300-bra-s04",
        "l2-policy:ltc64b",
        "sb-balance",
        "b300-ffma2-ur",
    )
    entries_103 = _glm54_sm103a_entries()
    return Glm54Profile(
        name="glm54-sm103a",
        arch="sm_103a",
        passes=passes_103,
        cubit_config=dict(entries_103[0].config),
        entries=entries_103,
        keep_barriers=True,
        phase=eff_phase,
        l2_policy="l2-policy:ltc64b",
        phase_l2_policies={},
        description=(
            "GLM-5.4 B300 (SM103a) portfolio (Q_hw=14 STS.128->2xSTS.64 split, BRA>=S04 "
            "wrong-path guard, L2::LTC64B shrink, 54-op SB striping, FFMA2 UR RF-wall lift, "
            "and strict keep_barriers=True scoreboard preservation)."
        ),
    )


def build_portfolio(
    arch: str,
    profile: str | None = None,
    *,
    include_ra_variants: bool = True,
) -> list[PortfolioEntry]:
    """Build a silicon-grounded ``SchedConfig`` (+ RA) portfolio for ``arch``."""
    canon = canonical_arch(arch)
    if canon in SM103A_FAMILY:
        entries = _sm103a_portfolio()
    elif canon in SM120_FAMILY or canon in ("auto", "unknown"):
        entries = _sm120_portfolio()
    else:
        entries = _sm103a_portfolio()

    if not include_ra_variants:
        entries = [e for e in entries if e.ra_mode == "orig"]

    if profile:
        glm_norm = _normalize_glm54_profile_key(profile)
        if glm_norm is not None:
            gp = glm54_profile(profile)
            if gp.keep_barriers:
                entries = [e for e in entries if e.config.get("keep_barriers")]
            seen_names = {e.name for e in gp.entries}
            entries = [*gp.entries, *(e for e in entries if e.name not in seen_names)]
        else:
            prof_e = _profile_entry(canon, profile)
            if prof_e is not None:
                entries = [prof_e, *entries]

    return entries


def _apply_ra_variant(
    bridge: CubitBridge,
    sass_text: str,
    ra_mode: str,
    arch: str,
) -> str | None:
    """Apply requested RA variant (`orig` / `ra_full` / `ra_no_share`); returns None if unsupported."""
    if ra_mode == "orig":
        return sass_text
    if ra_mode == "ra_full":
        if not bridge.has_func("ra_full"):
            return None
        ra_target = "sm120" if canonical_arch(arch) in ("sm_120", "sm_121a") else None
        try:
            out_text, reps = bridge.ra_full(
                sass_text,
                arch=arch,
                target=ra_target,
                allow_uninit_entry=(ra_target is not None),
            )
            # Tighten .regcount to the legal 8-register granule matching watermark + 2 shadow regs
            if reps and isinstance(reps[0].get("full"), dict):
                wm = reps[0]["full"].get("r_watermark")
                if wm is not None:
                    new_rc = ((max(1, int(wm)) + 2 + 7) // 8) * 8
                    m_rc = re.search(r"^(\s*\.regcount\s+)(\d+)\b", out_text, re.MULTILINE)
                    if m_rc and new_rc < int(m_rc.group(2)):
                        out_text = re.sub(
                            r"^(\s*\.regcount\s+)\d+\b",
                            rf"\g<1>{new_rc}",
                            out_text,
                            count=1,
                            flags=re.MULTILINE,
                        )
            return out_text
        except Exception:
            return None
    if ra_mode == "ra_no_share":
        ra_target = "sm120" if canonical_arch(arch) in ("sm_120", "sm_121a") else None
        # Prefer in-memory PyO3 ra_full with explicit SM120 target + no_share=True
        if bridge.has_func("ra_full"):
            try:
                out_text, _reps = bridge.ra_full(
                    sass_text,
                    arch=arch,
                    target=ra_target,
                    no_share=True,
                    allow_uninit_entry=(ra_target is not None),
                )
                return out_text
            except TypeError:
                pass
            except Exception:
                return None
        cli = bridge._find_cli_binary()
        if cli is not None:
            with tempfile.TemporaryDirectory(prefix="sasskit_ra_") as tmpdir:
                in_p = Path(tmpdir) / "in.sass"
                out_p = Path(tmpdir) / "out.sass"
                in_p.write_text(sass_text, encoding="utf-8")
                env = dict(os.environ)
                env["CUBIT_TABLE"] = table_spec_for_arch(arch)
                cmd = [cli, "ra", "--mode", "full", "--no-share"]
                if ra_target is not None:
                    cmd.extend(["--target", ra_target, "--allow-uninit-entry"])
                cmd.extend([str(in_p), "-o", str(out_p)])
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30.0,
                    check=False,
                )
                if proc.returncode == 0 and out_p.is_file():
                    return out_p.read_text(encoding="utf-8")
        return None
    return None


def _repair_rd8_p0_ctrl_words(frozen_sass: str, arch: str, kernel_name: str) -> str | None:
    """Deterministically repair post-scheduler RD8 P0 control-word hazards (R2UR Y=0/floor, DEPBAR S>=4, Wx:Y:S01).

    Applied ONLY to freshly scheduled frozen SASS that tripped ``COM-014`` in Gate 1, and
    the repaired output MUST re-pass the full fail-closed Gate 0 + Gate 1 oracle.
    """
    from dataclasses import replace as _dc_replace

    from sasskit.audit.engine import AuditContext
    from sasskit.audit.rules_common import rule_com_014_scoreboard_arm_and_depbar
    from sasskit.ir.model import parse_frozen_sass
    from sasskit.rewrite.pipeline import locate_insn_lines, replace_insn_ctrl

    ks = parse_frozen_sass(frozen_sass, arch=arch)
    target = next((k for k in ks if k.name == kernel_name), ks[0] if ks else None)
    if target is None or not target.insns:
        return None

    findings = rule_com_014_scoreboard_arm_and_depbar(AuditContext(kernel=target, arch=arch, laws={}))
    if not findings:
        return None

    lines = frozen_sass.splitlines()
    had_nl = frozen_sass.endswith("\n")
    insn_lines = locate_insn_lines(frozen_sass)
    if len(insn_lines) < len(target.insns):
        return None

    changed = False
    for f in findings:
        kind = str(f.metadata.get("kind", ""))
        if kind == "r2ur_stall_hazard":
            for h in f.metadata.get("hazards", ()):
                idx = int(h["r2ur_idx"])
                if not (0 <= idx < len(target.insns)):
                    continue
                ins = target.insns[idx]
                if ins.ctrl is None:
                    continue
                need_add = max(0, int(h.get("required_cycles", 12)) - int(h.get("have_cycles", 0)))
                new_st = min(15, ins.ctrl.stall + need_add)
                req_y0 = bool(h.get("require_y0", False)) or new_st >= 12
                new_y = False if req_y0 else ins.ctrl.yield_flag
                if new_st != ins.ctrl.stall or new_y != ins.ctrl.yield_flag:
                    new_ctrl = _dc_replace(ins.ctrl, stall=new_st, yield_flag=new_y)
                    lines[insn_lines[idx]] = replace_insn_ctrl(lines[insn_lines[idx]], new_ctrl)
                    changed = True
        elif kind == "depbar_stall_lt4":
            for idx in f.insn_indices:
                if not (0 <= idx < len(target.insns)):
                    continue
                ins = target.insns[idx]
                if ins.ctrl is not None and ins.ctrl.stall < 4:
                    new_ctrl = _dc_replace(ins.ctrl, stall=4)
                    lines[insn_lines[idx]] = replace_insn_ctrl(lines[insn_lines[idx]], new_ctrl)
                    changed = True
        elif kind == "wx_y_s01_to_bx":
            for idx in f.insn_indices:
                if not (0 <= idx < len(target.insns)):
                    continue
                ins = target.insns[idx]
                if ins.ctrl is not None and ins.ctrl.yield_flag and ins.ctrl.stall == 1:
                    # RD8 Front T C8 certified cure: [Wx:-:S01] (100% pass, 0 extra stalls)
                    new_ctrl = _dc_replace(ins.ctrl, yield_flag=False)
                    lines[insn_lines[idx]] = replace_insn_ctrl(lines[insn_lines[idx]], new_ctrl)
                    changed = True

    if not changed:
        return None
    return "\n".join(lines) + ("\n" if had_nl else "")


def run_portfolio_search(
    funnel: CertificationFunnel,
    seed_sass: str,
    arch: str,
    *,
    entries: list[PortfolioEntry] | None = None,
    profile: str | None = None,
    max_workers: int = 8,
    top_k: int = 8,
    standalone: bool = False,
    allow_regcount_change: bool = False,
    allow_stale_metadata: bool = False,
    max_regression_pct: float = 5.0,
    include_ra_variants: bool = True,
    keep_indices: set[int] | None = None,
    keep_opcodes: set[str] | None = None,
    cell_rows_path: str | None = None,
) -> list[PortfolioCandidate]:
    """Run thread-parallel Stage 1 portfolio search across ``SchedConfig`` + RA variants.

    Exploits ``cubit``'s GIL-released thread-local ``SchedConfig`` via ``ThreadPoolExecutor``,
    deduplicates by ``text_sha256`` in Gate 2, enforces Gate 0 + Gate 1 (``legality_diff == 0``),
    and returns up to ``top_k`` passing candidates sorted by lowest cost-model score.
    """
    canon = canonical_arch(arch)
    # Ensure ISA table is activated on main thread before parallel workers launch
    funnel.bridge.select_table(canon)

    has_opaque_raw = "__raw__" in seed_sass.lower()
    if has_opaque_raw:
        logger.warning(
            "Opaque __raw__ instructions detected in %s: running all portfolio candidates "
            "through Gate 1 fail-closed barrier/order invariance guard (barrier-reallocating "
            "candidates will be rejected).",
            funnel.kernel_name,
        )

    portfolio = (
        list(entries)
        if entries is not None
        else build_portfolio(canon, profile=profile, include_ra_variants=include_ra_variants)
    )
    has_frozen_ctrl = "[B" in seed_sass and ":S" in seed_sass
    has_warp_mma = bool(re.search(r"\b(?:HMMA|QMMA|IMMA|DMMA)\b", seed_sass))
    if entries is None and not has_warp_mma:
        portfolio = [e for e in portfolio if "mma_only" not in e.tags]
    if entries is None and not has_frozen_ctrl:
        portfolio = [e for e in portfolio if not e.config.get("keep_barriers")]

    # Warp-specialized / TMEM / mbarrier / __raw__ sm_103a guard: NEVER blindly strip
    # [B:R:W] barriers across cross-warp SYNCS/UTCHMMA/UTCQMMA/USETMAXREG/LDTM/STTM chains!
    is_ws_sm103a = (
        canon in SM103A_FAMILY and has_frozen_ctrl and is_sm103a_warp_specialized(seed_sass)
    )
    if entries is None and is_ws_sm103a:
        keep_entries = [e for e in portfolio if e.config.get("keep_barriers")]
        if keep_entries:
            logger.info(
                "Warp-specialized / __raw__ sm_103a kernel detected (%s): restricting Stage 1 "
                "portfolio to %d keep_barriers=True arm(s) (preserving ptxas [B:R:W] scoreboards).",
                funnel.kernel_name,
                len(keep_entries),
            )
            portfolio = keep_entries

    needs_unfrozen = any(
        not (e.config.get("keep_barriers") and e.ra_mode == "orig") for e in portfolio
    )
    unfrozen_base = (
        strip_control_codes(
            seed_sass,
            keep_indices=keep_indices,
            keep_opcodes=keep_opcodes,
        )
        if needs_unfrozen
        else seed_sass
    )

    # Pre-compute RA variants once on main thread (deduplicated across entries)
    ra_cache: dict[str, str | None] = {"orig": unfrozen_base}
    for e in portfolio:
        if e.ra_mode not in ra_cache:
            ra_cache[e.ra_mode] = _apply_ra_variant(funnel.bridge, unfrozen_base, e.ra_mode, canon)

    def _eval_entry(
        entry: PortfolioEntry,
    ) -> tuple[PortfolioCandidate | None, tuple[str, str, str, bool] | None]:
        if entry.config.get("keep_barriers") and entry.ra_mode == "orig":
            cand_sass = seed_sass
        else:
            cand_sass = ra_cache.get(entry.ra_mode)
        if cand_sass is None:
            return None, (entry.name, "ra_variant", f"RA mode {entry.ra_mode!r} unavailable", False)
        cfg = dict(entry.config)
        if cell_rows_path:
            cfg["cell_rows"] = cell_rows_path
        allow_reg = allow_regcount_change or (entry.ra_mode != "orig")
        cert, cubin_bytes = funnel.evaluate_cpu_gates(
            cand_sass,
            config=cfg,
            candidate_id=entry.name,
            allow_regcount_change=allow_reg,
            allow_stale_metadata=allow_stale_metadata,
            standalone=standalone,
            max_regression_pct=max_regression_pct,
            deduplicate=True,
        )
        if not cert.accepted or cubin_bytes is None:
            failed = next((g for g in cert.gates if not g.ok), None)
            # If cubit's scheduler passed Gate 0 + legality_diff but tripped RD8 P0 COM-014
            # (e.g. R2UR Y=1 instead of Y=0 on Stage-0 consumer), repair deterministically
            # and re-verify through the full fail-closed Gate 0 + Gate 1 oracle!
            if (
                failed is not None
                and failed.gate == "gate1_legality"
                and failed.metrics.get("rd8_p0_regressions")
                and cert.text_sha256
            ):
                bad_frozen = funnel.get_cached_frozen_sass(cert.text_sha256)
                if bad_frozen:
                    repaired = _repair_rd8_p0_ctrl_words(bad_frozen, canon, funnel.kernel_name)
                    if repaired is not None:
                        cert2, cubin2 = funnel.evaluate_cpu_gates(
                            repaired,
                            config=None,
                            candidate_id=entry.name,
                            allow_regcount_change=allow_reg,
                            allow_stale_metadata=allow_stale_metadata,
                            standalone=standalone,
                            max_regression_pct=max_regression_pct,
                            deduplicate=True,
                        )
                        if cert2.accepted and cubin2 is not None:
                            cert, cubin_bytes, cand_sass = cert2, cubin2, repaired
                            failed = None
            if not cert.accepted or cubin_bytes is None:
                if failed is not None:
                    return None, (
                        entry.name,
                        failed.gate,
                        failed.detail,
                        bool(failed.metrics.get("opaque_raw_barrier_change", False)),
                    )
                return None, (entry.name, "unknown", "candidate rejected", False)

        # Defense-in-depth fail-closed check for kernels containing opaque __raw__ words
        if has_opaque_raw:
            g1 = next((g for g in cert.gates if g.gate == "gate1_legality"), None)
            if g1 is None or not g1.ok or g1.metrics.get("opaque_raw_barrier_change", False):
                detail = g1.detail if g1 is not None else "missing gate1_legality result"
                return None, (entry.name, "gate1_legality", detail, True)

        frozen = funnel.get_cached_frozen_sass(cert.text_sha256)
        return (
            PortfolioCandidate(
                entry=entry,
                cert=cert,
                cubin_bytes=cubin_bytes,
                sass_text=cand_sass,
                frozen_sass=frozen,
            ),
            None,
        )

    workers = max(1, min(int(max_workers), len(portfolio) or 1))
    passing: list[PortfolioCandidate] = []
    rejections: list[tuple[str, str, str, bool]] = []
    if workers == 1:
        for entry in portfolio:
            res, rej = _eval_entry(entry)
            if res is not None:
                passing.append(res)
            elif rej is not None:
                rejections.append(rej)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_eval_entry, entry) for entry in portfolio]
            for fut in concurrent.futures.as_completed(futs):
                res, rej = fut.result()
                if res is not None:
                    passing.append(res)
                elif rej is not None:
                    rejections.append(rej)

    if has_opaque_raw and rejections:
        raw_barrier_rejs = [r for r in rejections if r[3]]
        for name, gate, detail, _is_raw_rej in sorted(rejections):
            logger.info("Portfolio candidate %s rejected at %s: %s", name, gate, detail)
        logger.warning(
            "Opaque __raw__ guard for %s: %d/%d portfolio candidate(s) rejected "
            "(%d for barrier/order changes), %d passed.",
            funnel.kernel_name,
            len(rejections),
            len(portfolio),
            len(raw_barrier_rejs),
            len(passing),
        )

    # Sort deterministically by lowest cost_cand, then entry name
    passing.sort(
        key=lambda c: (
            c.cert.cost_cand if c.cert.cost_cand is not None else float("inf"),
            c.entry.name,
        )
    )
    return passing[: max(1, int(top_k))]
