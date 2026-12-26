"""Deterministic SASS->SASS rewrite passes and fail-closed :class:`RewritePipeline`."""

from sasskit.rewrite.b300_bra_s04 import B300BraS04Pass
from sasskit.rewrite.b300_credux import B300CreduxPass
from sasskit.rewrite.b300_ffma2_ur import B300Ffma2UrPass
from sasskit.rewrite.b300_lds_addr_war import B300LdsAddrWarPass
from sasskit.rewrite.b300_ldtm_stat_max import B300LdtmStatMaxPass
from sasskit.rewrite.b300_stsm_x2_split import B300StsmX2SplitPass
from sasskit.rewrite.bank_parity import BankParityPass
from sasskit.rewrite.coexec_polite import CoexecPolitePass
from sasskit.rewrite.fhfma_peephole import FhfmaPeepholePass
from sasskit.rewrite.l2_policy import L2PolicyPass
from sasskit.rewrite.ldcu_offload import LdcuOffloadPass
from sasskit.rewrite.pc128_loop_align import Pc128LoopAlignPass
from sasskit.rewrite.pipeline import (
    GLM54_PROFILE_PASSES,
    PASS_REGISTRY,
    PipelineResult,
    RewritePass,
    RewritePipeline,
    RewriteResult,
    Site,
    get_pass,
    glm54_profile_passes,
    register_pass,
    scavenge_nops_before_insn,
    scavenge_or_insert_before_insn,
)
from sasskit.rewrite.pred_to_bra import PredToBraPass
from sasskit.rewrite.reg_rescue import RegRescuePass
from sasskit.rewrite.reuse_inject import ReuseInjectPass
from sasskit.rewrite.sb_balance import SbBalancePass
from sasskit.rewrite.sm120_port_balance import Sm120PortBalancePass
from sasskit.rewrite.sm120_shfl_ffma_y0 import Sm120ShflFfmaY0Pass
from sasskit.rewrite.udp_offload import UdpOffloadPass
from sasskit.rewrite.ws_yield_polarize import WsYieldPolarizePass

__all__ = [
    "B300BraS04Pass",
    "B300CreduxPass",
    "B300Ffma2UrPass",
    "B300LdsAddrWarPass",
    "B300LdtmStatMaxPass",
    "B300StsmX2SplitPass",
    "BankParityPass",
    "CoexecPolitePass",
    "FhfmaPeepholePass",
    "GLM54_PROFILE_PASSES",
    "L2PolicyPass",
    "LdcuOffloadPass",
    "PASS_REGISTRY",
    "Pc128LoopAlignPass",
    "PipelineResult",
    "PredToBraPass",
    "RegRescuePass",
    "ReuseInjectPass",
    "RewritePass",
    "RewritePipeline",
    "RewriteResult",
    "SbBalancePass",
    "Site",
    "Sm120PortBalancePass",
    "Sm120ShflFfmaY0Pass",
    "UdpOffloadPass",
    "WsYieldPolarizePass",
    "get_pass",
    "glm54_profile_passes",
    "register_pass",
    "scavenge_nops_before_insn",
    "scavenge_or_insert_before_insn",
]
