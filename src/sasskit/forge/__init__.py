"""`sasskit.forge` v2 — Symbolic SASS extraction, register allocation, and audit-guided loop."""

from sasskit.forge.extract import (
    FORGE_LOOP_BEGIN,
    FORGE_LOOP_END,
    HotLoopContract,
    extract_hot_loop_contract,
    inject_loop_into_template,
)
from sasskit.forge.loop import (
    ForgeEngineV2,
    ForgeIteration,
    ForgeResult,
    format_audit_feedback,
)
from sasskit.forge.symbolic import (
    MAX_SYMBOLIC_GPR,
    MAX_SYMBOLIC_P,
    MAX_SYMBOLIC_UP,
    MAX_SYMBOLIC_UR,
    SymbolicCompileResult,
    SymbolicRegs,
    SymReg,
    compile_symbolic_sass,
)

__all__ = [
    "FORGE_LOOP_BEGIN",
    "FORGE_LOOP_END",
    "ForgeEngineV2",
    "ForgeIteration",
    "ForgeResult",
    "HotLoopContract",
    "MAX_SYMBOLIC_GPR",
    "MAX_SYMBOLIC_P",
    "MAX_SYMBOLIC_UP",
    "MAX_SYMBOLIC_UR",
    "SymReg",
    "SymbolicCompileResult",
    "SymbolicRegs",
    "compile_symbolic_sass",
    "extract_hot_loop_contract",
    "format_audit_feedback",
    "inject_loop_into_template",
]
