"""4-Gate Certification Funnel, correctness oracle, and local AB/BA harnesses."""

from sasskit.certify.bench_local import (
    AbbaResult,
    BenchExecutor,
    CudaDriverBenchExecutor,
    CudaDriverError,
    KernelArg,
    SubprocessBenchExecutor,
    evaluate_abba_pairs,
    parse_bench_stdout,
)
from sasskit.certify.correctness import (
    CorrectnessResult,
    find_compute_sanitizer,
    run_memcheck,
    sha256_hex,
    verify_buffers,
    verify_determinism,
)
from sasskit.certify.funnel import (
    CandidateCert,
    CertificationFunnel,
    GateResult,
    score_kernel_ir_cost,
    score_sass_cost,
)

__all__ = [
    "AbbaResult",
    "BenchExecutor",
    "CandidateCert",
    "CertificationFunnel",
    "CorrectnessResult",
    "CudaDriverBenchExecutor",
    "CudaDriverError",
    "GateResult",
    "KernelArg",
    "SubprocessBenchExecutor",
    "evaluate_abba_pairs",
    "find_compute_sanitizer",
    "parse_bench_stdout",
    "run_memcheck",
    "score_kernel_ir_cost",
    "score_sass_cost",
    "sha256_hex",
    "verify_buffers",
    "verify_determinism",
]
