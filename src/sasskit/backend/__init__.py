"""Backend adapters for `cubit` PyO3 v2 and binary fatbin/ELF containers."""

from sasskit.backend.cubit_bridge import (
    CubitBridge,
    CubitUnavailableError,
    canonical_arch,
    table_spec_for_arch,
)
from sasskit.backend.fatbin import (
    ExtractedCubin,
    FatbinDecompressionError,
    FatbinError,
    detect_cubin_arch,
    extract_cubins,
)

__all__ = [
    "CubitBridge",
    "CubitUnavailableError",
    "ExtractedCubin",
    "FatbinDecompressionError",
    "FatbinError",
    "canonical_arch",
    "detect_cubin_arch",
    "extract_cubins",
    "table_spec_for_arch",
]
