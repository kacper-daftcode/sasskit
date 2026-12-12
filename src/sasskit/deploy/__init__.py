"""`sasskit.deploy` — Fleet Watch telemetry queue and Day-1 `nvl-harvest` onboarding."""

from sasskit.deploy.fleet_watch import (
    FLIGHT_ENTRY_FMT,
    FLIGHT_ENTRY_SIZE,
    NVL_FE_CANARY_OK,
    NVL_FE_PREEMPT_TRAIN,
    NVL_FE_RCU_SWAP,
    NVL_FE_TILE_DONE,
    NVL_FE_WAVE_START,
    NVL_FLIGHT_RING_CAP,
    CapturedKernelHotspot,
    FleetWatcher,
    FleetWorkItem,
    OpHotspot,
)
from sasskit.deploy.harvest import (
    HarvestIntegrityError,
    HarvestProfile,
    compute_profile_sha256,
    derive_arch_laws,
    load_harvest_profile,
    render_laws_toml,
)

__all__ = [
    "CapturedKernelHotspot",
    "FLIGHT_ENTRY_FMT",
    "FLIGHT_ENTRY_SIZE",
    "FleetWatcher",
    "FleetWorkItem",
    "HarvestIntegrityError",
    "HarvestProfile",
    "NVL_FE_CANARY_OK",
    "NVL_FE_PREEMPT_TRAIN",
    "NVL_FE_RCU_SWAP",
    "NVL_FE_TILE_DONE",
    "NVL_FE_WAVE_START",
    "NVL_FLIGHT_RING_CAP",
    "OpHotspot",
    "compute_profile_sha256",
    "derive_arch_laws",
    "load_harvest_profile",
    "render_laws_toml",
]
