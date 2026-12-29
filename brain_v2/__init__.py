"""BrainV2 (SleepDeltaNet): scalable chunkwise Gated DeltaNet + macro-sleep DG-MoE architecture."""

from brain_v2.config import (
    V2_MODEL_KEYS,
    BrainV2Config,
    get_tier_config,
)
from brain_v2.models import (
    BrainV2SleepDeltaNet,
    HybridGatedDeltaNet,
    TransformerPP,
    build_v2_model,
    count_trainable_params,
    measure_state_bytes,
)

__all__ = [
    "V2_MODEL_KEYS",
    "BrainV2Config",
    "get_tier_config",
    "TransformerPP",
    "HybridGatedDeltaNet",
    "BrainV2SleepDeltaNet",
    "build_v2_model",
    "count_trainable_params",
    "measure_state_bytes",
]
