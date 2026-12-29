"""Stage 13: True Dual-Process Brain (System 1 HybridGatedDeltaNet + System 2 Raw-Text Wake-Sleep)."""

from brain_dual.raw_text_arena import (
    RawTextBundle,
    RawTextEpisode,
    answers_equal_named,
    generate_raw_text_bundle,
    generate_raw_text_episode,
    index_answer_to_named,
    verify_raw_text_disjointness,
)
from brain_dual.grounder import GroundingReport, RawTextGrounder
from brain_dual.dual_brain import DualProcessBrain, MetacognitiveRouter, System1Cortex

__all__ = [
    "RawTextEpisode",
    "RawTextBundle",
    "generate_raw_text_episode",
    "generate_raw_text_bundle",
    "index_answer_to_named",
    "answers_equal_named",
    "verify_raw_text_disjointness",
    "GroundingReport",
    "RawTextGrounder",
    "System1Cortex",
    "MetacognitiveRouter",
    "DualProcessBrain",
]
