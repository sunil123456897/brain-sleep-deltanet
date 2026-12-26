"""Lazy model registry for Stage-1 Continual Brain Architecture Tournament."""

from __future__ import annotations

import importlib
from typing import Any

from common import BaseBrainModel, BaseLMBrainModel, BaseProseBrainModel

MODEL_KEYS: tuple[str, ...] = (
    "ctrl0_swa",
    "ctrl1_fullctx",
    "ctrl2_online_lora",
    "cand1_lact_titans",
    "cand2_hope_cms",
    "cand3_cmu_sleep",
    "cand4_sleepgate",
    "cand5_google_sleep_hicl",
    "cand6_cmm_bdh",
    "cand7_pathb_energy",
)


S2_MODEL_KEYS: tuple[str, ...] = (
    "ctrl1_fullctx",
    "s2_titans_delta",
    "s2_titans_mlp",
    "s2_cmu_sleep",
    "s2_hope_dg_sleep",
    "s2_sleepgate_cavity",
    "s2_brain_hybrid",
)


def load_model(model_key: str, **kwargs: Any) -> BaseBrainModel:
    if model_key not in MODEL_KEYS:
        raise KeyError(f"Unknown model key {model_key!r}; valid keys: {MODEL_KEYS}")
    module = importlib.import_module(f"models.{model_key}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"models.{model_key} must export build_model(d_model=128)")
    return module.build_model(**kwargs)


def load_s2_model(model_key: str, **kwargs: Any) -> BaseBrainModel:
    if model_key not in S2_MODEL_KEYS:
        raise KeyError(f"Unknown Stage-2 model key {model_key!r}; valid keys: {S2_MODEL_KEYS}")
    module = importlib.import_module(f"models.{model_key}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"models.{model_key} must export build_model(d_model=128)")
    return module.build_model(**kwargs)


S3_MODEL_KEYS: tuple[str, ...] = (
    "s3_ctrl0_swa",
    "s3_ctrl1_fullctx",
    "s3_titans_delta",
    "s3_hope_dg_fixed",
    "s3_hope_dg_hnet",
    "s3_brain_e16",
)


S4_MODEL_KEYS: tuple[str, ...] = (
    "s4_titans_delta",
    "s4_hope_dg_fixed",
    "s4_hope_dg_hnet",
    "s4_brain_e16",
)


def load_s3_model(model_key: str, **kwargs: Any) -> BaseProseBrainModel:
    if model_key not in S3_MODEL_KEYS:
        raise KeyError(f"Unknown Stage-3 model key {model_key!r}; valid keys: {S3_MODEL_KEYS}")
    module = importlib.import_module(f"models.{model_key}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"models.{model_key} must export build_model(d_model=128)")
    return module.build_model(**kwargs)


S5_MODEL_KEYS: tuple[str, ...] = (
    "s5_hope_dg_fixed",
    "s5_hope_dg_hnet",
    "s5_hope_dg_hnet_stc",
    "s5_brain_e16",
)


def load_s4_model(model_key: str, **kwargs: Any) -> BaseProseBrainModel:
    if model_key not in S4_MODEL_KEYS:
        raise KeyError(f"Unknown Stage-4 model key {model_key!r}; valid keys: {S4_MODEL_KEYS}")
    module = importlib.import_module(f"models.{model_key}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"models.{model_key} must export build_model(d_model=128)")
    return module.build_model(**kwargs)


S6_MODEL_KEYS: tuple[str, ...] = (
    "s6_ctrl0_swa_lm",
    "s6_ctrl1_fullctx_lm",
    "s6_titans_lm",
    "s6_brain_lm",
)


def load_s5_model(model_key: str, **kwargs: Any) -> BaseProseBrainModel:
    if model_key not in S5_MODEL_KEYS:
        raise KeyError(f"Unknown Stage-5 model key {model_key!r}; valid keys: {S5_MODEL_KEYS}")
    module = importlib.import_module(f"models.{model_key}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"models.{model_key} must export build_model(d_model=128)")
    return module.build_model(**kwargs)


def load_s6_model(model_key: str, **kwargs: Any) -> BaseLMBrainModel:
    if model_key not in S6_MODEL_KEYS:
        raise KeyError(f"Unknown Stage-6 model key {model_key!r}; valid keys: {S6_MODEL_KEYS}")
    module = importlib.import_module(f"models.{model_key}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"models.{model_key} must export build_model()")
    return module.build_model(**kwargs)


__all__ = [
    "MODEL_KEYS",
    "S2_MODEL_KEYS",
    "S3_MODEL_KEYS",
    "S4_MODEL_KEYS",
    "S5_MODEL_KEYS",
    "S6_MODEL_KEYS",
    "load_model",
    "load_s2_model",
    "load_s3_model",
    "load_s4_model",
    "load_s5_model",
    "load_s6_model",
]
