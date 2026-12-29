"""Configuration presets and exact iso-parameter calibration for BrainV2."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Tuple

V2_MODEL_KEYS: Tuple[str, ...] = (
    "v2_transformer_pp",
    "v2_gated_deltanet",
    "v2_brain_sleep_deltanet",
    "v3_native_sleep_deltanet",
    "v3_multiscale_deltanet",
    "v35_residual_sleep_deltanet",
)


@dataclass(frozen=True)
class BrainV2Config:
    model_key: str = "v2_brain_sleep_deltanet"
    tier: str = "tier_s"
    vocab_size: int = 32768
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3

    d_model: int = 320
    n_layers: int = 8
    n_heads: int = 5
    d_head: int = 64
    d_ff: int = 928

    rope_theta: float = 10000.0
    chunk_size: int = 64
    swa_window: int = 256
    hip_seg: int = 256
    macro_seg: int = 512

    # SleepNeocortexModule v2 hyperparameters (strictly O(1) in L and V).
    n_mem_heads: int = 4
    d_mem_head: int = 64
    n_experts: int = 16
    k_hip: int = 48
    n_extract: int = 24
    dg_expansion: int = 2
    dg_sparse_k: int = 64
    norm_cap_head: float = 6.0
    ep_drop_train: float = 0.25
    sleep_tol: float = 0.05
    sleep_steps_train: int = 2
    sleep_steps_eval: int = 4

    # BrainV3 native in-layer sleep hyperparameters (upper GatedDeltaNet layers).
    v3_buf_seg: int = 256
    v3_macro_seg: int = 512
    v3_k_buf: int = 48
    v3_n_extract: int = 24
    v3_norm_cap_head: float = 6.0

    kernel_backend: str = "wy_pytorch"

    def __post_init__(self) -> None:
        if self.n_heads * self.d_head != self.d_model:
            raise ValueError(
                f"Expected n_heads * d_head == d_model ({self.n_heads} * {self.d_head} != {self.d_model})"
            )


# Base tier shapes; tier_s baseline d_ff values pinned to preserve Stage-7B checkpoint compatibility.
_TIER_SPECS = {
    "tier_s": {
        "d_model": 320,
        "n_layers": 8,
        "n_heads": 5,
        "d_head": 64,
        "ref_d_ff": 896,
        "n_mem_heads": 4,
        "d_mem_head": 64,
        "pinned_dff": {
            "v2_transformer_pp": 1088,
            "v2_gated_deltanet": 1024,
            "v3_native_sleep_deltanet": 1024,
            "v3_multiscale_deltanet": 1024,
            "v35_residual_sleep_deltanet": 1024,
        },
    },
    "tier_m": {
        "d_model": 512,
        "n_layers": 12,
        "n_heads": 8,
        "d_head": 64,
        "ref_d_ff": 1408,
        "n_mem_heads": 6,
        "d_mem_head": 64,
        "pinned_dff": {
            "v2_transformer_pp": 1600,
            "v2_gated_deltanet": 1472,
            "v3_native_sleep_deltanet": 1472,
            "v3_multiscale_deltanet": 1472,
            "v35_residual_sleep_deltanet": 1472,
        },
    },
    "tier_l": {
        "d_model": 640,
        "n_layers": 16,
        "n_heads": 10,
        "d_head": 64,
        "ref_d_ff": 1728,
        "n_mem_heads": 8,
        "d_mem_head": 64,
        "pinned_dff": {},
    },
}


def _estimate_params(cfg: BrainV2Config) -> int:
    """Exact analytic trainable parameter count for iso-param d_ff calibration."""
    d = cfg.d_model
    h = cfg.n_heads
    l_tot = cfg.n_layers
    d_ff = cfg.d_ff

    emb = cfg.vocab_size * d  # tied tok_emb / lm_head
    out_norm = d
    norms = l_tot * (2 * d)
    ffn = l_tot * (3 * d * d_ff)

    if cfg.model_key == "v2_transformer_pp":
        mix = l_tot * (4 * d * d)
        sleep = 0
    else:
        n_swa = sum(1 for i in range(l_tot) if (i + 1) % 4 == 0)
        n_dn = l_tot - n_swa
        mix = n_swa * (4 * d * d) + n_dn * (5 * d * d + 6 * d + 2 * d * h + 3 * h)
        if cfg.model_key == "v3_native_sleep_deltanet":
            n_sleep_dn = sum(1 for i in range(l_tot) if (i + 1) % 4 != 0 and i >= l_tot // 2)
            # sal_proj(d*h+h) + slow_mix_gate(d*h+h) + slow_out_norm(d_head) + 4 scalars
            sleep = n_sleep_dn * (2 * (d * h + h) + cfg.d_head + 4)
        elif cfg.model_key == "v35_residual_sleep_deltanet":
            n_sleep_dn = sum(1 for i in range(l_tot) if (i + 1) % 4 != 0 and i >= l_tot // 2)
            # sal_proj(d*h+h) + slow_mix_gate(d*h+h) + slow_out_norm(d_head) + slow_read_w(h*d_head*d_head) + 5 scalars
            sleep = n_sleep_dn * (2 * (d * h + h) + cfg.d_head + h * cfg.d_head * cfg.d_head + 5)
        elif cfg.model_key == "v2_brain_sleep_deltanet":
            hm = cfg.n_mem_heads
            dm = hm * cfg.d_mem_head
            e = cfg.n_experts
            dg_h = dm * cfg.dg_expansion
            # SleepNeocortexModule v2 (lean: frozen DG expansion + single fused v_proj + low-rank next_h_pred):
            # pre_norm(d) + q_proj(d*dm) + k_proj(d*dm) + v_proj(d*dm) + v_norm(dm) + out_proj(dm*d)
            # dg_router.gate(dg_h*e + e)  [expand_w is frozen orthogonal buffer]
            # next_h_pred: RMSNorm(d) + Linear(d, 64, bias=False) + Linear(64, d, bias=False)
            # sal_net: RMSNorm(d+1) + Linear(d+1, 64) + Linear(64, 1)
            # fuse_gate: Linear(5, 32) + Linear(32, 3)
            # mem_gate: Linear(hm+3, 32) + Linear(32, 1)
            # 7 scalar params: hip_decay, neo_decay, buf_decay, lr_hip, lr_sws, lr_rem, hop_beta_raw
            sleep = (
                d
                + 4 * d * dm
                + dm
                + (dg_h * e + e)
                + (d + d * 64 + 64 * d)
                + ((d + 1) + (d + 1) * 64 + 64 + 64 + 1)
                + (5 * 32 + 32 + 32 * 3 + 3)
                + ((hm + 3) * 32 + 32 + 32 + 1)
                + 7
            )
        else:
            sleep = 0

    return emb + out_norm + norms + ffn + mix + sleep


def _round_mult_32(x: float) -> int:
    return max(64, int(round(x / 32.0)) * 32)


def get_tier_config(tier: str = "tier_s", model_key: str = "v2_brain_sleep_deltanet", **overrides: Any) -> BrainV2Config:
    """Return an iso-parameter BrainV2Config for the requested tier and model key."""
    if tier not in _TIER_SPECS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(_TIER_SPECS)}")
    if model_key not in V2_MODEL_KEYS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {V2_MODEL_KEYS}")

    spec = _TIER_SPECS[tier]
    base_kwargs = {
        "tier": tier,
        "d_model": spec["d_model"],
        "n_layers": spec["n_layers"],
        "n_heads": spec["n_heads"],
        "d_head": spec["d_head"],
        "d_ff": spec["ref_d_ff"],
        "n_mem_heads": spec["n_mem_heads"],
        "d_mem_head": spec["d_mem_head"],
    }
    structural_overrides = {
        k: v
        for k, v in overrides.items()
        if k in ("vocab_size", "n_layers", "d_model", "n_heads", "d_head", "n_experts", "dg_expansion", "n_mem_heads", "d_mem_head", "d_ff")
    }
    base_kwargs.update(structural_overrides)

    if "d_ff" in overrides:
        cfg = BrainV2Config(model_key=model_key, **base_kwargs)
        for k, v in overrides.items():
            cfg = replace(cfg, **{k: v})
        return cfg

    # Preserve exact Stage-7B baseline shapes at tier_s when no structural overrides are given.
    if not structural_overrides and model_key in spec["pinned_dff"]:
        cfg = BrainV2Config(model_key=model_key, **{**base_kwargs, "d_ff": spec["pinned_dff"][model_key]})
        for k, v in overrides.items():
            cfg = replace(cfg, **{k: v})
        return cfg

    # Match the pinned v2_gated_deltanet budget if present (tier_s: 22.28M), else ref_d_ff brain budget.
    if not structural_overrides and "v2_gated_deltanet" in spec["pinned_dff"]:
        target_cfg = BrainV2Config(
            model_key="v2_gated_deltanet",
            **{**base_kwargs, "d_ff": spec["pinned_dff"]["v2_gated_deltanet"]},
        )
    else:
        target_cfg = BrainV2Config(model_key="v2_brain_sleep_deltanet", **base_kwargs)
    target_params = _estimate_params(target_cfg)

    cand_cfg = BrainV2Config(model_key=model_key, **base_kwargs)
    per_dff = 3 * cand_cfg.d_model * cand_cfg.n_layers
    base_non_ff = _estimate_params(replace(cand_cfg, d_ff=0))
    ideal_dff = (target_params - base_non_ff) / max(per_dff, 1)
    best_dff = _round_mult_32(ideal_dff)
    best_diff = abs(_estimate_params(replace(cand_cfg, d_ff=best_dff)) - target_params)
    for delta in (-64, -32, 32, 64):
        trial = max(64, best_dff + delta)
        diff = abs(_estimate_params(replace(cand_cfg, d_ff=trial)) - target_params)
        if diff < best_diff:
            best_diff = diff
            best_dff = trial

    final_cfg = replace(cand_cfg, d_ff=best_dff)
    for k, v in overrides.items():
        final_cfg = replace(final_cfg, **{k: v})
    return final_cfg
