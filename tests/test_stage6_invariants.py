"""Stage-6 zero-cheat invariant suite for real-prose 4096-vocab continual LM models."""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from arena_s6_lm import (
    S6_PAD_ID,
    S6_VOCAB_SIZE,
    get_s6_eval_splits,
    load_s6_corpus,
    sample_s6_train_batch,
    verify_s6_integrity,
)
from common import count_trainable_params, measure_state_bytes
from models import S6_MODEL_KEYS, load_s6_model

MODELS_DIR = ROOT_DIR / "models"
MIN_PARAMS = 2_000_000
MAX_PARAMS = 10_000_000


def test_stage6_corpus_integrity() -> None:
    corpus = load_s6_corpus()
    splits = get_s6_eval_splits(corpus)
    verify_s6_integrity(corpus, splits)


def _require_all_s6() -> bool:
    return os.environ.get("REQUIRE_ALL_S6_MODELS", "0").strip() == "1"


@pytest.mark.parametrize("model_key", S6_MODEL_KEYS)
def test_stage6_model_invariants(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_s6():
            pytest.fail(f"Required Stage-6 model missing: {model_path}")
        pytest.skip(f"Stage-6 model not created yet: {model_path.name}")

    torch.manual_seed(42)
    model = load_s6_model(model_key).to("cpu")

    # 1. Context flag & parameter budget.
    if model_key == "s6_ctrl1_fullctx_lm":
        assert model.uses_full_context
    else:
        assert not model.uses_full_context
    n_params = count_trainable_params(model)
    assert MIN_PARAMS <= n_params <= MAX_PARAMS, (
        f"{model_key}: params {n_params:,} outside [{MIN_PARAMS:,}, {MAX_PARAMS:,}]"
    )

    corpus = load_s6_corpus()
    rng = np.random.default_rng(42)
    batch_256 = sample_s6_train_batch(corpus, 2, seq_len=256, rng=rng, needle_frac=0.0)
    x_256 = batch_256.inputs
    y_256 = batch_256.targets
    ss = 2 if model.supports_sleep_scaling else 1

    # 2. Exact probability calibration across L=256.
    model.eval()
    with torch.no_grad():
        lp_256, aux_256, _, info_256 = model.forward_lm(x_256, sleep_steps=ss)
    assert lp_256.shape == (2, 256, S6_VOCAB_SIZE)
    assert torch.isfinite(lp_256).all() and torch.isfinite(aux_256).all()
    lse_err = float(torch.logsumexp(lp_256.float(), dim=-1).abs().max().item())
    assert lse_err < 1e-4, f"{model_key}: logsumexp calibration error {lse_err:.3e} >= 1e-4"

    # 3. Strict causality proof spanning across seg_len=128 boundary (prefix 0..134 unchanged).
    x_a = x_256[:, :192].clone()
    x_b = x_a.clone()
    x_b[:, 135:] = torch.randint(4, S6_VOCAB_SIZE, x_b[:, 135:].shape, dtype=torch.int64)
    with torch.no_grad():
        lp_a, _, _, _ = model.forward_lm(x_a, sleep_steps=ss)
        lp_b, _, _, _ = model.forward_lm(x_b, sleep_steps=ss)
    causal_diff = float((lp_a[:, :135].float() - lp_b[:, :135].float()).abs().max().item())
    assert causal_diff < 1e-5, f"{model_key}: causality leak across seg boundary: max_diff={causal_diff:.3e}"

    # 4. Memory scaling invariant (L=512 vs L=2048 vs L=4096 at B=1).
    def _state_bytes(seq_len: int) -> int:
        tok = torch.randint(4, S6_VOCAB_SIZE, (1, seq_len), dtype=torch.int64)
        with torch.no_grad():
            _, _, st, _ = model.forward_lm(tok, sleep_steps=ss)
        return measure_state_bytes(st)

    b512 = _state_bytes(512)
    b2048 = _state_bytes(2048)
    b4096 = _state_bytes(4096)
    assert b512 > 0, f"{model_key}: expected non-zero state bytes"
    if model_key == "s6_ctrl1_fullctx_lm":
        assert b2048 > 2.0 * b512, f"{model_key}: fullctx state did not grow O(L): {b512} -> {b2048}"
    else:
        assert b2048 <= 1.05 * b512, f"{model_key}: O(1) violated at L=2048: {b512} -> {b2048}"
        assert b4096 <= 1.05 * b512, f"{model_key}: O(1) violated at L=4096: {b512} -> {b4096}"

    # 5. memory_enabled=False check for continual memory LM models.
    if model_key in ("s6_titans_lm", "s6_brain_lm"):
        with torch.no_grad():
            st0 = model.init_memory(2, torch.device("cpu"))
            _, _, st_mem, _ = model.step_stream(x_256[:, :128], st0, sleep_steps=ss, commit=True, memory_enabled=True)
            lp_on, _, _, _ = model.step_stream(x_256[:, 128:], st_mem, sleep_steps=ss, commit=False, memory_enabled=True)
            lp_off, _, _, _ = model.step_stream(x_256[:, 128:], st_mem, sleep_steps=ss, commit=False, memory_enabled=False)
        assert torch.isfinite(lp_off).all()
        assert float(torch.logsumexp(lp_off.float(), dim=-1).abs().max().item()) < 1e-4
        assert float((lp_on.float() - lp_off.float()).abs().max().item()) > 1e-5, (
            f"{model_key}: memory_enabled=False matched memory_enabled=True after committed segment"
        )

    # 6. Standalone sleep_consolidate & H-Net probe (s6_brain_lm).
    if model_key == "s6_brain_lm":
        assert model.supports_hnet_probe
        assert "hnet_probs" in info_256 and info_256["hnet_probs"] is not None
        hp = info_256["hnet_probs"].float()
        assert hp.shape == x_256.shape and torch.isfinite(hp).all()
        assert float(hp.min().item()) >= 0.0 and float(hp.max().item()) <= 1.0

        with torch.no_grad():
            st_init = model.init_memory(1, torch.device("cpu"))
            _, _, st_awake, _ = model.step_stream(x_256[:1, :128], st_init, sleep_steps=0, commit=True)
            neo_before = st_awake.m_neo.clone()
            assert float(neo_before.float().abs().sum().item()) == 0.0
            st_slept = model.sleep_consolidate(st_awake, sleep_steps=2)
            assert float((st_awake.m_neo - neo_before).abs().max().item()) == 0.0, (
                "sleep_consolidate mutated input state in-place"
            )
            assert float(st_slept.m_neo.float().flatten(1).norm(dim=1).mean().item()) > 0.0, (
                "sleep_consolidate left m_neo at 0"
            )

    # 7. Full CPU BF16 autocast backward on [2, 384] (>= 3 segments so write->decay->read params get grads).
    batch_384 = sample_s6_train_batch(corpus, 2, seq_len=384, rng=np.random.default_rng(77), needle_frac=0.0)
    x_384, y_384 = batch_384.inputs, batch_384.targets
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lp_tr, aux_tr, _, _ = model.forward_lm(x_384, sleep_steps=ss)
        loss_tr = F.nll_loss(
            lp_tr.float().reshape(-1, S6_VOCAB_SIZE),
            y_384.reshape(-1),
            ignore_index=S6_PAD_ID,
        ) + aux_tr.float()
    assert torch.isfinite(loss_tr).all()
    loss_tr.backward()

    bad = [
        name for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0)
    ]
    assert not bad, f"{model_key}: missing/zero/non-finite grads: {bad}"
    exploded = [
        (name, float(p.grad.float().norm().item()))
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.float().norm().item()) > 1e4
    ]
    assert not exploded, f"{model_key}: exploded grads (>1e4): {exploded}"
