"""Invariant verification suite for Stage-7 BrainV2 (SleepDeltaNet)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from brain_v2.config import V2_MODEL_KEYS, get_tier_config
from brain_v2.data import (
    V2_MIN_NEEDLE_GAP,
    V2_PAD_ID,
    load_or_build_v2_eval_splits,
    load_or_build_v2_tokenizer,
    verify_v2_disjointness,
)
from brain_v2.kernels import chunk_gated_deltanet_wy, chunked_cross_entropy, naive_gated_deltanet
from brain_v2.layers import count_non_emb_params, count_trainable_params, measure_state_bytes
from brain_v2.models import build_v2_model


def _make_deltanet_inputs(bsz=2, n_heads=3, seq_len=128, d_k=32, device="cpu", dtype=torch.float32, seed=7):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = F.normalize(torch.randn(bsz, n_heads, seq_len, d_k, generator=g), dim=-1).to(device=device, dtype=dtype)
    k = F.normalize(torch.randn(bsz, n_heads, seq_len, d_k, generator=g), dim=-1).to(device=device, dtype=dtype)
    v = (torch.randn(bsz, n_heads, seq_len, d_k, generator=g) * 0.5).to(device=device, dtype=dtype)
    beta = (torch.sigmoid(torch.randn(bsz, n_heads, seq_len, generator=g)) * 1.6).to(device=device, dtype=torch.float32)
    log_g = (-F.softplus(torch.randn(bsz, n_heads, seq_len, generator=g) - 1.5) * 0.25).to(device=device, dtype=torch.float32)
    s0 = (torch.randn(bsz, n_heads, d_k, d_k, generator=g) * 0.2).to(device=device, dtype=torch.float32)
    return q, k, v, beta, log_g, s0


@pytest.mark.parametrize("seq_len", [128, 150])
def test_chunk_wy_exact_parity_fp32(seq_len: int) -> None:
    q, k, v, beta, log_g, s0 = _make_deltanet_inputs(seq_len=seq_len, d_k=32)
    q1, k1, v1, b1, g1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, beta, log_g, s0)]
    q2, k2, v2, b2, g2, s2 = [t.clone().requires_grad_(True) for t in (q, k, v, beta, log_g, s0)]

    o_ref, st_ref = naive_gated_deltanet(q1, k1, v1, b1, g1, initial_state=s1)
    o_wy, st_wy = chunk_gated_deltanet_wy(q2, k2, v2, b2, g2, initial_state=s2, chunk_size=64, backend="wy_pytorch")

    assert (o_ref - o_wy).abs().max().item() < 1e-4, f"out diff: {(o_ref - o_wy).abs().max().item()}"
    assert (st_ref - st_wy).abs().max().item() < 1e-4, f"state diff: {(st_ref - st_wy).abs().max().item()}"

    w = torch.randn_like(o_ref)
    ws = torch.randn_like(st_ref)
    ((o_ref * w).sum() + (st_ref * ws).sum()).backward()
    ((o_wy * w).sum() + (st_wy * ws).sum()).backward()

    for name, a, b in (
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
        ("dbeta", b1.grad, b2.grad),
        ("dg", g1.grad, g2.grad),
        ("ds0", s1.grad, s2.grad),
    ):
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, f"{name} grad diff: {diff}"


def test_chunk_wy_streaming_continuity() -> None:
    q, k, v, beta, log_g, s0 = _make_deltanet_inputs(seq_len=256, d_k=32, seed=19)
    o_full, st_full = chunk_gated_deltanet_wy(q, k, v, beta, log_g, initial_state=s0, chunk_size=64)
    o_a, st_a = chunk_gated_deltanet_wy(
        q[:, :, :128], k[:, :, :128], v[:, :, :128], beta[:, :, :128], log_g[:, :, :128], initial_state=s0, chunk_size=64
    )
    o_b, st_b = chunk_gated_deltanet_wy(
        q[:, :, 128:], k[:, :, 128:], v[:, :, 128:], beta[:, :, 128:], log_g[:, :, 128:], initial_state=st_a, chunk_size=64
    )
    o_cat = torch.cat((o_a, o_b), dim=2)
    assert (o_full - o_cat).abs().max().item() < 1e-4
    assert (st_full - st_b).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
@pytest.mark.parametrize("seq_len", [128, 150])
def test_triton_kernel_parity(seq_len: int) -> None:
    q, k, v, beta, log_g, s0 = _make_deltanet_inputs(bsz=2, n_heads=4, seq_len=seq_len, d_k=64, device="cuda", seed=31)
    q1, k1, v1, b1, g1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, beta, log_g, s0)]
    q2, k2, v2, b2, g2, s2 = [t.clone().requires_grad_(True) for t in (q, k, v, beta, log_g, s0)]

    o_pt, st_pt = chunk_gated_deltanet_wy(q1, k1, v1, b1, g1, initial_state=s1, chunk_size=64, backend="wy_pytorch")
    o_tr, st_tr = chunk_gated_deltanet_wy(q2, k2, v2, b2, g2, initial_state=s2, chunk_size=64, backend="wy_triton")

    assert (o_pt - o_tr).abs().max().item() < 1e-4, f"triton out diff: {(o_pt - o_tr).abs().max().item()}"
    assert (st_pt - st_tr).abs().max().item() < 1e-4, f"triton state diff: {(st_pt - st_tr).abs().max().item()}"

    w = torch.randn_like(o_pt)
    ws = torch.randn_like(st_pt)
    ((o_pt * w).sum() + (st_pt * ws).sum()).backward()
    ((o_tr * w).sum() + (st_tr * ws).sum()).backward()

    for name, a, b in (
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
        ("dbeta", b1.grad, b2.grad),
        ("dg", g1.grad, g2.grad),
        ("ds0", s1.grad, s2.grad),
    ):
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, f"triton {name} grad diff: {diff}"


def test_chunked_ce_matches_dense_ce() -> None:
    torch.manual_seed(0)
    h = torch.randn(2, 64, 32, requires_grad=True)
    w = torch.randn(100, 32, requires_grad=True)
    t = torch.randint(1, 100, (2, 64))
    t[0, -5:] = 0

    h2 = h.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    dense = F.cross_entropy(F.linear(h, w).reshape(-1, 100), t.reshape(-1), ignore_index=0)
    chunked = chunked_cross_entropy(h2, w2, t, ignore_index=0, chunk_tokens=37)
    assert (dense - chunked).abs().item() < 1e-5
    dense.backward()
    chunked.backward()
    assert (h.grad - h2.grad).abs().max().item() < 1e-5
    assert (w.grad - w2.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("mk", V2_MODEL_KEYS)
def test_strict_causality_all_v2_models(mk: str) -> None:
    torch.manual_seed(5)
    model = build_v2_model(mk, tier="tier_s", vocab_size=512, d_model=128, n_heads=2, d_head=64, n_mem_heads=2, d_mem_head=64, n_layers=4, d_ff=256, macro_seg=128, hip_seg=64, v3_buf_seg=64, v3_macro_seg=128, swa_window=64)
    model.eval()
    x1 = torch.randint(4, 512, (2, 320))
    x2 = x1.clone()
    # Perturb token at 150 (strictly after first macro_seg=128 boundary) and check 0..149.
    x2[:, 150] = (x2[:, 150] + 7) % 500 + 4
    with torch.no_grad():
        h1, _, _, _ = model.forward_hidden(x1)
        h2, _, _, _ = model.forward_hidden(x2)
    diff_before = (h1[:, :150] - h2[:, :150]).abs().max().item()
    assert diff_before == 0.0, f"{mk} causality leak before 150: {diff_before}"


@pytest.mark.parametrize("mk", V2_MODEL_KEYS)
def test_o1_vs_ol_state_bytes(mk: str) -> None:
    model = build_v2_model(mk, tier="tier_s", vocab_size=512, d_model=128, n_heads=2, d_head=64, n_mem_heads=2, d_mem_head=64, n_layers=4, d_ff=256, macro_seg=256, hip_seg=128, v3_buf_seg=64, v3_macro_seg=128, swa_window=128)
    model.eval()
    sizes = []
    with torch.no_grad():
        for seq_len in (512, 1024, 2048):
            x = torch.randint(4, 512, (1, seq_len))
            _, _, st, _ = model.forward_hidden(x)
            sizes.append(measure_state_bytes(st))
    if mk == "v2_transformer_pp":
        assert sizes[0] < sizes[1] < sizes[2], f"Expected linear growth for TransformerPP, got {sizes}"
    else:
        assert sizes[0] == sizes[1] == sizes[2], f"Expected exact O(1) state for {mk}, got {sizes}"


def test_adaptive_sleep_homeostasis_and_early_stop() -> None:
    torch.manual_seed(11)
    model = build_v2_model(
        "v2_brain_sleep_deltanet", tier="tier_s", vocab_size=512, d_model=128, n_heads=2, d_head=64,
        n_mem_heads=2, d_mem_head=64, n_layers=4, d_ff=256, macro_seg=128, hip_seg=64,
        swa_window=64, norm_cap_head=6.0, sleep_tol=0.05,
    )
    model.eval()
    x = torch.randint(4, 512, (2, 256))
    with torch.no_grad():
        _, _, st0, _ = model.forward_hidden(x, sleep_steps=0)
        st_post, info = model.sleep_consolidate(st0, max_sleep_steps=16, tol=0.05, adaptive=True)

    assert 1 <= info["steps_run"] <= 16
    assert info["max_head_norm"] <= 6.0 + 1e-4, f"SHY head cap violated: {info['max_head_norm']}"
    trace = info["err_trace"]
    assert len(trace) == info["steps_run"]
    assert trace[-1] <= trace[0] + 1e-5, f"Error did not decrease: {trace}"

    # Verify non-adaptive full sleep achieves meaningful (>= 30%) consolidation error reduction vs step 0!
    with torch.no_grad():
        err0 = float(model.sleep_mem._weighted_residual_err(
            st0.sleep_mem.m_neo, st0.sleep_mem.hip_kh, st0.sleep_mem.hip_kf,
            st0.sleep_mem.hip_vh, st0.sleep_mem.hip_sal
        ).item())
        _, info_long = model.sleep_consolidate(st0, max_sleep_steps=16, adaptive=False)
    assert info_long["steps_run"] == 16
    assert info_long["max_head_norm"] <= 6.0 + 1e-4
    assert info_long["err_trace"][-1] < 0.7 * err0, (
        f"Sleep consolidation error dropped too little: err0={err0:.4f} -> end={info_long['err_trace'][-1]:.4f} (trace={info_long['err_trace']})"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 grad test")
def test_iso_param_parity_and_cuda_bf16_grads() -> None:
    counts = {}
    for mk in V2_MODEL_KEYS:
        m = build_v2_model(mk, tier="tier_s", kernel_backend="wy_triton").cuda()
        counts[mk] = count_trainable_params(m)
        m.train()
        x = torch.randint(4, m.cfg.vocab_size, (2, 1024), device="cuda", dtype=torch.int64)
        y = torch.randint(4, m.cfg.vocab_size, (2, 1024), device="cuda", dtype=torch.int64)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, aux, _, _ = m.forward_hidden(x)
            loss = chunked_cross_entropy(h, m.tok_emb.weight, y, ignore_index=V2_PAD_ID, chunk_tokens=512) + aux
        assert torch.isfinite(loss), f"Non-finite loss for {mk}"
        loss.backward()
        dead = []
        bad = []
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                dead.append(name)
            elif not torch.isfinite(p.grad).all():
                bad.append(name)
            elif float(p.grad.abs().max().item()) == 0.0:
                dead.append(f"{name}(zero)")
        assert not bad, f"{mk} non-finite grads: {bad}"
        assert not dead, f"{mk} missing/zero grads: {dead}"

        if mk in ("v2_brain_sleep_deltanet", "v3_native_sleep_deltanet", "v35_residual_sleep_deltanet"):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h2, aux2, _, _ = m.forward_hidden(x, commit_last=False)
                loss2 = chunked_cross_entropy(h2, m.tok_emb.weight, y, ignore_index=V2_PAD_ID, chunk_tokens=512) + aux2
            loss2.backward()
            dead2 = [
                n for n, p in m.named_parameters()
                if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
            ]
            assert not dead2, f"{mk} commit_last=False zero grads: {dead2}"
        del m
        torch.cuda.empty_cache()

    mn, mx = min(counts.values()), max(counts.values())
    rel_spread = (mx - mn) / mn
    assert rel_spread <= 0.03, f"Iso-param mismatch > 3%: {counts} ({rel_spread:.4f})"


def test_stage7b_baseline_checkpoints_compatible() -> None:
    from pathlib import Path

    for mk in ("v2_transformer_pp", "v2_gated_deltanet"):
        cp = Path("results") / f"{mk}_tier_s.pt"
        if cp.exists():
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            m = build_v2_model(mk, tier="tier_s")
            m.load_state_dict(ck["state_dict"])


@pytest.mark.parametrize(
    "mk",
    ("v2_gated_deltanet", "v2_brain_sleep_deltanet", "v3_native_sleep_deltanet", "v3_multiscale_deltanet", "v35_residual_sleep_deltanet"),
)
def test_tbptt_4x_chunk_streaming_parity(mk: str) -> None:
    torch.manual_seed(42)
    m = build_v2_model(
        mk, tier="tier_s", vocab_size=512, d_model=128, n_heads=2, d_head=64,
        n_mem_heads=2, d_mem_head=64, n_layers=4, d_ff=256,
        macro_seg=128, hip_seg=64, v3_buf_seg=64, v3_macro_seg=128, swa_window=64,
    )
    m.eval()
    x = torch.randint(4, 512, (2, 512))
    with torch.no_grad():
        h_full, _, _, _ = m.forward_hidden(x, commit=True, commit_last=True)
        st = None
        outs = []
        for ci in range(4):
            xc = x[:, ci * 128 : (ci + 1) * 128]
            hc, _, st, _ = m.forward_hidden(xc, state=st, commit=True, commit_last=True)
            st = m.detach_state(st)
            outs.append(hc)
        h_stream = torch.cat(outs, dim=1)
    max_diff = (h_full - h_stream).abs().max().item()
    assert max_diff < 1e-4, f"{mk} 4x TBPTT streaming parity diff: {max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TBPTT BF16 grad test")
def test_tbptt_4096_ruler_episodes_and_grads() -> None:
    import numpy as np
    from brain_v2.data import _make_multitok_episode

    tok = load_or_build_v2_tokenizer()
    filler = np.arange(10, 5000, dtype=np.uint16)
    rng = np.random.default_rng(77)
    for kind in ("multitok", "update", "2hop"):
        seq, _, slen, _, gap = _make_multitok_episode(tok, filler, 4096, rng, kind=kind, pool="train")
        assert len(seq) == 4097
        assert slen >= 2
        assert gap >= 1024, f"{kind} L=4096 gap {gap} < 1024"

    m = build_v2_model("v2_brain_sleep_deltanet", tier="tier_s", kernel_backend="wy_pytorch").cuda()
    m.train()
    x = torch.randint(4, m.cfg.vocab_size, (2, 2048), device="cuda", dtype=torch.int64)
    y = torch.randint(4, m.cfg.vocab_size, (2, 2048), device="cuda", dtype=torch.int64)
    st = None
    for ci in range(2):
        xc = x[:, ci * 1024 : (ci + 1) * 1024]
        yc = y[:, ci * 1024 : (ci + 1) * 1024]
        is_last = ci == 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hc, aux, st, _ = m.forward_hidden(xc, state=st, commit=True, commit_last=(not is_last))
            ce = chunked_cross_entropy(hc, m.tok_emb.weight, yc, ignore_index=V2_PAD_ID, chunk_tokens=512)
            loss = (ce + aux) * 0.5
        assert torch.isfinite(loss), f"Non-finite TBPTT loss at chunk {ci}"
        loss.backward()
        if not is_last:
            st = m.detach_state(st)

    dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)]
    bad = [n for n, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert not bad, f"TBPTT non-finite grads: {bad}"
    assert not dead, f"TBPTT missing/zero grads: {dead}"


def test_v3_native_sleep_homeostasis_and_error_drop() -> None:
    from brain_v2.layers import SleepGatedDeltaNetLayer

    torch.manual_seed(23)
    m = build_v2_model(
        "v3_native_sleep_deltanet", tier="tier_s", vocab_size=512, d_model=128, n_heads=2, d_head=64,
        n_layers=4, d_ff=256, v3_buf_seg=64, v3_macro_seg=128, v3_norm_cap_head=6.0, swa_window=64,
    )
    m.eval()
    x = torch.randint(4, 512, (2, 256))
    with torch.no_grad():
        _, _, st0, _ = m.forward_hidden(x, sleep_steps=0)
        sleep_pairs = [(lyr, ls) for lyr, ls in zip(m.layers, st0.layers) if isinstance(lyr, SleepGatedDeltaNetLayer)]
        assert len(sleep_pairs) >= 1
        for _, ls in sleep_pairs:
            assert float(ls.s_slow.abs().max().item()) == 0.0, "Expected s_slow == 0 identically when sleep_steps=0"

        err0 = sum(float(lyr._weighted_residual_err(ls.s_slow, ls.buf_k, ls.buf_v, ls.buf_sal).item()) for lyr, ls in sleep_pairs) / len(sleep_pairs)
        st_ad, info_ad = m.sleep_consolidate(st0, max_sleep_steps=8, tol=0.05, adaptive=True)
        _, info_long = m.sleep_consolidate(st0, max_sleep_steps=16, adaptive=False)

    assert 1 <= info_ad["steps_run"] <= 8
    assert info_ad["max_head_norm"] <= 6.0 + 1e-4
    assert info_long["max_head_norm"] <= 6.0 + 1e-4
    assert info_long["err_trace"][-1] < 0.6 * err0, (
        f"BrainV3 native sleep error dropped too little: err0={err0:.4f} -> end={info_long['err_trace'][-1]:.4f}"
    )


def test_v2_data_disjointness_and_multi_token() -> None:
    meta = verify_v2_disjointness()
    assert meta["min_needle_gap"] >= 512
    tok = load_or_build_v2_tokenizer()
    assert tok.get_vocab_size() == 32768
    splits = load_or_build_v2_eval_splits(tok)
    for name in (
        "ruler_multitok_1024", "ruler_multitok_4096",
        "ruler_update_1024", "ruler_update_4096",
        "ruler_2hop_1024", "ruler_2hop_4096",
    ):
        ep = splits[name]
        mean_len = float(ep.span_lens.float().mean().item())
        min_gap = int(ep.gaps.min().item())
        assert mean_len >= 2.0, f"{name} mean span len {mean_len} < 2.0"
        assert min_gap >= V2_MIN_NEEDLE_GAP, f"{name} min gap {min_gap} < {V2_MIN_NEEDLE_GAP}"


def test_tier_m_iso_param_parity() -> None:
    keys = ("v2_transformer_pp", "v2_gated_deltanet", "v3_native_sleep_deltanet", "v3_multiscale_deltanet", "v35_residual_sleep_deltanet")
    counts = {mk: count_trainable_params(build_v2_model(mk, tier="tier_m")) for mk in keys}
    ref = counts["v2_gated_deltanet"]
    for mk, cnt in counts.items():
        rel = abs(cnt - ref) / ref
        assert rel <= 0.005, f"tier_m iso-param drift for {mk}: {cnt:,} vs ref {ref:,} ({rel:.3%})"


@pytest.mark.parametrize("seq_len", [128, 150])
def test_wy_return_err_exact_prewrite_residual(seq_len: int) -> None:
    """Prove chunk_gated_deltanet_wy(return_err=True) equals exact token-by-token v_t - alpha_t * k_t S_{t-1}."""
    q, k, v, beta, log_g, s0 = _make_deltanet_inputs(seq_len=seq_len, d_k=32, seed=53)
    o_wy, st_wy, err_wy = chunk_gated_deltanet_wy(
        q, k, v, beta, log_g, initial_state=s0, chunk_size=64, backend="wy_pytorch", return_err=True
    )
    # Exact token-by-token pre-write residual reference
    state = s0.float().clone()
    ref_errs = []
    for t in range(seq_len):
        alpha = torch.exp(log_g[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        state_dec = state * alpha
        k_t = k[:, :, t, :].float()
        v_t = v[:, :, t, :].float()
        pred = torch.einsum("bhk,bhkv->bhv", k_t, state_dec)
        e_t = v_t - pred
        ref_errs.append(e_t)
        state = state_dec + torch.einsum("bhk,bhv->bhkv", k_t, e_t * beta[:, :, t].unsqueeze(-1))
    err_ref = torch.stack(ref_errs, dim=2)
    diff = (err_ref - err_wy).abs().max().item()
    assert diff < 1e-4, f"WY exact pre-write residual diff: {diff}"

    # Verify padding (beta=0) stays strictly finite and zero
    beta_pad = beta.clone()
    beta_pad[:, :, -5:] = 0.0
    _, _, err_pad = chunk_gated_deltanet_wy(
        q, k, v, beta_pad, log_g, initial_state=s0, chunk_size=64, backend="wy_pytorch", return_err=True
    )
    assert torch.isfinite(err_pad).all()
    assert float(err_pad[:, :, -5:].abs().max().item()) == 0.0


def test_v35_residual_sleep_verified_homeostasis_and_contrast() -> None:
    from brain_v2.layers import ResidualSleepGatedDeltaNetLayer

    torch.manual_seed(29)
    m = build_v2_model(
        "v35_residual_sleep_deltanet", tier="tier_s", vocab_size=512, d_model=128, n_heads=2, d_head=64,
        n_layers=4, d_ff=256, v3_buf_seg=64, v3_macro_seg=128, v3_norm_cap_head=6.0, swa_window=64,
    )
    m.eval()
    x = torch.randint(4, 512, (2, 256))
    with torch.no_grad():
        _, _, st0, _ = m.forward_hidden(x, sleep_steps=0)
        sleep_pairs = [(lyr, ls) for lyr, ls in zip(m.layers, st0.layers) if isinstance(lyr, ResidualSleepGatedDeltaNetLayer)]
        assert len(sleep_pairs) >= 1
        for lyr, ls in sleep_pairs:
            assert float(ls.s_slow.abs().max().item()) == 0.0
            # Surprise z-standardization must produce crisp salience contrast (std > 0.12 vs v3's flat 0.04)
            assert (lyr._last_sal_std or 0.0) > 0.12, f"Low v35 salience std: {lyr._last_sal_std}"
        err0 = sum(float(lyr._weighted_residual_err(ls.s_slow, ls.buf_k, ls.buf_v, ls.buf_sal).item()) for lyr, ls in sleep_pairs) / len(sleep_pairs)
        _, info_long = m.sleep_consolidate(st0, max_sleep_steps=12, adaptive=False)
    # Verified sleep gate guarantees monotonically non-increasing error trace & strict SHY cap
    assert info_long["max_head_norm"] <= 6.0 + 1e-4
    tr = info_long["err_trace"]
    for i in range(1, len(tr)):
        assert tr[i] <= tr[i - 1] + 1e-5, f"Verified sleep error increased: {tr}"
    assert tr[-1] < 0.65 * err0, f"v35 sleep error drop too small: {err0:.4f} -> {tr[-1]:.4f}"
