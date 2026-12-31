"""Stage 16 (`brain_v4`) Invariant Verification Suite: Hybrid GDN + LastKV (L1 Gate)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from brain_v2.layers import count_non_emb_params, count_trainable_params, measure_state_bytes
from brain_v2.models import build_v2_model
from brain_v4.lastkv_gdn import V4_MODEL_KEYS, build_v4_model, merge_2zone_lse, sdpa_with_lse


def test_2zone_lse_exact_parity_with_joint_sdpa_and_tiling() -> None:
    """Prove 2-zone online-softmax LSE merge + tiled K-blocks matches single joint SDPA (< 1e-5)."""
    torch.manual_seed(17)
    B, H, Sq, S1, S2, D = 2, 3, 24, 30, 48, 32
    q1 = torch.randn(B, H, Sq, D, requires_grad=True)
    k1 = torch.randn(B, H, S1, D, requires_grad=True)
    v1 = torch.randn(B, H, S1, D, requires_grad=True)
    q2 = torch.randn(B, H, Sq, D, requires_grad=True)
    k2 = torch.randn(B, H, S2, D, requires_grad=True)
    v2 = torch.randn(B, H, S2, D, requires_grad=True)

    # Disjoint masks where first 6 rows have empty Zone 2 (testing -inf safety!)
    m1 = torch.tril(torch.ones(Sq, S1, dtype=torch.bool), diagonal=S1 - Sq)
    m2 = torch.zeros(Sq, S2, dtype=torch.bool)
    for i in range(6, Sq):
        m2[i, : min(S2, i * 2)] = True

    # Reference single-softmax joint attention
    scale = 1.0 / math.sqrt(float(D))
    s_loc = torch.matmul(q1, k1.transpose(-1, -2)) * scale
    s_far = torch.matmul(q2, k2.transpose(-1, -2)) * scale
    s_all = torch.cat((s_loc.masked_fill(~m1, float("-inf")), s_far.masked_fill(~m2, float("-inf"))), dim=-1)
    v_all = torch.cat((v1, v2), dim=2)
    o_ref = torch.matmul(torch.softmax(s_all, dim=-1), v_all)

    # 2-zone online-softmax LSE merge (with aggressive tiling k_block_size=16)
    o1, l1 = sdpa_with_lse(q1, k1, v1, m1, k_block_size=16)
    o2, l2 = sdpa_with_lse(q2, k2, v2, m2, k_block_size=16)
    o_merge, l_merge = merge_2zone_lse(o1, l1, o2, l2)

    assert torch.isfinite(o_merge).all()
    assert torch.isfinite(l_merge).all()
    assert (o_ref - o_merge).abs().max().item() < 1e-5

    # Verify exact gradients (zero NaNs even on rows 0..5 where Zone 2 was completely masked!)
    w = torch.randn_like(o_ref)
    g_ref = torch.autograd.grad((o_ref * w).sum(), (q1, k1, v1, q2, k2, v2), retain_graph=True)
    g_mrg = torch.autograd.grad((o_merge * w).sum(), (q1, k1, v1, q2, k2, v2))
    for nm, a, b in zip(("q1", "k1", "v1", "q2", "k2", "v2"), g_ref, g_mrg):
        assert torch.isfinite(b).all(), f"Non-finite grad for {nm}"
        assert (a - b).abs().max().item() < 1e-4, f"Grad mismatch for {nm}: {(a - b).abs().max().item()}"


@pytest.mark.parametrize("mk", V4_MODEL_KEYS)
def test_v4_strict_causality_across_chunk_boundary(mk: str) -> None:
    torch.manual_seed(23)
    model = build_v4_model(
        mk,
        tier="tier_s",
        lastkv_chunk_size=64,
        vocab_size=512,
        d_model=128,
        n_heads=2,
        d_head=64,
        n_layers=8,
        d_ff=256,
    )
    model.eval()
    x1 = torch.randint(4, 512, (2, 192))
    x2 = x1.clone()
    # Perturb token at index 90 (inside chunk 1, after first C=64 boundary) and check 0..89.
    x2[:, 90] = (x2[:, 90] + 13) % 500 + 4
    with torch.no_grad():
        h1, _, _, _ = model.forward_hidden(x1)
        h2, _, _, _ = model.forward_hidden(x2)
    diff_before = (h1[:, :90] - h2[:, :90]).abs().max().item()
    assert diff_before == 0.0, f"{mk} causality leak before pos 90: {diff_before}"


@pytest.mark.parametrize("mk", V4_MODEL_KEYS)
def test_v4_streaming_chunk_parity(mk: str) -> None:
    """Single-shot `L=192` pass must match `3 x 64` streaming calls passing `LastKVModelState`."""
    torch.manual_seed(31)
    model = build_v4_model(
        mk,
        tier="tier_s",
        lastkv_chunk_size=64,
        vocab_size=512,
        d_model=128,
        n_heads=2,
        d_head=64,
        n_layers=8,
        d_ff=256,
    )
    model.eval()
    x = torch.randint(4, 512, (2, 192))
    with torch.no_grad():
        h_full, _, st_full, _ = model.forward_hidden(x)
        st = None
        parts = []
        for c in range(3):
            hc, _, st, _ = model.forward_hidden(x[:, c * 64 : (c + 1) * 64], state=st)
            parts.append(hc)
        h_stream = torch.cat(parts, dim=1)
    diff = (h_full - h_stream).abs().max().item()
    assert diff < 1e-4, f"{mk} streaming parity diff: {diff}"
    assert measure_state_bytes(st_full) == measure_state_bytes(st)


def test_lastkv_deep_to_shallow_cross_chunk_gradient_flow() -> None:
    """Prove gradients genuinely flow backward from chunk 1 consumer `L3` into chunk 0 donor `L7`."""
    torch.manual_seed(42)
    m_fb = build_v4_model(
        "v4_gdn_lastkv",
        tier="tier_s",
        lastkv_chunk_size=64,
        detach_donor_feedback=False,
        vocab_size=512,
        d_model=128,
        n_heads=2,
        d_head=64,
        n_layers=8,
        d_ff=256,
    )
    m_nofb = build_v4_model(
        "v4_gdn_lastkv",
        tier="tier_s",
        lastkv_chunk_size=64,
        detach_donor_feedback=True,
        vocab_size=512,
        d_model=128,
        n_heads=2,
        d_head=64,
        n_layers=8,
        d_ff=256,
    )
    m_nofb.load_state_dict(m_fb.state_dict())

    x = torch.randint(4, 512, (2, 192))  # 3 chunks of 64 -> chunk 1 & 2 L3 read chunk 0..1 L7!

    # Capture L3 output on chunk 1+2 directly so loss ONLY depends on L3 (cannot reach L7 except via donor feedback!)
    def _l3_only_grad_into_l7(mdl) -> tuple[float, float]:
        mdl.zero_grad(set_to_none=True)
        captured: list[torch.Tensor] = []
        hook = mdl.layers[3].register_forward_hook(lambda _m, _inp, out: captured.append(out[0]))
        try:
            mdl.forward_hidden(x)
        finally:
            hook.remove()
        # Loss strictly on chunk 2 (index 2) output of shallow attention layer L3!
        loss = captured[2].float().pow(2).mean()
        loss.backward()
        l7_kv_grad = float(
            (mdl.layers[7].k_proj.weight.grad.norm() + mdl.layers[7].v_proj.weight.grad.norm()).item()
            if mdl.layers[7].k_proj.weight.grad is not None
            else 0.0
        )
        l3_adp_grad = float(
            (mdl.layers[3].adapter.m_k.grad.norm() + mdl.layers[3].adapter.m_v.grad.norm()).item()
            if mdl.layers[3].adapter.m_k.grad is not None
            else 0.0
        )
        return l7_kv_grad, l3_adp_grad

    g_l7_fb, g_adp_fb = _l3_only_grad_into_l7(m_fb)
    g_l7_nofb, g_adp_nofb = _l3_only_grad_into_l7(m_nofb)
    assert g_l7_fb > 1e-5, f"Expected live L3->L7 cross-depth feedback grad, got {g_l7_fb}"
    assert g_adp_fb > 1e-5, f"Expected live DualSubspaceAdapter grad, got {g_adp_fb}"
    assert g_l7_nofb == 0.0, f"Detached control must have 0 feedback grad into L7, got {g_l7_nofb}"
    assert g_adp_nofb > 1e-5


def test_v4_iso_params_state_compression_and_cuda_bf16() -> None:
    """Verify iso-param parity vs v2_gated_deltanet, exact KV compression vs Transformer++ & global2, and CUDA BF16."""
    m_gdn = build_v2_model("v2_gated_deltanet", tier="tier_s")
    m_tf = build_v2_model("v2_transformer_pp", tier="tier_s")
    m_lkv = build_v4_model("v4_gdn_lastkv", tier="tier_s", lastkv_chunk_size=256)
    m_g2 = build_v4_model("v4_gdn_global2", tier="tier_s", lastkv_chunk_size=256)

    p_gdn = count_trainable_params(m_gdn)
    p_lkv = count_trainable_params(m_lkv)
    p_g2 = count_trainable_params(m_g2)
    assert abs(p_lkv - p_gdn) / p_gdn < 0.01, f"Iso-param drift: lkv={p_lkv} vs gdn={p_gdn}"
    assert abs(p_g2 - p_gdn) / p_gdn < 0.01, f"Iso-param drift: g2={p_g2} vs gdn={p_gdn}"

    # State bytes at L=4096 (B=1, BF16): LastKV must beat Transformer++ by >= 5.5x and global2 by >= 1.6x!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    x4k = torch.randint(4, 1000, (1, 4096), device=dev)
    with torch.no_grad(), torch.amp.autocast(dev.type, dtype=dt, enabled=(dev.type == "cuda")):
        _, _, st_tf, _ = m_tf.to(dev).eval().forward_hidden(x4k)
        _, _, st_g2, _ = m_g2.to(dev).eval().forward_hidden(x4k)
        _, _, st_lkv, _ = m_lkv.to(dev).eval().forward_hidden(x4k)
    kb_tf = measure_state_bytes(st_tf) / 1024.0
    kb_g2 = measure_state_bytes(st_g2) / 1024.0
    kb_lkv = measure_state_bytes(st_lkv) / 1024.0
    assert kb_tf / kb_lkv >= 5.5, f"Expected >=5.5x state compression vs Transformer++, got {kb_tf:.1f}/{kb_lkv:.1f}"
    assert kb_g2 / kb_lkv >= 1.6, f"Expected >=1.6x state compression vs global2, got {kb_g2:.1f}/{kb_lkv:.1f}"

    # Live BF16 fwd+bwd smoke check on L=1024 (4 chunks of 256) -> zero NaN/dead grads
    m_lkv.train()
    m_lkv.zero_grad(set_to_none=True)
    x1k = torch.randint(4, 1000, (2, 1024), device=dev)
    with torch.amp.autocast(dev.type, dtype=dt, enabled=(dev.type == "cuda")):
        h, aux, _, _ = m_lkv.forward_hidden(x1k)
        loss = h.float().pow(2).mean() + aux
    loss.backward()
    n_zero = sum(1 for p in m_lkv.parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max()) == 0.0))
    assert n_zero == 0, f"Found {n_zero} zero/None grads in v4_gdn_lastkv"
    assert all(torch.isfinite(p.grad).all() for p in m_lkv.parameters() if p.grad is not None)
