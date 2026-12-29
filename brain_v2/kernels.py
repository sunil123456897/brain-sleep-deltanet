"""Gated DeltaNet exact recurrence, WY chunkwise parallel solver, Triton 3.6.0 accelerator, and chunked CE.

Mathematical convention (row-vector state update, FP32 state S of shape [B, H, d_k, d_v]):
    S_t = exp(g_t) * S_{t-1} + beta_t * k_t^T (v_t - exp(g_t) * k_t S_{t-1})
    o_t = q_t S_t
where g_t <= 0 is per-head log-decay and beta_t in [0, 2] is per-head write step size.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def naive_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 token-by-token reference recurrence (mathematical correctness oracle).

    Args:
        q, k: [B, H, L, d_k]
        v:    [B, H, L, d_v]
        beta: [B, H, L]
        g:    [B, H, L] (log-decay <= 0)
        initial_state: optional [B, H, d_k, d_v]
    Returns:
        out: [B, H, L, d_v] (same dtype as q)
        final_state: [B, H, d_k, d_v] FP32
    """
    orig_dtype = q.dtype
    qf = q.float()
    kf = k.float()
    vf = v.float()
    bf = beta.float()
    gf = g.float()

    bsz, n_heads, seq_len, d_k = qf.shape
    d_v = vf.shape[-1]
    if initial_state is None:
        state = qf.new_zeros((bsz, n_heads, d_k, d_v))
    else:
        state = initial_state.float()

    outs = []
    for t in range(seq_len):
        alpha = torch.exp(gf[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        state_dec = state * alpha
        k_t = kf[:, :, t, :]  # [B, H, d_k]
        v_t = vf[:, :, t, :]  # [B, H, d_v]
        b_t = bf[:, :, t].unsqueeze(-1)  # [B, H, 1]
        pred = torch.einsum("bhk,bhkv->bhv", k_t, state_dec)
        err = (v_t - pred) * b_t
        state = state_dec + torch.einsum("bhk,bhv->bhkv", k_t, err)
        q_t = qf[:, :, t, :]
        o_t = torch.einsum("bhk,bhkv->bhv", q_t, state)
        outs.append(o_t)

    out = torch.stack(outs, dim=2).to(orig_dtype)
    return out, state


if _HAS_TRITON:
    @triton.jit
    def _build_and_inv_wy_kernel(
        k_ptr,
        beta_ptr,
        gamma_ptr,
        t_ptr,
        stride_mb,
        stride_kr,
        stride_kd,
        stride_bv,
        stride_tr,
        stride_tc,
        D: tl.constexpr,
        C: tl.constexpr,
    ):
        """Fused WY matrix build + Neumann-doubling exact inversion of (I + A) in SRAM.

        Since A is strictly lower-triangular [C, C] with C = 2^p (e.g. 64 = 2^6), A is nilpotent:
        A^C == 0! Therefore the Neumann series product:
            (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)(I + A^8)(I + A^16)(I + A^32)
        is **mathematically exact** in just log2(C) = 6 TensorCore-friendly FP32 matmuls in SRAM!
        Wait: verify!
            (I+A)(I-A) = I - A^2
            (I-A^2)(I+A^2) = I - A^4
            ...
            (I-A^32)(I+A^32) = I - A^64 = I (exact for strictly lower 64x64 A!).
        """
        pid = tl.program_id(0)
        offs_r = tl.arange(0, C)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)

        # Load K [C, D], beta [C], gamma [C]
        k = tl.load(k_ptr + pid * stride_mb + offs_r[:, None] * stride_kr + offs_d[None, :] * stride_kd).to(tl.float32)
        beta = tl.load(beta_ptr + pid * C * stride_bv + offs_r * stride_bv).to(tl.float32)
        gamma = tl.load(gamma_ptr + pid * C * stride_bv + offs_r * stride_bv).to(tl.float32)

        # Gram matrix G = K @ K^T [C, C]
        kk = tl.dot(k, tl.trans(k), input_precision="ieee")
        strict_lower = offs_r[:, None] > offs_c[None, :]
        diff = gamma[:, None] - gamma[None, :]
        diff = tl.where(strict_lower, diff, 0.0)
        diff = tl.minimum(diff, 0.0)
        decay = tl.exp(diff)
        a = tl.where(strict_lower, kk * beta[:, None] * decay, 0.0)

        # Exact nilpotent inversion via 6 squarings:
        # T = I - A; P = A @ A; for s in (2, 4, 8, 16, 32): T = T @ (I + P); P = P @ P
        eye = tl.where(offs_r[:, None] == offs_c[None, :], 1.0, 0.0).to(tl.float32)
        t_mat = eye - a
        p_mat = tl.dot(a, a, input_precision="ieee")
        t_mat = tl.dot(t_mat, eye + p_mat, input_precision="ieee")
        p_mat = tl.dot(p_mat, p_mat, input_precision="ieee")
        t_mat = tl.dot(t_mat, eye + p_mat, input_precision="ieee")
        p_mat = tl.dot(p_mat, p_mat, input_precision="ieee")
        t_mat = tl.dot(t_mat, eye + p_mat, input_precision="ieee")
        p_mat = tl.dot(p_mat, p_mat, input_precision="ieee")
        t_mat = tl.dot(t_mat, eye + p_mat, input_precision="ieee")
        p_mat = tl.dot(p_mat, p_mat, input_precision="ieee")
        t_mat = tl.dot(t_mat, eye + p_mat, input_precision="ieee")

        # Clean upper triangle strictly to zero and diagonal to 1.0
        lower_inc = offs_r[:, None] >= offs_c[None, :]
        t_mat = tl.where(lower_inc, t_mat, 0.0)
        t_mat = tl.where(offs_r[:, None] == offs_c[None, :], 1.0, t_mat)

        tl.store(t_ptr + pid * stride_tr * C + offs_r[:, None] * stride_tr + offs_c[None, :] * stride_tc, t_mat)


class _TritonBuildInvWY(torch.autograd.Function):
    """Exact FP32 Triton fused WY matrix build & inverse T = (I + A)^{-1} with exact analytic backward."""

    @staticmethod
    def forward(ctx, k: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        # k: [M, C, D], beta: [M, C], gamma: [M, C], all contiguous FP32, C=64, D power of 2
        m_cnt, c_sz, d_sz = k.shape
        t_mat = torch.empty((m_cnt, c_sz, c_sz), device=k.device, dtype=torch.float32)
        _build_and_inv_wy_kernel[(m_cnt,)](
            k,
            beta,
            gamma,
            t_mat,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            beta.stride(1),
            t_mat.stride(1),
            t_mat.stride(2),
            D=d_sz,
            C=c_sz,
            num_warps=4,
        )
        ctx.save_for_backward(k, beta, gamma, t_mat)
        return t_mat

    @staticmethod
    def backward(ctx, grad_t: torch.Tensor):
        k, beta, gamma, t_mat = ctx.saved_tensors
        c_sz = k.shape[1]
        strict_lower = torch.tril(
            torch.ones((c_sz, c_sz), device=k.device, dtype=torch.bool), diagonal=-1
        )
        # dA = -(T^T @ dT @ T^T) strictly lower
        grad_a = -torch.matmul(torch.matmul(t_mat.transpose(-1, -2), grad_t), t_mat.transpose(-1, -2))
        grad_a = grad_a.masked_fill(~strict_lower.unsqueeze(0), 0.0)

        diff = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).masked_fill(~strict_lower.unsqueeze(0), 0.0).clamp_max(0.0)
        decay = torch.exp(diff).masked_fill(~strict_lower.unsqueeze(0), 0.0)
        kk = torch.matmul(k, k.transpose(-1, -2))

        g_scaled = grad_a * decay
        grad_kk = g_scaled * beta.unsqueeze(-1)
        # kk = k @ k^T -> dk = (grad_kk + grad_kk^T) @ k
        grad_k = torch.matmul(grad_kk + grad_kk.transpose(-1, -2), k)
        grad_beta = (g_scaled * kk).sum(dim=-1)
        grad_gamma_mat = grad_a * beta.unsqueeze(-1) * kk * decay
        grad_gamma = grad_gamma_mat.sum(dim=-1) - grad_gamma_mat.sum(dim=-2)
        return grad_k, grad_beta, grad_gamma


def _solve_t_pytorch(k_c: torch.Tensor, beta_c: torch.Tensor, gamma_c: torch.Tensor) -> torch.Tensor:
    """Exact FP32 WY inverse T = (I + A)^{-1} via torch.linalg.solve_triangular.

    Shapes: k_c [M, C, d_k], beta_c [M, C], gamma_c [M, C].
    """
    c_sz = k_c.shape[1]
    strict_lower = torch.tril(
        torch.ones((c_sz, c_sz), device=k_c.device, dtype=torch.bool), diagonal=-1
    )
    diff = (gamma_c.unsqueeze(-1) - gamma_c.unsqueeze(-2)).masked_fill(~strict_lower, 0.0).clamp_max(0.0)
    decay = torch.exp(diff).masked_fill(~strict_lower, 0.0)
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    a_mat = kk * beta_c.unsqueeze(-1) * decay
    eye = torch.eye(c_sz, device=k_c.device, dtype=torch.float32).unsqueeze(0).expand(a_mat.shape[0], -1, -1)
    # Solve (I + A) T = I
    t_mat = torch.linalg.solve_triangular(eye + a_mat, eye, upper=False, unitriangular=True)
    return t_mat


def _prep_wy_chunks(
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    bf: torch.Tensor,
    gf: torch.Tensor,
    c_sz: int,
    use_triton_inv: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure parallel chunk-level WY preparation (no Python loop -> fast torch.compile for any L)."""
    bsz, n_heads, l_pad, d_k = qf.shape
    d_v = vf.shape[-1]
    n_chunks = l_pad // c_sz

    qc = qf.view(bsz, n_heads, n_chunks, c_sz, d_k)
    kc = kf.view(bsz, n_heads, n_chunks, c_sz, d_k)
    vc = vf.view(bsz, n_heads, n_chunks, c_sz, d_v)
    bc = bf.view(bsz, n_heads, n_chunks, c_sz)
    gc = gf.view(bsz, n_heads, n_chunks, c_sz)

    gamma = torch.cumsum(gc, dim=-1)
    exp_gamma = torch.exp(gamma)
    gamma_last = gamma[:, :, :, -1:]
    decay_to_last = torch.exp((gamma_last - gamma).clamp_max(0.0))

    m_cnt = bsz * n_heads * n_chunks
    kc_flat = kc.reshape(m_cnt, c_sz, d_k).contiguous()
    bc_flat = bc.reshape(m_cnt, c_sz).contiguous()
    gamma_flat = gamma.reshape(m_cnt, c_sz).contiguous()

    can_triton = (
        use_triton_inv
        and _HAS_TRITON
        and kf.is_cuda
        and c_sz == 64
        and (d_k & (d_k - 1)) == 0
        and d_k >= 16
    )
    if can_triton:
        t_flat = _TritonBuildInvWY.apply(kc_flat, bc_flat, gamma_flat)
    else:
        t_flat = _solve_t_pytorch(kc_flat, bc_flat, gamma_flat)

    t_mat = t_flat.view(bsz, n_heads, n_chunks, c_sz, c_sz)
    w_all = torch.matmul(t_mat, kc * (bc * exp_gamma).unsqueeze(-1))
    u_all = torch.matmul(t_mat, vc * bc.unsqueeze(-1))

    causal_mask = torch.tril(torch.ones((c_sz, c_sz), device=qf.device, dtype=torch.bool), diagonal=0)
    diff_c = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).masked_fill(~causal_mask, 0.0).clamp_max(0.0)
    decay_c = torch.exp(diff_c).masked_fill(~causal_mask, 0.0)
    l_intra = torch.matmul(qc, kc.transpose(-1, -2)) * decay_c

    k_scaled_all = kc * decay_to_last.unsqueeze(-1)
    exp_gamma_last = torch.exp(gamma_last).unsqueeze(-1)
    return w_all, u_all, qc, l_intra, exp_gamma, k_scaled_all, exp_gamma_last


def _chunk_scan_step(
    w_n: torch.Tensor,
    u_n: torch.Tensor,
    q_n: torch.Tensor,
    l_n: torch.Tensor,
    eg_n: torch.Tensor,
    k_sc_n: torch.Tensor,
    egl_n: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    u_tilde = u_n - torch.matmul(w_n, state)
    o_n = eg_n * torch.matmul(q_n, state) + torch.matmul(l_n, u_tilde)
    state = egl_n * state + torch.matmul(k_sc_n.transpose(-1, -2), u_tilde)
    return o_n, state


def _chunk_scan_step_with_u(
    w_n: torch.Tensor,
    u_n: torch.Tensor,
    q_n: torch.Tensor,
    l_n: torch.Tensor,
    eg_n: torch.Tensor,
    k_sc_n: torch.Tensor,
    egl_n: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_tilde = u_n - torch.matmul(w_n, state)
    o_n = eg_n * torch.matmul(q_n, state) + torch.matmul(l_n, u_tilde)
    state = egl_n * state + torch.matmul(k_sc_n.transpose(-1, -2), u_tilde)
    return o_n, state, u_tilde


_COMPILED_PREP_FN = None
_COMPILED_STEP_FN = None


def _chunk_gated_deltanet_wy_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    chunk_size: int,
    use_triton_inv: bool,
    compiled_pieces: bool = False,
    return_err: bool = False,
) -> Tuple[torch.Tensor, ...]:
    orig_dtype = q.dtype
    bsz, n_heads, seq_len, d_k = q.shape
    d_v = v.shape[-1]
    c_sz = chunk_size

    qf = q.float()
    kf = k.float()
    vf = v.float()
    bf = beta.float()
    gf = g.float().clamp_max(0.0)

    pad_len = (c_sz - (seq_len % c_sz)) % c_sz
    if pad_len > 0:
        qf = F.pad(qf, (0, 0, 0, pad_len))
        kf = F.pad(kf, (0, 0, 0, pad_len))
        vf = F.pad(vf, (0, 0, 0, pad_len))
        bf = F.pad(bf, (0, pad_len), value=0.0)
        gf = F.pad(gf, (0, pad_len), value=0.0)

    n_chunks = (seq_len + pad_len) // c_sz
    if compiled_pieces:
        global _COMPILED_PREP_FN, _COMPILED_STEP_FN
        if _COMPILED_PREP_FN is None:
            _COMPILED_PREP_FN = torch.compile(_prep_wy_chunks, dynamic=True)
            _COMPILED_STEP_FN = torch.compile(_chunk_scan_step, dynamic=True)
        w_all, u_all, qc, l_intra, exp_gamma, k_scaled_all, exp_gamma_last = _COMPILED_PREP_FN(
            qf, kf, vf, bf, gf, c_sz, False
        )
        step_fn = _COMPILED_STEP_FN
    else:
        w_all, u_all, qc, l_intra, exp_gamma, k_scaled_all, exp_gamma_last = _prep_wy_chunks(
            qf, kf, vf, bf, gf, c_sz, use_triton_inv
        )
        step_fn = _chunk_scan_step

    if initial_state is None:
        state = qf.new_zeros((bsz, n_heads, d_k, d_v))
    else:
        state = initial_state.float()

    o_chunks = []
    u_chunks = [] if return_err else None
    for n in range(n_chunks):
        if return_err:
            o_n, state, u_n_tilde = _chunk_scan_step_with_u(
                w_all[:, :, n],
                u_all[:, :, n],
                qc[:, :, n],
                l_intra[:, :, n],
                exp_gamma[:, :, n].unsqueeze(-1),
                k_scaled_all[:, :, n],
                exp_gamma_last[:, :, n],
                state,
            )
            u_chunks.append(u_n_tilde)
        else:
            o_n, state = step_fn(
                w_all[:, :, n],
                u_all[:, :, n],
                qc[:, :, n],
                l_intra[:, :, n],
                exp_gamma[:, :, n].unsqueeze(-1),
                k_scaled_all[:, :, n],
                exp_gamma_last[:, :, n],
                state,
            )
        o_chunks.append(o_n)

    out = torch.cat(o_chunks, dim=2)[:, :, :seq_len, :].to(orig_dtype)
    if return_err:
        u_cat = torch.cat(u_chunks, dim=2)[:, :, :seq_len, :]
        err_pre = u_cat / bf[:, :, :seq_len].clamp_min(1e-3).unsqueeze(-1)
        return out, state, err_pre
    return out, state


def chunk_gated_deltanet_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    backend: str = "wy_pytorch",
    return_err: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Chunkwise parallel WY Gated DeltaNet with selectable verified backend.

    Backends:
        - "wy_pytorch":  exact FP32 WY inverse via torch.linalg.solve_triangular.
        - "wy_triton":   exact FP32 Triton 3.6.0 fused WY nilpotent inverse + analytic backward.
        - "wy_compiled": loop-free torch.compile over parallel WY prep & single scan step.

    When `return_err=True`, also returns the exact FP32 pre-write prediction residual
    `e_t = v_t - exp(g_t) * (k_t @ S_{t-1})` of shape [B, H, L, d_v] (zero extra matmuls).
    """
    if backend == "wy_pytorch":
        return _chunk_gated_deltanet_wy_core(
            q, k, v, beta, g, initial_state, chunk_size,
            use_triton_inv=False, compiled_pieces=False, return_err=return_err,
        )
    if backend == "wy_triton":
        return _chunk_gated_deltanet_wy_core(
            q, k, v, beta, g, initial_state, chunk_size,
            use_triton_inv=True, compiled_pieces=False, return_err=return_err,
        )
    if backend == "wy_compiled":
        return _chunk_gated_deltanet_wy_core(
            q, k, v, beta, g, initial_state, chunk_size,
            use_triton_inv=False, compiled_pieces=True, return_err=return_err,
        )
    raise ValueError(f"Unknown Gated DeltaNet backend {backend!r}")


def _ce_chunk_fn(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    t_chunk: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    logits = F.linear(h_chunk, weight).float()
    return F.cross_entropy(logits, t_chunk, ignore_index=ignore_index, reduction="sum")


def chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 0,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Exact causal cross-entropy computed in memory-bounded chunks (saves huge 32k-vocab VRAM).

    Uses activation checkpointing per chunk when training with grad so peak VRAM scales with
    chunk_tokens * vocab_size instead of B * L * vocab_size.
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tot = h_flat.shape[0]
    valid_cnt = (t_flat != ignore_index).sum().clamp_min(1).float()

    loss_sum = h_flat.new_zeros((), dtype=torch.float32)
    use_ckpt = hidden.requires_grad and torch.is_grad_enabled()
    for start in range(0, n_tot, chunk_tokens):
        end = min(start + chunk_tokens, n_tot)
        hc = h_flat[start:end]
        tc = t_flat[start:end]
        if (tc != ignore_index).any():
            if use_ckpt:
                c_loss = checkpoint(_ce_chunk_fn, hc, lm_head_weight, tc, ignore_index, use_reentrant=False)
            else:
                c_loss = _ce_chunk_fn(hc, lm_head_weight, tc, ignore_index)
            loss_sum = loss_sum + c_loss
    return loss_sum / valid_cnt
