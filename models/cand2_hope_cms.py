"""Candidate 2: HOPE Continuum Memory System (arXiv:2512.24695).

Three-tier FP32 continual memory updated at nested frequencies:
  - Tier 0 (Fast, sub-chunk C=16): vectorized chunk-parallel delta-rule matrix M0.
  - Tier 1 (Medium, every day): batched 2-layer nonlinear MLP memory M1 with analytic
    surprise gradient + momentum.
  - Tier 2 (Slow, every 2 days): slow associative matrix M2 consolidated from M1 and
    day summary via surprise-weighted delta updates.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    D_MODEL,
    L_DAY,
    LocalContextStem,
    MultiHeadCrossAttention,
    MultiHeadSelfAttention,
    N_HEADS,
    RMSNorm,
    SharedTokenEmbedder,
    SwiGLU,
    TiedEntityHead,
    TransformerBlock,
)


def _fp32_ctx(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device.type, enabled=False)
    return nullcontext()


@dataclass
class HOPEMemState:
    m0: torch.Tensor   # [B, H, d_h, d_h] fast sub-chunk delta matrix (FP32)
    w1: torch.Tensor   # [B, d, h_m] medium daily MLP layer 1 (FP32)
    w2: torch.Tensor   # [B, h_m, d] medium daily MLP layer 2 (FP32)
    s1: torch.Tensor   # [B, d, h_m] medium MLP momentum 1 (FP32)
    s2: torch.Tensor   # [B, h_m, d] medium MLP momentum 2 (FP32)
    m2: torch.Tensor   # [B, H, d_h, d_h] slow bi-daily associative matrix (FP32)
    sm2: torch.Tensor  # [B, H, d_h, d_h] slow matrix momentum (FP32)


class HOPEQueryBlock(nn.Module):
    """MAC query decoder block reading all 3 memory tiers and last_day_tokens."""

    def __init__(self, dim: int = D_MODEL, n_heads: int = N_HEADS, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.norm_q = RMSNorm(dim)
        self.self_attn = MultiHeadSelfAttention(dim, n_heads)

        self.norm_r = RMSNorm(dim)
        self.q_t0 = nn.Linear(dim, dim, bias=False)
        self.q_t1 = nn.Linear(dim, dim, bias=False)
        self.q_t2 = nn.Linear(dim, dim, bias=False)
        self.tier_fuse = nn.Linear(dim * 3, dim, bias=False)
        self.tier_gate = nn.Parameter(torch.zeros(dim))

        self.norm_c = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, n_heads)
        self.last_day_gate = nn.Parameter(torch.ones(dim))

        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio)

    def _read_matrix(self, q: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
        bsz, n_q, _ = q.shape
        qh = F.normalize(q.float().view(bsz, n_q, self.n_heads, self.head_dim), dim=-1)
        qh = qh.transpose(1, 2)  # [B, H, Q, d_h]
        out = qh @ mat.float()   # [B, H, Q, d_h]
        return out.transpose(1, 2).contiguous().view(bsz, n_q, self.dim)

    def forward(
        self,
        q: torch.Tensor,
        rel_proj_hint: torch.Tensor,
        mem_state: HOPEMemState,
        last_day_ctx: torch.Tensor,
        last_day_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = q.dtype
        q = q + self.self_attn(self.norm_q(q), use_rope=False)

        qr = self.norm_r(q + rel_proj_hint)
        with _fp32_ctx(q.device):
            qr_f = qr.float()
            r0 = self._read_matrix(self.q_t0(qr_f), mem_state.m0)
            q1 = F.normalize(self.q_t1(qr_f), dim=-1)
            r1 = F.silu(torch.bmm(q1, mem_state.w1.float()))
            r1 = torch.bmm(r1, mem_state.w2.float())
            r2 = self._read_matrix(self.q_t2(qr_f), mem_state.m2)
            mem_cat = torch.cat([r0, r1, r2], dim=-1).to(dtype=orig_dtype)
        q = q + torch.tanh(self.tier_gate.to(dtype=orig_dtype) + 0.5) * self.tier_fuse(mem_cat)

        ca = self.cross_attn(self.norm_c(q), self.norm_kv(last_day_ctx))
        if last_day_mask is not None:
            ca = ca * last_day_mask.to(dtype=ca.dtype)
        q = q + torch.tanh(self.last_day_gate.to(dtype=orig_dtype)) * ca
        q = q + self.ffn(self.norm_f(q))
        return q


class HOPECMSModel(BaseBrainModel):
    """HOPE 3-tier Continuum Memory System with surprise-conditioned self-modifying gates."""

    name = "cand2_hope_cms"
    uses_full_context = False
    supports_sleep_scaling = False

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        sub_chunk: int = 16,
        mlp_mem_dim: int = 96,
        slow_period: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        if L_DAY % sub_chunk != 0:
            raise ValueError(f"L_DAY={L_DAY} must be divisible by sub_chunk={sub_chunk}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sub_chunk = sub_chunk
        self.mlp_mem_dim = mlp_mem_dim
        self.slow_period = slow_period
        self.last_day_drop_p = 0.0

        self.embedder = SharedTokenEmbedder(d_model)
        self.local_stem = LocalContextStem(d_model, kernel_size=4)
        self.encoder = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=3.5, max_seq_len=L_DAY) for _ in range(2)]
        )
        self.enc_norm = RMSNorm(d_model)

        # Tier 0 (fast sub-chunk delta matrix) projections & self-modifying gate network.
        self.t0_k = nn.Linear(d_model, d_model, bias=False)
        self.t0_v = nn.Linear(d_model, d_model, bias=False)
        self.t0_write_gate = nn.Linear(d_model, n_heads)
        self.t0_mod_gate = nn.Sequential(
            nn.Linear(d_model + n_heads, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads * 2),
        )

        # Tier 1 (medium daily MLP memory) projections & self-modifying gate network.
        self.t1_k = nn.Linear(d_model, d_model, bias=False)
        self.t1_v = nn.Linear(d_model, d_model, bias=False)
        self.t1_write_gate = nn.Linear(d_model, 1)
        self.t1_mod_gate = nn.Sequential(
            nn.Linear(d_model + 1, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 3),  # (alpha1, eta1, mu1)
        )

        # Tier 2 (slow bi-daily associative memory) projections & self-modifying gate network.
        self.t2_k = nn.Linear(d_model, d_model, bias=False)
        self.t2_v = nn.Linear(d_model, d_model, bias=False)
        self.t2_from_m1 = nn.Linear(d_model, d_model, bias=False)
        self.t2_write_gate = nn.Linear(d_model, n_heads)
        self.t2_mod_gate = nn.Sequential(
            nn.Linear(d_model + n_heads, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads * 3),  # (alpha2, beta2, mu2)
        )

        # Fixed seeded associative base templates for M1 (avoids dead meta-init gradients under
        # stop-grad day carries while giving nonzero day-0 MLP gradients).
        gen = torch.Generator(device="cpu").manual_seed(20260402)
        w1_base = torch.randn(1, d_model, mlp_mem_dim, generator=gen) * (0.25 * (d_model ** -0.5))
        w2_base = torch.randn(1, mlp_mem_dim, d_model, generator=gen) * (0.25 * (mlp_mem_dim ** -0.5))
        self.register_buffer("w1_base", w1_base)
        self.register_buffer("w2_base", w2_base)

        # Query encoder & 3-layer MAC decoder (concat 5 slots + shared rel_proj for zero-shot OOD 3-hop).
        self.q_proj = nn.Linear(5 * d_model, d_model, bias=False)
        self.rel_proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            # Slot 4 (r3) is always PAD=0 in training; keep it zero so OOD 3-hop gets clean rel_proj signal.
            self.q_proj.weight[:, 4 * d_model :].zero_()
        self.decoder = nn.ModuleList(
            [HOPEQueryBlock(d_model, n_heads, mlp_ratio=3.0) for _ in range(3)]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

        # Initialize decay gates toward stable retention, write gates selective.
        with torch.no_grad():
            self.t0_mod_gate[-1].bias[:n_heads].fill_(2.5)
            self.t0_mod_gate[-1].bias[n_heads:].fill_(-0.2)
            self.t1_mod_gate[-1].bias[0].fill_(2.5)   # alpha1
            self.t1_mod_gate[-1].bias[1].fill_(-1.0)  # eta1
            self.t1_mod_gate[-1].bias[2].fill_(0.0)   # mu1
            self.t2_mod_gate[-1].bias[:n_heads].fill_(3.0)
            self.t2_mod_gate[-1].bias[n_heads : 2 * n_heads].fill_(-0.5)
            self.t2_mod_gate[-1].bias[2 * n_heads :].fill_(0.0)

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        x = self.local_stem(self.embedder(day_tokens))
        for blk in self.encoder:
            x = blk(x, use_rope=True)
        return self.enc_norm(x)

    def init_memory(self, batch_size: int, device: torch.device) -> HOPEMemState:
        zeros_mat = torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32)
        w1 = self.w1_base.to(device=device, dtype=torch.float32).expand(batch_size, -1, -1).contiguous()
        w2 = self.w2_base.to(device=device, dtype=torch.float32).expand(batch_size, -1, -1).contiguous()
        s1 = torch.zeros_like(w1)
        s2 = torch.zeros_like(w2)
        return HOPEMemState(
            m0=zeros_mat,
            w1=w1,
            w2=w2,
            s1=s1,
            s2=s2,
            m2=zeros_mat.clone(),
            sm2=zeros_mat.clone(),
        )

    def _chunk_delta_update(
        self,
        mat: torch.Tensor,
        k_tok: torch.Tensor,
        v_tok: torch.Tensor,
        gate_tok: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        # k_tok, v_tok: [B, H, C, d_h]; gate_tok: [B, H, C, 1]; alpha, beta: [B, H, 1, 1]
        k_n = F.normalize(k_tok, dim=-1)
        pred = k_n @ mat
        err = v_tok - pred
        w = beta * gate_tok
        # Gershgorin row-sum normalization keeps delta step spectrally stable without linalg.solve.
        gram = k_n @ k_n.transpose(-2, -1)
        denom = (w * gram.abs().sum(dim=-1, keepdim=True)).clamp_min(1.0)
        kw = k_n * (w / denom)
        return alpha * mat + (kw.transpose(-2, -1) @ err)

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: HOPEMemState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[HOPEMemState, Dict[str, torch.Tensor]]:
        del sleep_steps
        h_day = self._encode_day(day_tokens)
        bsz, seq_len, _ = h_day.shape
        n_chunks = seq_len // self.sub_chunk

        with _fp32_ctx(day_tokens.device):
            # Differentiable day-to-day carries so query CE trains Day-0 writes directly.
            h_day_f = h_day.float()
            m0 = mem_state.m0.float()
            w1 = mem_state.w1.float()
            w2 = mem_state.w2.float()
            s1 = mem_state.s1.float()
            s2 = mem_state.s2.float()
            m2 = mem_state.m2.float()
            sm2 = mem_state.sm2.float()

            # ---- Tier 0: Fast sub-chunk (C=16) delta-rule updates ----
            k0_all = self.t0_k(h_day_f).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            v0_all = self.t0_v(h_day_f).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            g0_all = torch.sigmoid(self.t0_write_gate(h_day_f)).permute(0, 2, 1).unsqueeze(-1)
            h_chunks = h_day_f.view(bsz, n_chunks, self.sub_chunk, self.d_model)

            k0_chunks = k0_all.view(bsz, self.n_heads, n_chunks, self.sub_chunk, self.head_dim)
            v0_chunks = v0_all.view(bsz, self.n_heads, n_chunks, self.sub_chunk, self.head_dim)
            g0_chunks = g0_all.view(bsz, self.n_heads, n_chunks, self.sub_chunk, 1)

            for c in range(n_chunks):
                kc = k0_chunks[:, :, c]
                vc = v0_chunks[:, :, c]
                gc = g0_chunks[:, :, c]
                kn = F.normalize(kc, dim=-1)
                err_norm = (kn @ m0 - vc).norm(dim=-1).mean(dim=-1)  # [B, H]
                summary = torch.cat([h_chunks[:, c].mean(dim=1), err_norm], dim=-1)
                mod0 = self.t0_mod_gate(summary)
                alpha0 = torch.sigmoid(mod0[:, : self.n_heads]).view(bsz, self.n_heads, 1, 1)
                beta0 = torch.sigmoid(mod0[:, self.n_heads :]).view(bsz, self.n_heads, 1, 1)
                m0 = self._chunk_delta_update(m0, kc, vc, gc, alpha0, beta0)

            # ---- Tier 1: Medium daily 2-layer MLP memory (analytic surprise grad + momentum) ----
            k1 = F.normalize(self.t1_k(h_day_f), dim=-1)              # [B, L, d]
            v1 = self.t1_v(h_day_f)                                   # [B, L, d]
            g1 = torch.sigmoid(self.t1_write_gate(h_day_f))           # [B, L, 1]

            z1 = torch.bmm(k1, w1)                                    # [B, L, h_m]
            a1 = F.silu(z1)
            pred1 = torch.bmm(a1, w2)                                 # [B, L, d]
            diff1 = (pred1 - v1) * g1
            g1_mass = g1.sum(dim=1, keepdim=True).clamp_min(1.0)      # [B, 1, 1]
            err1_norm = ((pred1 - v1).norm(dim=-1, keepdim=True) * g1).sum(dim=1) / g1_mass.squeeze(-1)

            sig_z = torch.sigmoid(z1)
            dsilu = sig_z * (1.0 + z1 * (1.0 - sig_z))
            dw2 = torch.bmm(a1.transpose(1, 2), diff1) / g1_mass
            da1 = torch.bmm(diff1, w2.transpose(1, 2))
            dw1 = torch.bmm(k1.transpose(1, 2), da1 * dsilu) / g1_mass

            # Smooth per-sample norm bound prevents exploding updates in long horizons.
            n1 = dw1.flatten(1).norm(dim=-1).view(bsz, 1, 1)
            n2 = dw2.flatten(1).norm(dim=-1).view(bsz, 1, 1)
            dw1 = dw1 * (1.0 / (1.0 + n1))
            dw2 = dw2 * (1.0 / (1.0 + n2))

            day_mean = h_day_f.mean(dim=1)
            mod1 = self.t1_mod_gate(torch.cat([day_mean, err1_norm], dim=-1))
            alpha1 = torch.sigmoid(mod1[:, 0]).view(bsz, 1, 1)
            eta1 = (0.5 * torch.sigmoid(mod1[:, 1])).view(bsz, 1, 1)
            mu1 = (0.9 * torch.sigmoid(mod1[:, 2])).view(bsz, 1, 1)

            s1 = mu1 * s1 - eta1 * dw1
            s2 = mu1 * s2 - eta1 * dw2
            w1 = alpha1 * w1 + s1
            w2 = alpha1 * w2 + s2

            # ---- Tier 2: Slow bi-daily associative consolidation ----
            # Keep carry differentiable so Day-0/1 writes feeding Tier-2 receive query CE gradients.
            if (day_idx + 1) % self.slow_period == 0:
                m2_prev = m2
                sm2_prev = sm2

                m1_read = torch.bmm(F.silu(torch.bmm(k1, w1)), w2)
                v2_src = self.t2_v(h_day_f) + self.t2_from_m1(m1_read)
                k2 = self.t2_k(h_day_f).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
                v2 = v2_src.view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
                g2 = torch.sigmoid(self.t2_write_gate(h_day_f)).permute(0, 2, 1).unsqueeze(-1)

                k2n = F.normalize(k2, dim=-1)
                err2 = v2 - (k2n @ m2_prev)
                err2_norm = (err2.norm(dim=-1, keepdim=True) * g2).sum(dim=-2).squeeze(-1) / g2.sum(dim=-2).squeeze(-1).clamp_min(1.0)
                mod2 = self.t2_mod_gate(torch.cat([day_mean, err2_norm], dim=-1))
                alpha2 = torch.sigmoid(mod2[:, : self.n_heads]).view(bsz, self.n_heads, 1, 1)
                beta2 = torch.sigmoid(mod2[:, self.n_heads : 2 * self.n_heads]).view(bsz, self.n_heads, 1, 1)
                mu2 = (0.85 * torch.sigmoid(mod2[:, 2 * self.n_heads :])).view(bsz, self.n_heads, 1, 1)

                gram2 = k2n @ k2n.transpose(-2, -1)
                w2_eff = beta2 * g2
                denom2 = (w2_eff * gram2.abs().sum(dim=-1, keepdim=True)).clamp_min(1.0)
                kw2 = k2n * (w2_eff / denom2)
                delta2 = kw2.transpose(-2, -1) @ err2
                sm2 = mu2 * sm2_prev + delta2
                m2 = alpha2 * m2_prev + sm2

        aux = {"aux_loss": day_tokens.new_zeros((), dtype=torch.float32)}
        return HOPEMemState(m0=m0, w1=w1, w2=w2, s1=s1, s2=s2, m2=m2, sm2=sm2), aux

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: HOPEMemState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_q, _ = query_tokens.shape
        q_emb = self.embedder(query_tokens)  # [B, Q, 5, d]
        q_state = self.q_proj(q_emb.reshape(bsz, n_q, -1))

        last_day_ctx = self._encode_day(last_day_tokens)

        last_day_mask = None
        if self.training and self.last_day_drop_p > 0.0:
            keep = (torch.rand(bsz, 1, 1, device=query_tokens.device) >= self.last_day_drop_p).float()
            last_day_mask = keep

        # Shared per-layer positional relation hints (positions 2, 3, 4; PAD=0 embeds to zero).
        rel_slots = self.rel_proj(q_emb[:, :, 2:5, :])
        for layer_idx, blk in enumerate(self.decoder):
            rel_hint = rel_slots[:, :, min(layer_idx, rel_slots.shape[2] - 1), :]
            q_state = blk(q_state, rel_hint, mem_state, last_day_ctx, last_day_mask=last_day_mask)

        return self.head(self.out_norm(q_state))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return HOPECMSModel(d_model=d_model)
