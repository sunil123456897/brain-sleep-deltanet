"""Candidate 4: SleepGate (arXiv:2603.14517).

Fixed-capacity episodic slot bank (K=48) + compact fast matrix memory (strictly O(1) in D).
Neural slot cross-attention extracts candidate fact slots without hardcoded token parsing.
At day boundary:
  - sleep_steps == 0: wake-only FIFO append without conflict erasure or downscaling.
  - sleep_steps >= 1: N micro-cycles of conflict-aware temporal tagging, attention-entropy
    triggered forgetting + synaptic downscaling, competitive soft-gated slot consolidation,
    and surviving-slot matrix replay.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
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
class SleepGateMemState:
    keys: torch.Tensor       # [B, K, d] FP32
    vals: torch.Tensor       # [B, K, d] FP32
    ages: torch.Tensor       # [B, K] FP32
    saliences: torch.Tensor  # [B, K] FP32
    m_fast: torch.Tensor     # [B, H, d_h, d_h] FP32


class SleepGateQueryBlock(nn.Module):
    """Query decoder block attending over salience-biased slots + M_fast + last_day_tokens."""

    def __init__(self, dim: int = D_MODEL, n_heads: int = N_HEADS, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.norm_q = RMSNorm(dim)
        self.self_attn = MultiHeadSelfAttention(dim, n_heads)

        self.norm_r = RMSNorm(dim)

        # Direct salience-biased slot associative cross-attention.
        self.slot_q = nn.Linear(dim, dim, bias=False)
        self.slot_k = nn.Linear(dim, dim, bias=False)
        self.slot_v = nn.Linear(dim, dim, bias=False)
        self.slot_out = nn.Linear(dim, dim, bias=False)
        self.slot_sal_bias = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.slot_age_bias = nn.Parameter(torch.tensor(-0.05, dtype=torch.float32))
        self.slot_scale = nn.Parameter(torch.tensor(dim ** -0.5, dtype=torch.float32))

        # Fast matrix memory read.
        self.mat_q = nn.Linear(dim, dim, bias=False)
        self.mat_out = nn.Linear(dim, dim, bias=False)
        self.mem_gate = nn.Parameter(torch.zeros(dim))

        # Last-day window cross-attention.
        self.norm_c = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, n_heads)
        self.last_day_gate = nn.Parameter(torch.ones(dim))

        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio)

    def forward(
        self,
        q: torch.Tensor,
        rel_proj_hint: torch.Tensor,
        mem_state: SleepGateMemState,
        last_day_ctx: torch.Tensor,
        last_day_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_q, _ = q.shape
        orig_dtype = q.dtype

        q = q + self.self_attn(self.norm_q(q), use_rope=False)
        qr = self.norm_r(q + rel_proj_hint)

        with _fp32_ctx(q.device):
            qr_f = qr.float()
            keys = mem_state.keys.float()
            vals = mem_state.vals.float()
            sal = mem_state.saliences.float()
            ages = mem_state.ages.float()

            sq = self.slot_q(qr_f).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
            sk = self.slot_k(keys).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)
            sv = self.slot_v(vals).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)

            logits = (sq @ sk.transpose(-2, -1)) * (self.slot_scale.float().clamp(0.05, 4.0) * (self.head_dim ** 0.5))
            sal_bias = self.slot_sal_bias.float() * torch.log(sal.clamp_min(1e-4))
            age_bias = self.slot_age_bias.float() * (ages / 12.0)
            logits = logits + (sal_bias + age_bias).view(bsz, 1, 1, -1)
            attn = F.softmax(logits, dim=-1)
            s_read = (attn @ sv).transpose(1, 2).contiguous().view(bsz, n_q, self.dim)
            s_read = self.slot_out(s_read).to(dtype=orig_dtype)

            mq = F.normalize(self.mat_q(qr_f).view(bsz, n_q, self.n_heads, self.head_dim), dim=-1).transpose(1, 2)
            m_read = (mq @ mem_state.m_fast.float()).transpose(1, 2).contiguous().view(bsz, n_q, self.dim)
            m_read = self.mat_out(m_read).to(dtype=orig_dtype)

        q = q + s_read + torch.tanh(self.mem_gate.to(dtype=orig_dtype) + 0.5) * m_read

        ca = self.cross_attn(self.norm_c(q), self.norm_kv(last_day_ctx))
        if last_day_mask is not None:
            ca = ca * last_day_mask.to(dtype=ca.dtype)
        q = q + torch.tanh(self.last_day_gate.to(dtype=orig_dtype)) * ca
        q = q + self.ffn(self.norm_f(q))
        return q


class SleepGateModel(BaseBrainModel):
    """SleepGate episodic slot bank with conflict-aware erasure and synaptic downscaling."""

    name = "cand4_sleepgate"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        k_slots: int = 48,
        n_extract: int = 16,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.k_slots = k_slots
        self.n_extract = n_extract
        self.last_day_drop_p = 0.0

        self.embedder = SharedTokenEmbedder(d_model)
        self.local_stem = LocalContextStem(d_model, kernel_size=4)
        self.encoder = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=3.5, max_seq_len=L_DAY) for _ in range(2)]
        )
        self.enc_norm = RMSNorm(d_model)

        # Purely neural slot cross-attention extractor (zero hardcoded token parsing).
        self.extract_q = nn.Parameter(torch.randn(1, n_extract, d_model) * 0.05)
        self.extract_block = CrossAttnBlockLite(d_model, n_heads, mlp_ratio=2.5)
        self.cand_k = nn.Linear(d_model, d_model, bias=False)
        self.cand_v = nn.Linear(d_model, d_model, bias=False)
        self.cand_conf = nn.Linear(d_model, 1)

        # Conflict-Aware Temporal Tagger & Attention-Entropy Trigger.
        self.gamma_k = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        self.tau_k = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
        self.ent_temp = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.ent_proj = nn.Linear(1, 1)
        self.forget_net = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.downscale_rate = nn.Parameter(torch.tensor(-2.2, dtype=torch.float32))  # sigmoid ~0.10
        self.age_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.age_tau = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.write_temp = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))

        # Sleep-cycle slot consolidation refiner (active during multi-pass sleep N>=1).
        self.sleep_refine = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.sleep_refine_gate = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

        # Compact fast matrix memory projections.
        self.mat_k = nn.Linear(d_model, d_model, bias=False)
        self.mat_v = nn.Linear(d_model, d_model, bias=False)
        self.mat_alpha = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.mat_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.mat_replay_beta = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        # Query encoder & 3-layer decoder (concat 5 slots + shared rel_proj for zero-shot OOD 3-hop).
        self.q_proj = nn.Linear(5 * d_model, d_model, bias=False)
        self.rel_proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.q_proj.weight[:, 4 * d_model :].zero_()
        self.decoder = nn.ModuleList(
            [SleepGateQueryBlock(d_model, n_heads, mlp_ratio=3.0) for _ in range(3)]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

        with torch.no_grad():
            self.cand_conf.bias.fill_(0.5)
            self.forget_net[-1].bias.fill_(1.5)
            self.ent_proj.bias.fill_(0.5)

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        x = self.local_stem(self.embedder(day_tokens))
        for blk in self.encoder:
            x = blk(x, use_rope=True)
        return self.enc_norm(x)

    def init_memory(self, batch_size: int, device: torch.device) -> SleepGateMemState:
        return SleepGateMemState(
            keys=torch.zeros(batch_size, self.k_slots, self.d_model, device=device, dtype=torch.float32),
            vals=torch.zeros(batch_size, self.k_slots, self.d_model, device=device, dtype=torch.float32),
            ages=torch.full((batch_size, self.k_slots), 12.0, device=device, dtype=torch.float32),
            saliences=torch.zeros(batch_size, self.k_slots, device=device, dtype=torch.float32),
            m_fast=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32),
        )

    def _delta_matrix_write(
        self,
        m_fast: torch.Tensor,
        keys_vec: torch.Tensor,
        vals_vec: torch.Tensor,
        weights: torch.Tensor,
        alpha_logit: torch.Tensor,
        beta_logit: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_items, _ = keys_vec.shape
        kh = F.normalize(keys_vec.view(bsz, n_items, self.n_heads, self.head_dim), dim=-1).transpose(1, 2)
        vh = vals_vec.view(bsz, n_items, self.n_heads, self.head_dim).transpose(1, 2)
        wh = weights.view(bsz, 1, n_items, 1)

        alpha = torch.sigmoid(alpha_logit.float())
        beta = torch.sigmoid(beta_logit.float())
        err = vh - (kh @ m_fast)
        gram = kh @ kh.transpose(-2, -1)
        w_eff = beta * wh
        denom = (w_eff * gram.abs().sum(dim=-1, keepdim=True)).clamp_min(1.0)
        kw = kh * (w_eff / denom)
        return alpha * m_fast + (kw.transpose(-2, -1) @ err)

    def _extract_candidates(self, h_day: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = h_day.shape[0]
        q_ext = self.extract_q.to(dtype=h_day.dtype).expand(bsz, -1, -1)
        z = self.extract_block(q_ext, h_day)
        k_new = F.normalize(self.cand_k(z).float(), dim=-1)
        v_new = self.cand_v(z).float()
        w_conf = torch.sigmoid(self.cand_conf(z).float()).squeeze(-1)  # [B, M]
        return k_new, v_new, w_conf

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: SleepGateMemState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[SleepGateMemState, Dict[str, torch.Tensor]]:
        del day_idx
        h_day = self._encode_day(day_tokens)

        k_new, v_new, w_conf = self._extract_candidates(h_day)
        n_new = k_new.shape[1]

        with _fp32_ctx(day_tokens.device):
            # Differentiable day-to-day carries so query CE trains Day-0 writes directly.
            keys = mem_state.keys.float()
            vals = mem_state.vals.float()
            ages = mem_state.ages.float() + 1.0
            saliences = mem_state.saliences.float()
            m_fast = mem_state.m_fast.float()

            if sleep_steps <= 0:
                # Wake-only FIFO baseline: replace oldest M slots, no conflict erasure/downscaling.
                fifo_idx = torch.argsort(ages, dim=-1, descending=True)[:, :n_new]
                idx_d = fifo_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
                g_w = w_conf.unsqueeze(-1)
                old_k = keys.gather(1, idx_d)
                old_v = vals.gather(1, idx_d)
                old_s = saliences.gather(1, fifo_idx)
                old_a = ages.gather(1, fifo_idx)

                keys = keys.scatter(1, idx_d, g_w * k_new + (1.0 - g_w) * old_k)
                vals = vals.scatter(1, idx_d, g_w * v_new + (1.0 - g_w) * old_v)
                saliences = saliences.scatter(1, fifo_idx, w_conf * w_conf + (1.0 - w_conf) * old_s)
                ages = ages.scatter(1, fifo_idx, (1.0 - w_conf) * old_a)

                mk = self.mat_k(k_new)
                mv = self.mat_v(v_new)
                m_fast = self._delta_matrix_write(m_fast, mk, mv, w_conf, self.mat_alpha, self.mat_beta)
            else:
                gamma_k = F.softplus(self.gamma_k.float())
                tau_k = self.tau_k.float().clamp(-0.5, 0.99)
                ent_temp = F.softplus(self.ent_temp.float())
                ds_rate = torch.sigmoid(self.downscale_rate.float()) * 0.25
                age_scale = F.softplus(self.age_scale.float())
                age_tau = self.age_tau.float().clamp(0.0, 24.0)
                w_temp = F.softplus(self.write_temp.float())
                log_k = math.log(self.k_slots)

                # Initial conflict-aware wake+sleep cycles.
                for cyc in range(sleep_steps):
                    keys_n = F.normalize(keys, dim=-1)
                    vals_n = F.normalize(vals, dim=-1)
                    vnew_n = F.normalize(v_new, dim=-1)

                    # New-vs-bank conflict-aware temporal tagger.
                    sim_k = torch.bmm(k_new, keys_n.transpose(1, 2))             # [B, M, K]
                    div_v = 0.5 * (1.0 - torch.bmm(vnew_n, vals_n.transpose(1, 2)))  # [B, M, K] in [0, 1]
                    conflict_pair = (
                        torch.sigmoid(gamma_k * (sim_k - tau_k))
                        * div_v
                        * w_conf.unsqueeze(-1)
                        * saliences.unsqueeze(1)
                    )
                    c_slot = conflict_pair.max(dim=1).values  # [B, K]

                    # On deeper sleep cycles (cyc >= 1), also suppress older stale slots via
                    # bank-vs-bank temporal conflict detection.
                    if cyc >= 1:
                        sim_bb = torch.bmm(keys_n, keys_n.transpose(1, 2))
                        div_bb = 0.5 * (1.0 - torch.bmm(vals_n, vals_n.transpose(1, 2)))
                        older = (ages.unsqueeze(1) > ages.unsqueeze(2)).float()  # i newer than j
                        bb_pair = (
                            torch.sigmoid(gamma_k * (sim_bb - tau_k))
                            * div_bb
                            * older
                            * saliences.unsqueeze(2)
                            * saliences.unsqueeze(1)
                        )
                        c_bb = bb_pair.max(dim=1).values
                        c_slot = torch.maximum(c_slot, c_bb)

                    # Attention-entropy trigger modulating global synaptic downscaling.
                    attn_p = F.softmax(sim_k * ent_temp, dim=-1)
                    ent = -(attn_p * attn_p.clamp_min(1e-8).log()).sum(dim=-1) / log_k
                    ent_trigger = torch.sigmoid(self.ent_proj(ent.mean(dim=-1, keepdim=True)))

                    # Forgetting gate: active conflict erasure + age-weighted synaptic downscaling.
                    f_in = torch.stack([c_slot, ages / 12.0, saliences], dim=-1)
                    forget_c = torch.sigmoid(self.forget_net(f_in)).squeeze(-1)
                    erasure = (1.0 - forget_c * c_slot.clamp(0.0, 1.0)).clamp(0.01, 1.0)
                    downscale = 1.0 - ds_rate * ent_trigger * torch.sigmoid(age_scale * (ages - age_tau))
                    saliences = (saliences * erasure * downscale).clamp(0.0, 1.0)

                    # First micro-cycle consolidates the day's new candidates into lowest-salience slots.
                    if cyc == 0:
                        evict_score = -saliences + 0.03 * ages
                        target_idx = torch.argsort(evict_score, dim=-1, descending=True)[:, :n_new]
                        idx_d = target_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
                        old_k = keys.gather(1, idx_d)
                        old_v = vals.gather(1, idx_d)
                        old_s = saliences.gather(1, target_idx)
                        old_a = ages.gather(1, target_idx)

                        g_w = torch.sigmoid((w_conf - old_s) * w_temp)
                        g_wd = g_w.unsqueeze(-1)
                        keys = keys.scatter(1, idx_d, g_wd * k_new + (1.0 - g_wd) * old_k)
                        vals = vals.scatter(1, idx_d, g_wd * v_new + (1.0 - g_wd) * old_v)
                        saliences = saliences.scatter(1, target_idx, g_w * w_conf + (1.0 - g_w) * old_s)
                        ages = ages.scatter(1, target_idx, (1.0 - g_w) * old_a)

                        mk = self.mat_k(k_new)
                        mv = self.mat_v(v_new)
                        m_fast = self._delta_matrix_write(m_fast, mk, mv, w_conf, self.mat_alpha, self.mat_beta)

                    # Every sleep cycle refines surviving slot values & replays survivors into M_fast.
                    ctx_cat = torch.cat([keys, vals], dim=-1)
                    v_delta = self.sleep_refine(ctx_cat)
                    ref_g = torch.sigmoid(self.sleep_refine_gate.float()) * 0.25 * saliences.unsqueeze(-1)
                    vals = vals + ref_g * v_delta

                    sk_m = self.mat_k(keys)
                    sv_m = self.mat_v(vals)
                    m_fast = self._delta_matrix_write(
                        m_fast, sk_m, sv_m, saliences, self.mat_alpha, self.mat_replay_beta
                    )

        aux = {"aux_loss": day_tokens.new_zeros((), dtype=torch.float32)}
        return SleepGateMemState(keys=keys, vals=vals, ages=ages, saliences=saliences, m_fast=m_fast), aux

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: SleepGateMemState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_q, _ = query_tokens.shape
        q_emb = self.embedder(query_tokens)
        q_state = self.q_proj(q_emb.reshape(bsz, n_q, -1))

        last_day_ctx = self._encode_day(last_day_tokens)
        last_day_mask = None
        if self.training and self.last_day_drop_p > 0.0:
            last_day_mask = (torch.rand(bsz, 1, 1, device=query_tokens.device) >= self.last_day_drop_p).float()

        rel_slots = self.rel_proj(q_emb[:, :, 2:5, :])
        for layer_idx, blk in enumerate(self.decoder):
            rel_hint = rel_slots[:, :, min(layer_idx, rel_slots.shape[2] - 1), :]
            q_state = blk(q_state, rel_hint, mem_state, last_day_ctx, last_day_mask=last_day_mask)

        return self.head(self.out_norm(q_state))


class CrossAttnBlockLite(nn.Module):
    """Lightweight neural slot-extractor block (self-attn + cross-attn + SwiGLU)."""

    def __init__(self, dim: int = D_MODEL, n_heads: int = N_HEADS, mlp_ratio: float = 2.5) -> None:
        super().__init__()
        self.norm_s = RMSNorm(dim)
        self.self_attn = MultiHeadSelfAttention(dim, n_heads)
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, n_heads)
        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio)

    def forward(self, slots: torch.Tensor, day_ctx: torch.Tensor) -> torch.Tensor:
        slots = slots + self.self_attn(self.norm_s(slots), use_rope=False)
        slots = slots + self.cross_attn(self.norm_q(slots), self.norm_kv(day_ctx))
        slots = slots + self.ffn(self.norm_f(slots))
        return slots


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return SleepGateModel(d_model=d_model)
