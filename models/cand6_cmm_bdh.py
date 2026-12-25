"""Candidate 6: CMM Bidirectional Controller + BDH Sparse Hebbian Synapse Memory.

Synthesizes:
- CMM (arXiv:2610.07907): Dual explicit matrix memories (M_stm, M_ltm) coordinated by a
  bidirectional Transformer controller running (1 + sleep_steps) refinement ticks at day
  boundaries with a compact neural summary of the day.
- BDH (arXiv:2509.26507): ReLU-sparse excitatory/inhibitory balanced outer-product Hebbian
  synapse matrix H_syn updated without gradient-based TTT.

Internal memory states stay strictly O(1) in episode horizon D and run in FP32 so BF16
autocast never degrades small plasticity updates or long-horizon retention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    CrossAttnBlock,
    D_MODEL,
    LocalContextStem,
    N_HEADS,
    QUERY_LEN,
    RMSNorm,
    SharedTokenEmbedder,
    TiedEntityHead,
    TransformerBlock,
)


@dataclass
class CMMBDHState:
    """Strictly O(1)-in-D FP32 continual memory state for cand6_cmm_bdh."""

    m_stm: torch.Tensor  # [B, N_STM, d_model], fp32
    m_ltm: torch.Tensor  # [B, N_LTM, d_model], fp32
    h_syn: torch.Tensor  # [B, D_HEBB, D_HEBB], fp32


class CMMBDHBrain(BaseBrainModel):
    name = "cand6_cmm_bdh"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_stm: int = 20,
        n_ltm: int = 44,
        n_pool: int = 16,
        d_hebb: int = 128,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_stm = n_stm
        self.n_ltm = n_ltm
        self.n_pool = n_pool
        self.d_hebb = d_hebb

        self.embedder = SharedTokenEmbedder(d_model=d_model)
        self.head = TiedEntityHead(self.embedder)

        # 2-layer local SWA day encoder with causal residual conv stem (bidirectional over L_DAY=80).
        self.stem = LocalContextStem(d_model=d_model, kernel_size=4)
        self.day_encoder = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, mlp_ratio=4.0, max_seq_len=max_seq_len)
                for _ in range(2)
            ]
        )
        self.day_norm = RMSNorm(d_model)

        # Neural day pooling: learned query tokens summarize the day without token-index parsing.
        self.pool_queries = nn.Parameter(torch.randn(1, n_pool, d_model) * 0.02)
        self.pool_block = CrossAttnBlock(d_model, n_heads, mlp_ratio=3.0)

        # CMM Bidirectional Controller over [M_stm; M_ltm; day_pooled].
        self.seg_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)
        self.stm_slot_emb = nn.Parameter(torch.randn(1, n_stm, d_model) * 0.02)
        self.ltm_slot_emb = nn.Parameter(torch.randn(1, n_ltm, d_model) * 0.02)
        self.controller = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, mlp_ratio=3.0, max_seq_len=max_seq_len)
                for _ in range(2)
            ]
        )
        self.ctrl_norm = RMSNorm(d_model)
        # Conservative residual tick gate prevents drift across N=0,1,2,4,8 sleep ticks.
        self.ctrl_gate = nn.Linear(d_model * 2, d_model)
        nn.init.zeros_(self.ctrl_gate.weight)
        nn.init.constant_(self.ctrl_gate.bias, -1.5)

        # Controller -> H_syn read fusion so STM/LTM can pull associative chains during sleep.
        self.ctrl_h_q = nn.Linear(d_model, d_hebb, bias=True)
        self.ctrl_h_out = nn.Linear(d_hebb, d_model, bias=False)
        self.ctrl_h_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        nn.init.constant_(self.ctrl_h_q.bias, -0.1)

        # BDH sparse positive/inhibitory balanced Hebbian synapse plasticity (FP32, no TTT).
        self.hebb_pre = nn.Linear(d_model, d_hebb, bias=True)
        self.hebb_post = nn.Linear(d_model, d_hebb, bias=True)
        self.hebb_inh = nn.Linear(d_hebb, d_hebb, bias=True)
        self.hebb_write_gate = nn.Linear(d_model, 1, bias=True)
        self.hebb_inh_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.hebb_pre.bias, -0.15)
        nn.init.constant_(self.hebb_post.bias, -0.10)
        nn.init.constant_(self.hebb_inh.bias, 0.0)
        nn.init.eye_(self.hebb_inh.weight)
        nn.init.constant_(self.hebb_write_gate.bias, -0.5)
        nn.init.constant_(self.hebb_inh_gate.bias, -0.2)

        # Memory-to-synapse sleep consolidation projections (shared with wake scaling).
        self.sleep_pre = nn.Linear(d_model, d_hebb, bias=True)
        self.sleep_post = nn.Linear(d_model, d_hebb, bias=True)
        self.sleep_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.sleep_pre.bias, -0.15)
        nn.init.constant_(self.sleep_post.bias, -0.10)
        nn.init.constant_(self.sleep_gate.bias, -1.0)

        # Small initial decay preserves Day-0 facts over D=12 ood_horizon.
        self.lam_logit = nn.Parameter(torch.tensor(-3.5, dtype=torch.float32))
        self.eta_exc_raw = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))
        self.eta_inh_raw = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))
        self.eta_sleep_raw = nn.Parameter(torch.tensor(-2.2, dtype=torch.float32))
        self.h_cap = 16.0

        # Query encoder & 3-layer multi-hop decoder reading M_stm, M_ltm, H_syn, last_day.
        self.q_pos_emb = nn.Parameter(torch.randn(1, QUERY_LEN, d_model) * 0.02)
        self.q_token_proj = nn.Linear(QUERY_LEN * d_model, d_model, bias=False)
        self.q_init_norm = RMSNorm(d_model)
        self.ctx_seg_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)

        self.dec_layers = nn.ModuleList(
            [CrossAttnBlock(d_model, n_heads, mlp_ratio=4.0) for _ in range(3)]
        )
        self.dec_h_q = nn.ModuleList([nn.Linear(d_model, d_hebb, bias=True) for _ in range(3)])
        self.dec_h_out = nn.ModuleList([nn.Linear(d_hebb, d_model, bias=False) for _ in range(3)])
        self.dec_h_norm = nn.ModuleList([RMSNorm(d_model) for _ in range(3)])
        self.dec_h_gate = nn.ModuleList(
            [nn.Linear(d_model * 2, d_model) for _ in range(3)]
        )
        for lin in self.dec_h_q:
            nn.init.constant_(lin.bias, -0.1)
        for gate in self.dec_h_gate:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -0.5)

        self.out_norm = RMSNorm(d_model)

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        h = self.stem(self.embedder(day_tokens))
        for blk in self.day_encoder:
            h = blk(h, use_rope=True)
        return self.day_norm(h)

    def _norm_clamp_h(self, h_syn: torch.Tensor) -> torch.Tensor:
        # Frobenius norm cap keeps linear superposition orthogonal without elementwise distortion.
        frob = h_syn.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        scale = (self.h_cap / frob).clamp(max=1.0)
        return h_syn * scale

    def _hebbian_read(
        self, x_f: torch.Tensor, h_syn: torch.Tensor, q_proj: nn.Linear, out_proj: nn.Linear
    ) -> torch.Tensor:
        q_s = F.relu(q_proj(x_f))
        q_n = F.normalize(q_s, dim=-1, eps=1e-5)
        raw = torch.bmm(q_n, h_syn.transpose(1, 2))
        return out_proj(raw)

    def _hebbian_update_from_tokens(
        self,
        h_in: torch.Tensor,
        x_f: torch.Tensor,
        pre_lin: nn.Linear,
        post_lin: nn.Linear,
        gate_lin: nn.Linear,
        eta_exc: torch.Tensor,
        eta_inh: torch.Tensor,
        lam: torch.Tensor,
    ) -> torch.Tensor:
        # ReLU-sparse excitatory/inhibitory balanced outer-product plasticity (FP32).
        pre_s = F.relu(pre_lin(x_f))
        pre_n = F.normalize(pre_s, dim=-1, eps=1e-5)
        post_s = F.relu(post_lin(x_f))
        w_gate = torch.sigmoid(gate_lin(x_f))
        i_gate = torch.sigmoid(self.hebb_inh_gate(x_f))

        pre_w = pre_n * w_gate
        pred_old = torch.bmm(pre_n, h_in.transpose(1, 2))
        inh_post = F.relu(self.hebb_inh(pred_old)) * i_gate

        # Sum-normalized update stays scale-invariant across token counts (day vs memory slots).
        denom = w_gate.sum(dim=1, keepdim=True).clamp(min=1.0)
        exc_delta = torch.bmm(post_s.transpose(1, 2), pre_w) / denom
        inh_delta = torch.bmm(inh_post.transpose(1, 2), pre_w) / denom

        h_new = (1.0 - lam) * h_in + eta_exc * exc_delta - eta_inh * inh_delta
        return self._norm_clamp_h(h_new)

    def _controller_tick(
        self,
        m_stm: torch.Tensor,
        m_ltm: torch.Tensor,
        day_pool: torch.Tensor,
        h_syn: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = m_stm.shape[0]
        # Let STM/LTM query the Hebbian synapse before bidirectional controller mixing.
        mem_cat = torch.cat([m_stm, m_ltm], dim=1)
        h_read = self._hebbian_read(mem_cat, h_syn, self.ctrl_h_q, self.ctrl_h_out)
        mem_aug = mem_cat + self.ctrl_h_gate.float().clamp(-1.0, 1.0) * h_read
        stm_in, ltm_in = mem_aug.split([self.n_stm, self.n_ltm], dim=1)

        seg = self.seg_emb.float()
        z_stm = stm_in + self.stm_slot_emb.float().expand(bsz, -1, -1) + seg[0]
        z_ltm = ltm_in + self.ltm_slot_emb.float().expand(bsz, -1, -1) + seg[1]
        z_day = day_pool + seg[2]

        z_base = torch.cat([m_stm, m_ltm, day_pool], dim=1)
        z = torch.cat([z_stm, z_ltm, z_day], dim=1)
        for blk in self.controller:
            z = blk(z, use_rope=False)
        z_prop = self.ctrl_norm(z)

        gate = torch.sigmoid(self.ctrl_gate(torch.cat([z_base, z_prop], dim=-1)))
        z_next = z_base + gate * (z_prop - z_base)
        return z_next.split([self.n_stm, self.n_ltm, self.n_pool], dim=1)

    def init_memory(self, batch_size: int, device: torch.device) -> CMMBDHState:
        return CMMBDHState(
            m_stm=torch.zeros(batch_size, self.n_stm, self.d_model, device=device, dtype=torch.float32),
            m_ltm=torch.zeros(batch_size, self.n_ltm, self.d_model, device=device, dtype=torch.float32),
            h_syn=torch.zeros(batch_size, self.d_hebb, self.d_hebb, device=device, dtype=torch.float32),
        )

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: CMMBDHState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[CMMBDHState, Dict[str, torch.Tensor]]:
        # Differentiable carry across days so pure query CE trains Day-0 memory writes.
        m_stm = mem_state.m_stm.float()
        m_ltm = mem_state.m_ltm.float()
        h_syn = mem_state.h_syn.float()

        h_day = self._encode_day(day_tokens)
        bsz = h_day.shape[0]
        pq = self.pool_queries.to(dtype=h_day.dtype).expand(bsz, -1, -1)
        day_pool = self.pool_block(pq, h_day, self_rope=False)

        with torch.amp.autocast("cuda", enabled=False) if day_tokens.is_cuda else _NullCtx():
            h_day_f = h_day.float()
            day_pool_f = day_pool.float()

            lam = torch.sigmoid(self.lam_logit.float())
            eta_exc = F.softplus(self.eta_exc_raw.float()).clamp(max=2.0)
            eta_inh = F.softplus(self.eta_inh_raw.float()).clamp(max=2.0)
            eta_sleep = F.softplus(self.eta_sleep_raw.float()).clamp(max=1.0)

            # Wake update (always executes once, even when sleep_steps == 0).
            h_syn = self._hebbian_update_from_tokens(
                h_syn, h_day_f, self.hebb_pre, self.hebb_post, self.hebb_write_gate,
                eta_exc, eta_inh, lam,
            )
            m_stm, m_ltm, day_pool_f = self._controller_tick(m_stm, m_ltm, day_pool_f, h_syn)

            # Offline bidirectional sleep ticks: reorganize STM/LTM and consolidate H_syn without extra decay.
            n_sleep = max(int(sleep_steps), 0)
            for _ in range(n_sleep):
                m_stm, m_ltm, day_pool_f = self._controller_tick(m_stm, m_ltm, day_pool_f, h_syn)
                mem_cat = torch.cat([m_stm, m_ltm], dim=1)
                h_syn = self._hebbian_update_from_tokens(
                    h_syn,
                    mem_cat,
                    self.sleep_pre,
                    self.sleep_post,
                    self.sleep_gate,
                    eta_sleep,
                    eta_sleep * 0.5,
                    lam.new_zeros(()),
                )

        aux = {"aux_loss": day_tokens.new_zeros((), dtype=torch.float32)}
        return CMMBDHState(m_stm=m_stm, m_ltm=m_ltm, h_syn=h_syn), aux

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: CMMBDHState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_q, _ = query_tokens.shape
        q_emb = self.embedder(query_tokens)
        q_emb = q_emb + self.q_pos_emb.to(dtype=q_emb.dtype)
        q = self.q_init_norm(self.q_token_proj(q_emb.reshape(bsz, n_q, QUERY_LEN * self.d_model)))

        last_enc = self._encode_day(last_day_tokens)
        seg = self.ctx_seg_emb.to(dtype=q.dtype)
        ctx = torch.cat(
            [
                mem_state.m_stm.to(dtype=q.dtype) + seg[0],
                mem_state.m_ltm.to(dtype=q.dtype) + seg[1],
                last_enc.to(dtype=q.dtype) + seg[2],
            ],
            dim=1,
        )
        h_syn_f = mem_state.h_syn.float()

        for i, dec_blk in enumerate(self.dec_layers):
            q = dec_blk(q, ctx, self_rope=False)
            with torch.amp.autocast("cuda", enabled=False) if query_tokens.is_cuda else _NullCtx():
                q_f = q.float()
                h_read = self._hebbian_read(q_f, h_syn_f, self.dec_h_q[i], self.dec_h_out[i])
                h_read_n = self.dec_h_norm[i](h_read)
                g = torch.sigmoid(self.dec_h_gate[i](torch.cat([q_f, h_read_n], dim=-1)))
                q = (q_f + g * h_read_n).to(dtype=q.dtype)

        return self.head(self.out_norm(q))


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return CMMBDHBrain(d_model=d_model)
