"""Stage-3 ContinualProseWorld: HOPE-CMS + Need Sleep + HiCL DG-MoE (fixed stride=128).

Direct Stage-3 prose port of the Stage-2 champion architecture:
  - ProseTokenEmbedder + ChunkBidirectionalProseBinder(max_window=14) + BochnerFHRRBinder(d_k=128).
  - Soft Hippocampus delta matrix M_hip [B, 128, 128] (64 KB) + bounded K_hip=32 episodic buffer
    (extracting top-16 non-pad salient tuples per chunk).
  - Neocortex E=8 associative expert matrices M_neo [B, 8, 128, 128] (512 KB, 1,024 effective
    key dims) routed by a Dentate Gyrus sparse top-2 FHRR router (0.02 * aux_lb).
  - Two-Stage Sleep (sleep_steps = N):
      * N=0: wake-only Hippocampus update; Neocortex untouched.
      * N>=1: N cycles of SWS seeding + REM top-50% error-filtered sharpening with mandatory
        Gershgorin row-sum preconditioning on every delta write.
  - PointerWalkQuestionReader(max_step=6) with entity-invariant confidence fusion gate and
    eye-init TiedEntityHead. Strictly O(1) memory across arbitrary stream lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arena_s3 import S3_ENT_OFFSET, S3_PAD_ID
from common import (
    BaseProseBrainModel,
    BochnerFHRRBinder,
    ChunkBidirectionalProseBinder,
    D_MODEL,
    N_HEADS,
    PointerWalkQuestionReader,
    ProseTokenEmbedder,
    TiedEntityHead,
)


@dataclass
class S3HopeDGMemState:
    m_hip: torch.Tensor    # [B, d_k, d_model] FP32
    hip_k: torch.Tensor    # [B, K_hip, d_k] FP32
    hip_v: torch.Tensor    # [B, K_hip, d_model] FP32
    hip_sal: torch.Tensor  # [B, K_hip] FP32
    m_neo: torch.Tensor    # [B, E, d_k, d_model] FP32
    neo_pop: torch.Tensor  # [B, E] FP32


class FHRRDentateGyrusRouter(nn.Module):
    """Sparse top-2 pattern-separation router over unit-norm FHRR keys (zero-shot OOD safe)."""

    def __init__(self, d_k: int = 128, n_experts: int = 8, expansion: int = 4, sparse_k: int = 64) -> None:
        super().__init__()
        hidden = d_k * expansion
        self.n_experts = n_experts
        self.sparse_k = min(sparse_k, hidden)
        self.expand = nn.Linear(d_k, hidden)
        self.gate = nn.Linear(hidden, n_experts)

    def forward(self, keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = keys.shape[:-1]
        x = keys.float().reshape(-1, keys.shape[-1])
        h = F.relu(self.expand(x))

        topk_vals, topk_idx = torch.topk(h, k=self.sparse_k, dim=-1)
        h_sparse = torch.zeros_like(h).scatter(-1, topk_idx, topk_vals)

        logits = self.gate(h_sparse).float()
        probs = F.softmax(logits, dim=-1)
        top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
        top2_w = F.softmax(top2_vals, dim=-1)
        weights = torch.zeros_like(probs).scatter(-1, top2_idx, top2_w)

        mean_prob = probs.mean(dim=0)
        mean_freq = (weights > 0).float().mean(dim=0)
        aux_lb = self.n_experts * (mean_prob * mean_freq).sum()
        return weights.view(*orig_shape, self.n_experts), aux_lb


class S3HopeDGFixedModel(BaseProseBrainModel):
    """Fixed-chunk (stride=128) ContinualProseWorld HOPE + DG-MoE + SWS/REM brain."""

    name = "s3_hope_dg_fixed"
    uses_full_context = False
    supports_sleep_scaling = True
    supports_hnet_probe = False
    chunk_stride = 128

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 128,
        k_hip: int = 32,
        n_seg_extract: int = 16,
        n_experts: int = 8,
        max_window: int = 14,
        max_step: int = 6,
        sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.k_hip = k_hip
        self.n_seg_extract = n_seg_extract
        self.n_experts = n_experts

        self.embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID)
        self.binder_stem = ChunkBidirectionalProseBinder(
            d_model=d_model, n_heads=n_heads, max_window=max_window
        )
        self.fhrr = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=sigma)
        self.dg_router = FHRRDentateGyrusRouter(d_k=d_k, n_experts=n_experts, expansion=4, sparse_k=64)

        self.hip_decay_logit = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.neo_decay_logit = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_hip_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

        self.fuse_gate = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.fuse_gate[-1].bias.fill_(1.2)

        self.q_reader = PointerWalkQuestionReader(
            d_model=d_model, n_heads=n_heads, max_step=max_step, pad_id=S3_PAD_ID
        )
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> S3HopeDGMemState:
        return S3HopeDGMemState(
            m_hip=torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32),
            hip_k=torch.zeros(batch_size, self.k_hip, self.d_k, device=device, dtype=torch.float32),
            hip_v=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            hip_sal=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            m_neo=torch.zeros(batch_size, self.n_experts, self.d_k, self.d_model, device=device, dtype=torch.float32),
            neo_pop=torch.zeros(batch_size, self.n_experts, device=device, dtype=torch.float32),
        )

    def _neocortex_read(self, keys: torch.Tensor, m_neo: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(keys)
        pred_e = torch.einsum("bmd,bedv->bemv", keys, m_neo)
        out = torch.einsum("bme,bemv->bmv", g_w, pred_e)
        return out, aux_lb

    def _neocortex_delta_write(
        self,
        m_neo: torch.Tensor,
        neo_pop: torch.Tensor,
        keys: torch.Tensor,
        vals: torch.Tensor,
        item_w: torch.Tensor,
        gram_abs: torch.Tensor,
        lr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(keys)
        pred_e = torch.einsum("bkd,bedv->bekv", keys, m_neo)
        pred = torch.einsum("bke,bekv->bkv", g_w, pred_e)

        err = vals - pred
        eff_g = g_w * item_w.unsqueeze(-1)
        err_e = eff_g.transpose(1, 2).unsqueeze(-1) * err.unsqueeze(1)

        # Mandatory Gershgorin row-sum preconditioning keeps every expert update contractive.
        g_row = (gram_abs.unsqueeze(1) * eff_g.transpose(1, 2).unsqueeze(2)).sum(dim=-1, keepdim=True).clamp_min(1.0)
        delta = torch.matmul(keys.unsqueeze(1).transpose(-2, -1), err_e / g_row)
        m_neo = m_neo + lr * delta
        neo_pop = (neo_pop + eff_g.sum(dim=1)).clamp_max(1e4)
        return m_neo, neo_pop, pred, aux_lb

    def _consolidate_slice(
        self,
        mem_state: S3HopeDGMemState,
        u: torch.Tensor,
        r: torch.Tensor,
        v: torch.Tensor,
        sal: torch.Tensor,
        *,
        sleep_steps: int,
        sleep_lr_mod: torch.Tensor | None = None,
    ) -> Tuple[S3HopeDGMemState, torch.Tensor]:
        m_hip = mem_state.m_hip.float()
        hip_k = mem_state.hip_k.float()
        hip_v = mem_state.hip_v.float()
        hip_sal = mem_state.hip_sal.float()
        m_neo = mem_state.m_neo.float()
        neo_pop = mem_state.neo_pop.float()

        u_f = u.float()
        r_f = r.float()
        v_f = v.float()
        sal_f = sal.float()

        k = self.fhrr.bind(u_f, r_f)  # [B, C, d_k]
        gram_seg = torch.bmm(k, k.transpose(1, 2)).abs()

        # Soft Hippocampus delta write over all committed non-pad tokens.
        hip_decay = torch.sigmoid(self.hip_decay_logit.float()) * 0.25
        lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.95
        m_hip = (1.0 - hip_decay) * m_hip
        pred_h = torch.bmm(k, m_hip)
        err_h = (v_f - pred_h) * sal_f.unsqueeze(-1)
        g_row_h = (gram_seg * sal_f.unsqueeze(1)).sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_hip = m_hip + lr_hip * torch.bmm(k.transpose(1, 2), err_h / g_row_h)

        # Extract top-16 highest-salience tuples into bounded K_hip=32 buffer.
        n_ext = min(self.n_seg_extract, k.shape[1])
        seg_top_idx = torch.topk(sal_f, k=n_ext, dim=1).indices
        idx_k = seg_top_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
        idx_v = seg_top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        cand_k = k.gather(1, idx_k)
        cand_v = v_f.gather(1, idx_v)
        cand_sal = sal_f.gather(1, seg_top_idx)

        buf_decay = torch.sigmoid(self.buf_decay_logit.float())
        pool_k = torch.cat((hip_k, cand_k), dim=1)
        pool_v = torch.cat((hip_v, cand_v), dim=1)
        pool_sal = torch.cat((hip_sal * buf_decay, cand_sal), dim=1)

        keep_idx = torch.topk(pool_sal, k=self.k_hip, dim=1).indices
        k_idx_d = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
        v_idx_d = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        hip_k = pool_k.gather(1, k_idx_d)
        hip_v = pool_v.gather(1, v_idx_d)
        hip_sal = pool_sal.gather(1, keep_idx)

        # Two-Stage Sleep (skipped completely at N=0 -> wake-only Hippocampus baseline).
        aux_acc = u_f.new_zeros(())
        aux_count = 0
        if sleep_steps > 0:
            neo_decay = torch.sigmoid(self.neo_decay_logit.float()) * 0.10
            lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.2
            lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.2
            if sleep_lr_mod is not None:
                lr_sws = lr_sws * sleep_lr_mod.view(-1, 1, 1, 1)
                lr_rem = lr_rem * sleep_lr_mod.view(-1, 1, 1, 1)

            m_neo = (1.0 - neo_decay) * m_neo
            gram_hip = torch.bmm(hip_k, hip_k.transpose(1, 2)).abs()
            k_rem = max(1, self.k_hip // 2)

            for _ in range(sleep_steps):
                # Stage A: SWS seeding from Hippocampus buffer into DG-routed Neocortex.
                m_neo, neo_pop, pred_neo, aux_sws = self._neocortex_delta_write(
                    m_neo, neo_pop, hip_k, hip_v, hip_sal, gram_hip, lr_sws
                )
                aux_acc = aux_acc + aux_sws
                aux_count += 1

                # Stage B: REM error-filtered sharpening (top-50% highest residual error).
                err_norm = (pred_neo - hip_v).norm(dim=-1) * hip_sal
                rem_idx = torch.topk(err_norm, k=k_rem, dim=1).indices
                r_idx_k = rem_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
                r_idx_v = rem_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
                rem_k = hip_k.gather(1, r_idx_k)
                rem_v = hip_v.gather(1, r_idx_v)
                rem_sal = hip_sal.gather(1, rem_idx)
                gram_rem = torch.bmm(rem_k, rem_k.transpose(1, 2)).abs()

                m_neo, neo_pop, _, aux_rem = self._neocortex_delta_write(
                    m_neo, neo_pop, rem_k, rem_v, rem_sal, gram_rem, lr_rem
                )
                aux_acc = aux_acc + aux_rem
                aux_count += 1

        aux_lb = (0.02 * (aux_acc / max(aux_count, 1))) if aux_count > 0 else aux_acc
        state_out = S3HopeDGMemState(
            m_hip=m_hip,
            hip_k=hip_k,
            hip_v=hip_v,
            hip_sal=hip_sal,
            m_neo=m_neo,
            neo_pop=neo_pop,
        )
        return state_out, aux_lb

    def process_segment(
        self,
        seg_tokens: torch.Tensor,
        mem_state: S3HopeDGMemState,
        *,
        seg_idx: int,
        is_last: bool,
        sleep_steps: int = 2,
    ) -> Tuple[S3HopeDGMemState, Dict[str, Any]]:
        del seg_idx, is_last
        pad_mask = seg_tokens == S3_PAD_ID
        emb = self.embedder(seg_tokens)
        u, r, v, sal, _ = self.binder_stem(emb, pad_mask=pad_mask)
        with torch.amp.autocast(seg_tokens.device.type, enabled=False):
            sal_clean = sal.float().masked_fill(pad_mask, 0.0)
            state_out, aux_lb = self._consolidate_slice(
                mem_state, u, r, v, sal_clean, sleep_steps=sleep_steps
            )
        return state_out, {"aux_loss": aux_lb}

    def _dual_read(
        self,
        u_q: torch.Tensor,
        r_q: torch.Tensor,
        mem_state: S3HopeDGMemState,
    ) -> torch.Tensor:
        m_hip = mem_state.m_hip.float()
        m_neo = mem_state.m_neo.float()
        has_neo = torch.tanh(mem_state.neo_pop.float().sum(dim=-1, keepdim=True) * 0.2).unsqueeze(-1)

        k_q = self.fhrr.bind(u_q.float(), r_q.float())
        v_hip = torch.bmm(k_q, m_hip)
        v_neo, _ = self._neocortex_read(k_q, m_neo)

        n_hip = v_hip.norm(dim=-1, keepdim=True)
        n_neo = v_neo.norm(dim=-1, keepdim=True)
        cos_hn = (
            F.normalize(v_hip, dim=-1, eps=1e-6) * F.normalize(v_neo, dim=-1, eps=1e-6)
        ).sum(dim=-1, keepdim=True)
        feat = torch.cat((n_hip, n_neo, cos_hn, has_neo.expand_as(n_hip)), dim=-1)
        g_neo = torch.sigmoid(self.fuse_gate(feat)) * has_neo
        return (1.0 - g_neo) * v_hip + g_neo * v_neo

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: S3HopeDGMemState,
        last_seg_tokens: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        del last_seg_tokens
        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            u_ans = self.q_reader(
                query_tokens,
                self.embedder,
                lambda u_q, r_q: self._dual_read(u_q, r_q, mem_state),
                max_hops=max_hops,
            )
            return self.head(u_ans)


def build_model(d_model: int = D_MODEL) -> BaseProseBrainModel:
    return S3HopeDGFixedModel(d_model=d_model)
