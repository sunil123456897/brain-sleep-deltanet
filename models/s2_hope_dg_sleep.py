"""Stage-2 Google HOPE-CMS + Need Sleep + HiCL Sparse DG-MoE.

Architecture (strictly O(1) mem_state=~601 KB/ep, zero hardcoded parsing, any day length):
  - SharedTokenEmbedder + NeuralTupleBindStem(max_window=12) + BochnerFHRRBinder(d_k=128).
  - Hippocampus: fast delta matrix M_hip [B, 128, 128] (64 KB) + bounded top-24 episodic
    buffer of highest-salience (K, V, sal) pairs (~25 KB).
  - Neocortex: E=8 associative expert matrices M_neo [B, 8, 128, 128] (512 KB, 1,024
    effective key dims = 4x single d_k=256 matrix!) routed by a Dentate Gyrus (DG) sparse
    top-2 FHRR router (128 -> 512 top-64 ReLU -> 8 top-2 softmax gates, zero task-ID).
  - Two-Stage Sleep (sleep_steps = N):
      * N=0 (wake-only): updates Hippocampus only; Neocortex untouched.
      * N>=1: N cycles of (a) SWS knowledge seeding (Hippocampus buffer -> DG-routed
        Neocortex via vectorized per-expert delta rule), and (b) REM error-filtered
        sharpening (top-50% highest-error ||pred_neo - V_hip|| consolidated into Neocortex).
  - 3-hop dual readout blending M_hip & DG-routed M_neo via entity-invariant confidence gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    BochnerFHRRBinder,
    D_MODEL,
    N_HEADS,
    NeuralTupleBindStem,
    PAD_ID,
    SharedTokenEmbedder,
    TiedEntityHead,
)


@dataclass
class S2HopeDGMemState:
    m_hip: torch.Tensor    # [B, d_k, d_model] FP32
    hip_k: torch.Tensor    # [B, K_hip, d_k] FP32
    hip_v: torch.Tensor    # [B, K_hip, d_model] FP32
    hip_sal: torch.Tensor  # [B, K_hip] FP32
    m_neo: torch.Tensor    # [B, E, d_k, d_model] FP32
    neo_pop: torch.Tensor  # [B, E] FP32 (tracks populated experts for N=0 fallback)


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
        # keys: [B, M, d_k] FP32 -> weights: [B, M, E] (top-2 nonzero), aux_lb scalar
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


class S2HopeDGSleepModel(BaseBrainModel):
    """HOPE-CMS + Need Sleep + HiCL DG-MoE dual-memory continual brain."""

    name = "s2_hope_dg_sleep"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 128,
        k_hip: int = 24,
        n_day_extract: int = 16,
        n_experts: int = 8,
        max_window: int = 12,
        sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.k_hip = k_hip
        self.n_day_extract = n_day_extract
        self.n_experts = n_experts

        self.embedder = SharedTokenEmbedder(d_model)
        self.bind_stem = NeuralTupleBindStem(d_model=d_model, n_heads=n_heads, max_window=max_window)
        self.binder = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=sigma)

        self.dg_router = FHRRDentateGyrusRouter(d_k=d_k, n_experts=n_experts, expansion=4, sparse_k=64)

        # Plasticity hyperparameters (evaluated in FP32).
        self.hip_decay_logit = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.neo_decay_logit = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))  # sigmoid ~0.82
        self.lr_hip_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))       # sigmoid ~0.62
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))       # 1.2 * sigmoid ~0.72
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))       # 1.2 * sigmoid ~0.66

        # Entity-invariant confidence gate blending M_hip and DG-routed M_neo.
        self.fuse_gate = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.fuse_gate[-1].bias.fill_(1.2)  # Prefer higher-capacity Neocortex once populated.

        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> S2HopeDGMemState:
        return S2HopeDGMemState(
            m_hip=torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32),
            hip_k=torch.zeros(batch_size, self.k_hip, self.d_k, device=device, dtype=torch.float32),
            hip_v=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            hip_sal=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            m_neo=torch.zeros(batch_size, self.n_experts, self.d_k, self.d_model, device=device, dtype=torch.float32),
            neo_pop=torch.zeros(batch_size, self.n_experts, device=device, dtype=torch.float32),
        )

    def _neocortex_read(
        self,
        keys: torch.Tensor,
        m_neo: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(keys)  # [B, M, E]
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
        g_w, aux_lb = self.dg_router(keys)  # [B, K, E]
        pred_e = torch.einsum("bkd,bedv->bekv", keys, m_neo)
        pred = torch.einsum("bke,bekv->bkv", g_w, pred_e)

        err = vals - pred  # [B, K, d]
        eff_g = g_w * item_w.unsqueeze(-1)  # [B, K, E]
        err_e = eff_g.transpose(1, 2).unsqueeze(-1) * err.unsqueeze(1)  # [B, E, K, d]

        # Per-expert Gershgorin preconditioning guarantees contraction for overlapping keys.
        g_row = (gram_abs.unsqueeze(1) * eff_g.transpose(1, 2).unsqueeze(2)).sum(dim=-1, keepdim=True).clamp_min(1.0)
        delta = torch.matmul(keys.unsqueeze(1).transpose(-2, -1), err_e / g_row)
        m_neo = m_neo + lr * delta
        neo_pop = (neo_pop + eff_g.sum(dim=1)).clamp_max(1e4)
        return m_neo, neo_pop, pred, aux_lb

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: S2HopeDGMemState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[S2HopeDGMemState, Dict[str, torch.Tensor]]:
        del day_idx
        emb = self.embedder(day_tokens)
        u, r, v, sal, _ = self.bind_stem(emb)

        with torch.amp.autocast(day_tokens.device.type, enabled=False):
            # Differentiable day-to-day carries so Day-0 writes receive pure query CE gradients.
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

            k = self.binder.bind(u_f, r_f)  # [B, L, d_k]
            gram_day = torch.bmm(k, k.transpose(1, 2)).abs()

            # 1. Fast Hippocampus delta matrix write (always runs, incl. wake-only N=0).
            hip_decay = torch.sigmoid(self.hip_decay_logit.float()) * 0.25
            lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.95
            m_hip = (1.0 - hip_decay) * m_hip
            pred_h = torch.bmm(k, m_hip)
            err_h = (v_f - pred_h) * sal_f.unsqueeze(-1)
            g_row_h = (gram_day * sal_f.unsqueeze(1)).sum(dim=-1, keepdim=True).clamp_min(1.0)
            m_hip = m_hip + lr_hip * torch.bmm(k.transpose(1, 2), err_h / g_row_h)

            # 2. Extract top-16 highest-salience day traces into bounded K_hip=24 buffer.
            n_ext = min(self.n_day_extract, k.shape[1])
            day_top_idx = torch.topk(sal_f, k=n_ext, dim=1).indices
            idx_k = day_top_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
            idx_v = day_top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            cand_k = k.gather(1, idx_k)
            cand_v = v_f.gather(1, idx_v)
            cand_sal = sal_f.gather(1, day_top_idx)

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

            # 3. Two-Stage Sleep (skipped completely at sleep_steps == 0 -> wake-only Hippocampus).
            aux_acc = day_tokens.new_zeros((), dtype=torch.float32)
            aux_count = 0
            if sleep_steps > 0:
                neo_decay = torch.sigmoid(self.neo_decay_logit.float()) * 0.10
                lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.2
                lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.2
                m_neo = (1.0 - neo_decay) * m_neo
                gram_hip = torch.bmm(hip_k, hip_k.transpose(1, 2)).abs()
                k_rem = max(1, self.k_hip // 2)  # Top-50% highest-error REM sharpening.

                for _ in range(sleep_steps):
                    # Stage A: SWS Knowledge Seeding (Hippocampus buffer -> DG-routed Neocortex).
                    m_neo, neo_pop, pred_neo, aux_sws = self._neocortex_delta_write(
                        m_neo, neo_pop, hip_k, hip_v, hip_sal, gram_hip, lr_sws
                    )
                    aux_acc = aux_acc + aux_sws
                    aux_count += 1

                    # Stage B: REM Error-Filtered Sharpening (keep ONLY top-50% highest error).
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

        state_out = S2HopeDGMemState(
            m_hip=m_hip,
            hip_k=hip_k,
            hip_v=hip_v,
            hip_sal=hip_sal,
            m_neo=m_neo,
            neo_pop=neo_pop,
        )
        return state_out, {"aux_loss": aux_lb}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: S2HopeDGMemState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        del last_day_tokens
        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            m_hip = mem_state.m_hip.float()
            m_neo = mem_state.m_neo.float()
            has_neo = torch.tanh(mem_state.neo_pop.float().sum(dim=-1, keepdim=True) * 0.2).unsqueeze(-1)  # [B, 1, 1]

            u = self.embedder(query_tokens[:, :, 1]).float()
            rels = self.embedder(query_tokens[:, :, 2:5]).float()
            rel_active = query_tokens[:, :, 2:5] != PAD_ID

            for hop in range(3):
                k_q = self.binder.bind(u, rels[:, :, hop])
                v_hip = torch.bmm(k_q, m_hip)
                v_neo, _ = self._neocortex_read(k_q, m_neo)

                # Entity-invariant norm/agreement features let gate fall back smoothly to M_hip at N=0.
                n_hip = v_hip.norm(dim=-1, keepdim=True)
                n_neo = v_neo.norm(dim=-1, keepdim=True)
                cos_hn = (F.normalize(v_hip, dim=-1) * F.normalize(v_neo, dim=-1)).sum(dim=-1, keepdim=True)
                feat = torch.cat((n_hip, n_neo, cos_hn, has_neo.expand_as(n_hip)), dim=-1)
                g_neo = torch.sigmoid(self.fuse_gate(feat)) * has_neo
                v_hat = (1.0 - g_neo) * v_hip + g_neo * v_neo

                u = torch.where(rel_active[:, :, hop : hop + 1], v_hat, u)

            return self.head(u)


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return S2HopeDGSleepModel(d_model=d_model)
