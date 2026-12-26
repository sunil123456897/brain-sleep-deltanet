"""Stage-5 Model: s5_brain_e16 (Unified Brain v3 + SyntaxInvariantProseBinder + HopfieldLateralScanReaderV2).

Stage-5 twin of models/s4_brain_e16.py:
- Exact FP32 HNetBoundaryRouter (target_chunk=10.0) + fixed 32-token O(1) carry + interior
  commit slice + SyntaxInvariantProseBinder (DirectionalEntityALiBiBlock, max_window=16,
  bar_cap=2.5, bar_drop=0.25, use_barrier=True, zero syntax tags).
- Smooth soft Hippocampus delta matrix m_hip [B, 128, 128] (64 KB) + Path-B conflict-purged
  episodic buffer (K_hip=48, top-20/chunk).
- High-capacity E=16 DG-MoE Neocortex (m_neo [B, 16, 128, 128], 1,024 KB, 2,048 effective
  key dims) with mandatory Gershgorin preconditioning on every SWS and REM delta write.
- HopfieldLateralScanReaderV2 (decoupled det_emb, center-dominant 3-tap relation embeddings,
  cortical lateral-inhibition WTA detector, adaptive high-SNR Hopfield cleanup).
- Sleep-only gradient checkpointing (_sleep_core) keeps hnet+binder uncheckpointed for
  faster steps while cutting E=16 multi-chunk saved activations well under 5500 MB VRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from arena_s3 import S3_ENT_OFFSET, S3_PAD_ID
from common import (
    BaseProseBrainModel,
    BochnerFHRRBinder,
    D_MODEL,
    HNetBoundaryRouter,
    HopfieldLateralScanReaderV2,
    N_HEADS,
    ProseTokenEmbedder,
    SyntaxInvariantProseBinder,
    TiedEntityHead,
)


@dataclass
class S5BrainE16State:
    """Strictly O(1)-in-L memory state for s5_brain_e16 (~1,136.7 KB/episode)."""

    carry_tokens: torch.Tensor  # [B, 32] int64
    m_hip: torch.Tensor         # [B, d_k, d_model] FP32
    hip_k: torch.Tensor         # [B, K_hip, d_k] FP32
    hip_v: torch.Tensor         # [B, K_hip, d_model] FP32
    hip_sal: torch.Tensor       # [B, K_hip] FP32
    hip_rec: torch.Tensor       # [B, K_hip] FP32
    m_neo: torch.Tensor         # [B, E, d_k, d_model] FP32
    neo_pop: torch.Tensor       # [B, E] FP32


class FHRRDentateGyrusRouterE16(nn.Module):
    """Sparse top-2 pattern-separation router (128 -> 768 top-96 ReLU -> 16 experts)."""

    def __init__(
        self,
        d_k: int = 128,
        n_experts: int = 16,
        hidden_dim: int = 768,
        sparse_k: int = 96,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.sparse_k = min(sparse_k, hidden_dim)
        self.expand = nn.Linear(d_k, hidden_dim)
        self.gate = nn.Linear(hidden_dim, n_experts)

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


class S5BrainE16Model(BaseProseBrainModel):
    name = "s5_brain_e16"
    uses_full_context = False
    supports_sleep_scaling = True
    supports_hnet_probe = True
    chunk_stride = 96

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 128,
        k_hip: int = 48,
        n_extract: int = 20,
        n_experts: int = 16,
        dg_hidden: int = 768,
        dg_sparse_k: int = 96,
        carry_len: int = 32,
        overlap: int = 16,
        max_window: int = 16,
        target_chunk: float = 10.0,
        sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.k_hip = k_hip
        self.n_extract = n_extract
        self.n_experts = n_experts
        self.carry_len = carry_len
        self.overlap = overlap
        self.rec_step = 0.04
        self.cleanup_mode: str = "learned"

        self.embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID)
        self.hnet = HNetBoundaryRouter(d_model=d_model, target_chunk=target_chunk)
        self.binder = SyntaxInvariantProseBinder(
            d_model=d_model,
            n_heads=n_heads,
            max_window=max_window,
            bar_cap=2.5,
            bar_drop=0.25,
            use_barrier=True,
        )
        self.fhrr = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=sigma)
        self.dg_router = FHRRDentateGyrusRouterE16(
            d_k=d_k, n_experts=n_experts, hidden_dim=dg_hidden, sparse_k=dg_sparse_k
        )
        self.q_reader = HopfieldLateralScanReaderV2(
            vocab_words=S3_ENT_OFFSET,
            d_model=d_model,
            pad_id=S3_PAD_ID,
            use_cleanup=True,
        )
        self.head = TiedEntityHead(self.embedder)

        # Plasticity & sleep consolidation parameters (FP32).
        self.hip_decay_logit = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.neo_decay_logit = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_hip_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

        # Mild event-boundary activity modulation on sleep learning rate.
        self.boundary_gate = nn.Linear(1, 1)
        nn.init.zeros_(self.boundary_gate.weight)
        nn.init.zeros_(self.boundary_gate.bias)

        # Path-B pairwise conflict suppression parameters on the K_hip=48 buffer.
        self.eta_conflict_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.beta_rec_raw = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.c_temp_raw = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.c_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))

        # Entity-invariant confidence gate blending soft m_hip and DG-routed m_neo.
        self.fuse_gate = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.fuse_gate[-1].bias.fill_(1.2)

    def init_memory(self, batch_size: int, device: torch.device) -> S5BrainE16State:
        return S5BrainE16State(
            carry_tokens=torch.full(
                (batch_size, self.carry_len), S3_PAD_ID, device=device, dtype=torch.long
            ),
            m_hip=torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32),
            hip_k=torch.zeros(batch_size, self.k_hip, self.d_k, device=device, dtype=torch.float32),
            hip_v=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            hip_sal=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            hip_rec=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            m_neo=torch.zeros(
                batch_size, self.n_experts, self.d_k, self.d_model, device=device, dtype=torch.float32
            ),
            neo_pop=torch.zeros(batch_size, self.n_experts, device=device, dtype=torch.float32),
        )

    def _neocortex_read(
        self, keys: torch.Tensor, m_neo: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(keys)
        pred_e = torch.matmul(keys.unsqueeze(1), m_neo)
        out = (g_w.transpose(1, 2).unsqueeze(-1) * pred_e).sum(dim=1)
        return out, aux_lb

    def _neocortex_delta_write(
        self,
        m_neo: torch.Tensor,
        neo_pop: torch.Tensor,
        keys: torch.Tensor,
        vals: torch.Tensor,
        item_w: torch.Tensor,
        gram_abs: torch.Tensor,
        lr_eff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(keys)
        pred_e = torch.matmul(keys.unsqueeze(1), m_neo)
        pred = (g_w.transpose(1, 2).unsqueeze(-1) * pred_e).sum(dim=1)

        err = vals - pred
        eff_g = g_w * item_w.unsqueeze(-1)
        eff_g_t = eff_g.transpose(1, 2)
        err_e = eff_g_t.unsqueeze(-1) * err.unsqueeze(1)

        # Mandatory per-expert Gershgorin row-sum preconditioning for contraction stability.
        g_row = (
            (gram_abs.unsqueeze(1) * eff_g_t.unsqueeze(2))
            .sum(dim=-1, keepdim=True)
            .clamp_min(1.0)
        )
        delta = torch.matmul(keys.unsqueeze(1).transpose(-2, -1), err_e / g_row)
        m_neo = m_neo + lr_eff * delta
        neo_pop = (neo_pop + eff_g.sum(dim=1)).clamp_max(1e4)
        return m_neo, neo_pop, pred, aux_lb

    def _conflict_purge(
        self,
        hip_k: torch.Tensor,
        hip_v: torch.Tensor,
        hip_sal: torch.Tensor,
        hip_rec: torch.Tensor,
    ) -> torch.Tensor:
        eye_h = torch.eye(self.k_hip, device=hip_k.device, dtype=torch.float32).unsqueeze(0)
        sim_k = torch.bmm(hip_k, hip_k.transpose(1, 2))
        v_unit = hip_v / hip_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_v = torch.bmm(v_unit, v_unit.transpose(1, 2))
        div_v = (0.5 * (1.0 - cos_v)).clamp(0.0, 1.0)

        rec_diff = hip_rec.unsqueeze(1) - hip_rec.unsqueeze(2)
        beta_r = F.softplus(self.beta_rec_raw.float()).clamp(0.5, 25.0)
        newer_j = torch.sigmoid(beta_r * 40.0 * (rec_diff - 0.02))
        c_temp = F.softplus(self.c_temp_raw.float()).clamp(1.0, 24.0)
        key_match = torch.sigmoid(c_temp * (sim_k - self.c_bias.float()))

        c_pressure = (
            key_match * div_v * newer_j * (1.0 - eye_h) * hip_sal.unsqueeze(1)
        ).sum(dim=-1).clamp(0.0, 4.0)
        eta_c = F.softplus(self.eta_conflict_raw.float()).clamp(0.05, 8.0)
        return hip_sal * torch.exp(-eta_c * c_pressure)

    def _sleep_core(
        self,
        m_neo_in: torch.Tensor,
        neo_pop_in: torch.Tensor,
        hip_k: torch.Tensor,
        hip_v: torch.Tensor,
        hip_sal: torch.Tensor,
        hip_rec: torch.Tensor,
        p_c: torch.Tensor,
        pad_c: torch.Tensor,
        *,
        n_sleep: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(m_neo_in.device.type, enabled=False):
            m_neo = m_neo_in.float()
            neo_pop = neo_pop_in.float()
            eff_sal = self._conflict_purge(hip_k, hip_v, hip_sal, hip_rec)

            valid_c = (~pad_c).float()
            p_mean = (p_c * valid_c).sum(dim=-1, keepdim=True) / valid_c.sum(dim=-1, keepdim=True).clamp_min(1.0)
            b_mod = (0.5 + 0.5 * torch.sigmoid(self.boundary_gate(p_mean))).view(-1, 1, 1, 1)

            neo_decay = torch.sigmoid(self.neo_decay_logit.float()) * 0.10
            lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.2 * b_mod
            lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.2 * b_mod
            m_neo = (1.0 - neo_decay) * m_neo

            gram_hip = torch.bmm(hip_k, hip_k.transpose(1, 2)).abs()
            k_rem = max(1, self.k_hip // 2)
            aux_acc = m_neo.new_zeros(())
            aux_count = 0

            for _ in range(n_sleep):
                m_neo, neo_pop, pred_neo, aux_sws = self._neocortex_delta_write(
                    m_neo, neo_pop, hip_k, hip_v, eff_sal, gram_hip, lr_sws
                )
                aux_acc = aux_acc + aux_sws
                aux_count += 1

                err_norm = (pred_neo - hip_v).norm(dim=-1) * eff_sal
                rem_idx = torch.topk(err_norm, k=k_rem, dim=1).indices
                r_idx_k = rem_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
                r_idx_v = rem_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
                rem_k = hip_k.gather(1, r_idx_k)
                rem_v = hip_v.gather(1, r_idx_v)
                rem_sal = eff_sal.gather(1, rem_idx)
                gram_rem = torch.bmm(rem_k, rem_k.transpose(1, 2)).abs()

                m_neo, neo_pop, _, aux_rem = self._neocortex_delta_write(
                    m_neo, neo_pop, rem_k, rem_v, rem_sal, gram_rem, lr_rem
                )
                aux_acc = aux_acc + aux_rem
                aux_count += 1

            aux_lb = 0.02 * (aux_acc / max(aux_count, 1))
        return m_neo, neo_pop, aux_lb

    def process_segment(
        self,
        seg_tokens: torch.Tensor,
        mem_state: S5BrainE16State,
        *,
        seg_idx: int,
        is_last: bool,
        sleep_steps: int = 2,
    ) -> Tuple[S5BrainE16State, Dict[str, Any]]:
        win = torch.cat((mem_state.carry_tokens, seg_tokens), dim=1)
        win_pad = win == S3_PAD_ID
        # Keep embedder outside any checkpoint so segment-0 forward hooks capture grads intact.
        emb_win = self.embedder(win)

        s_i = self.carry_len if seg_idx == 0 else self.overlap
        e_i = win.shape[1] - self.overlap if not is_last else win.shape[1]
        if e_i <= s_i:
            s_i = min(s_i, max(win.shape[1] - 1, 0))
            e_i = win.shape[1]

        if win.shape[1] >= self.carry_len:
            new_carry = win[:, -self.carry_len :].detach()
        else:
            pad_w = self.carry_len - win.shape[1]
            new_carry = F.pad(win, (pad_w, 0), value=S3_PAD_ID).detach()

        p_b, barrier, ratio_loss = self.hnet(emb_win, pad_mask=win_pad)
        u_w, r_w, v_w, sal_w, _ = self.binder(
            emb_win, self.embedder.ent_codebook, pad_mask=win_pad, barrier=barrier
        )
        hnet_probs = p_b[:, self.carry_len :]

        with torch.amp.autocast(seg_tokens.device.type, enabled=False):
            m_hip = mem_state.m_hip.float()
            hip_k = mem_state.hip_k.float()
            hip_v = mem_state.hip_v.float()
            hip_sal = mem_state.hip_sal.float()
            hip_rec = mem_state.hip_rec.float()
            m_neo = mem_state.m_neo.float()
            neo_pop = mem_state.neo_pop.float()

            u_c = u_w[:, s_i:e_i].float()
            r_c = r_w[:, s_i:e_i].float()
            v_c = v_w[:, s_i:e_i].float()
            pad_c = win_pad[:, s_i:e_i]
            sal_c = sal_w[:, s_i:e_i].float().masked_fill(pad_c, 0.0)
            p_c = p_b[:, s_i:e_i].float()

            k_c = self.fhrr.bind(u_c, r_c)
            gram_c = torch.bmm(k_c, k_c.transpose(1, 2)).abs()

            hip_decay = torch.sigmoid(self.hip_decay_logit.float()) * 0.25
            lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.95
            m_hip = (1.0 - hip_decay) * m_hip
            pred_h = torch.bmm(k_c, m_hip)
            err_h = (v_c - pred_h) * sal_c.unsqueeze(-1)
            g_row_h = (gram_c * sal_c.unsqueeze(1)).sum(dim=-1, keepdim=True).clamp_min(1.0)
            m_hip = m_hip + lr_hip * torch.bmm(k_c.transpose(1, 2), err_h / g_row_h)

            commit_len = k_c.shape[1]
            k_ext = min(self.n_extract, commit_len)
            top_idx = torch.topk(sal_c, k=k_ext, dim=1).indices
            idx_k = top_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
            idx_v = top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            cand_k = k_c.gather(1, idx_k)
            cand_v = v_c.gather(1, idx_v)
            cand_sal = sal_c.gather(1, top_idx)
            cand_rec = torch.ones_like(cand_sal)

            buf_decay = torch.sigmoid(self.buf_decay_logit.float())
            pool_k = torch.cat((hip_k, cand_k), dim=1)
            pool_v = torch.cat((hip_v, cand_v), dim=1)
            pool_sal = torch.cat((hip_sal * buf_decay, cand_sal), dim=1)
            pool_rec = torch.cat(((hip_rec - self.rec_step).clamp_min(0.0), cand_rec), dim=1)

            keep_idx = torch.topk(pool_sal, k=self.k_hip, dim=1).indices
            keep_k_idx = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
            keep_v_idx = keep_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            hip_k = pool_k.gather(1, keep_k_idx)
            hip_v = pool_v.gather(1, keep_v_idx)
            hip_sal = pool_sal.gather(1, keep_idx)
            hip_rec = pool_rec.gather(1, keep_idx)

            n_sleep = max(int(sleep_steps), 0)
            if n_sleep > 0:
                if self.training and torch.is_grad_enabled():
                    def _sleep_fn(*args: torch.Tensor):
                        return self._sleep_core(*args, n_sleep=n_sleep)

                    m_neo, neo_pop, aux_lb = checkpoint(
                        _sleep_fn,
                        m_neo,
                        neo_pop,
                        hip_k,
                        hip_v,
                        hip_sal,
                        hip_rec,
                        p_c,
                        pad_c,
                        use_reentrant=False,
                    )
                else:
                    m_neo, neo_pop, aux_lb = self._sleep_core(
                        m_neo, neo_pop, hip_k, hip_v, hip_sal, hip_rec, p_c, pad_c, n_sleep=n_sleep
                    )
            else:
                aux_lb = seg_tokens.new_zeros((), dtype=torch.float32)

            aux_loss = aux_lb + 0.02 * ratio_loss.float()

        state_out = S5BrainE16State(
            carry_tokens=new_carry,
            m_hip=m_hip,
            hip_k=hip_k,
            hip_v=hip_v,
            hip_sal=hip_sal,
            hip_rec=hip_rec,
            m_neo=m_neo,
            neo_pop=neo_pop,
        )
        return state_out, {"aux_loss": aux_loss, "hnet_probs": hnet_probs}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: S5BrainE16State,
        last_seg_tokens: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        del last_seg_tokens
        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            m_hip = mem_state.m_hip.float()
            m_neo = mem_state.m_neo.float()
            has_neo = torch.tanh(
                mem_state.neo_pop.float().sum(dim=-1, keepdim=True) * 0.2
            ).unsqueeze(-1)

            def _mem_read(u_q: torch.Tensor, r_q: torch.Tensor) -> torch.Tensor:
                k_q = self.fhrr.bind(u_q, r_q)
                v_hip = torch.bmm(k_q, m_hip)
                v_neo, _ = self._neocortex_read(k_q, m_neo)

                n_hip = v_hip.norm(dim=-1, keepdim=True)
                n_neo = v_neo.norm(dim=-1, keepdim=True)
                cos_hn = (
                    F.normalize(v_hip, dim=-1, eps=1e-6)
                    * F.normalize(v_neo, dim=-1, eps=1e-6)
                ).sum(dim=-1, keepdim=True)
                feat = torch.cat((n_hip, n_neo, cos_hn, has_neo.expand_as(n_hip)), dim=-1)
                g_neo = torch.sigmoid(self.fuse_gate(feat)) * has_neo
                return (1.0 - g_neo) * v_hip + g_neo * v_neo

            u_out = self.q_reader(
                query_tokens,
                self.embedder,
                _mem_read,
                max_hops=max_hops,
                cleanup_mode=self.cleanup_mode,
            )
            return self.head(u_out)


def build_model(d_model: int = D_MODEL) -> BaseProseBrainModel:
    return S5BrainE16Model(d_model=d_model)
