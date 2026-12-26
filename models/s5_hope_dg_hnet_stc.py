"""Stage-5: HOPE-CMS + Need Sleep + HiCL DG-MoE + H-Net + Galen STC.

Exact single-axis twin of s5_hope_dg_hnet adding ONLY Galen Sum-Invariant Synaptic
Transfer (STC): after SWS/REM sleep consolidates hippocampal traces into Neocortex,
verified memories (cos(pred_neo, hip_v) > 0.65) are selectively cleared from m_hip
to preserve fast-hippocampal headroom on extreme streams (L=5120, 500 facts).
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
    D_MODEL,
    HNetBoundaryRouter,
    HopfieldLateralScanReaderV2,
    N_HEADS,
    ProseTokenEmbedder,
    SyntaxInvariantProseBinder,
    TiedEntityHead,
)


@dataclass
class S5HopeDGHNetSTCMemState:
    m_hip: torch.Tensor         # [B, d_k, d_model] FP32
    hip_k: torch.Tensor         # [B, K_hip, d_k] FP32
    hip_v: torch.Tensor         # [B, K_hip, d_model] FP32
    hip_sal: torch.Tensor       # [B, K_hip] FP32
    m_neo: torch.Tensor         # [B, E, d_k, d_model] FP32
    neo_pop: torch.Tensor       # [B, E] FP32
    carry_tokens: torch.Tensor  # [B, 32] int64 (fixed width O(1) overlap carry)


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


class S5HopeDGHNetSTCModel(BaseProseBrainModel):
    """Exact STC twin of s5_hope_dg_hnet with post-sleep hippocampal clearance."""

    name = "s5_hope_dg_hnet_stc"
    uses_full_context = False
    supports_sleep_scaling = True
    supports_hnet_probe = True
    chunk_stride = 96

    _CARRY_WIDTH = 32
    _OVERLAP = 16

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 128,
        k_hip: int = 32,
        n_seg_extract: int = 16,
        n_experts: int = 8,
        max_window: int = 16,
        target_chunk: float = 10.0,
        sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.k_hip = k_hip
        self.n_seg_extract = n_seg_extract
        self.n_experts = n_experts
        self.cleanup_mode: str = "learned"

        self.embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID)
        self.hnet = HNetBoundaryRouter(d_model=d_model, target_chunk=target_chunk)
        self.binder_stem = SyntaxInvariantProseBinder(
            d_model=d_model,
            n_heads=n_heads,
            max_window=max_window,
            bar_cap=2.5,
            bar_drop=0.25,
            use_barrier=True,
        )
        self.fhrr = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=sigma)
        self.dg_router = FHRRDentateGyrusRouter(d_k=d_k, n_experts=n_experts, expansion=4, sparse_k=64)

        self.boundary_gate = nn.Linear(1, 1)
        self.hip_decay_logit = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.neo_decay_logit = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_hip_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.lr_stc_raw = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))

        self.fuse_gate = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.boundary_gate.weight.fill_(0.5)
            self.boundary_gate.bias.zero_()
            self.fuse_gate[-1].bias.fill_(1.2)

        self.q_reader = HopfieldLateralScanReaderV2(
            vocab_words=S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID, use_cleanup=True
        )
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> S5HopeDGHNetSTCMemState:
        return S5HopeDGHNetSTCMemState(
            m_hip=torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32),
            hip_k=torch.zeros(batch_size, self.k_hip, self.d_k, device=device, dtype=torch.float32),
            hip_v=torch.zeros(batch_size, self.k_hip, self.d_model, device=device, dtype=torch.float32),
            hip_sal=torch.zeros(batch_size, self.k_hip, device=device, dtype=torch.float32),
            m_neo=torch.zeros(batch_size, self.n_experts, self.d_k, self.d_model, device=device, dtype=torch.float32),
            neo_pop=torch.zeros(batch_size, self.n_experts, device=device, dtype=torch.float32),
            carry_tokens=torch.full(
                (batch_size, self._CARRY_WIDTH), S3_PAD_ID, device=device, dtype=torch.long
            ),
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

        g_row = (gram_abs.unsqueeze(1) * eff_g.transpose(1, 2).unsqueeze(2)).sum(dim=-1, keepdim=True).clamp_min(1.0)
        delta = torch.matmul(keys.unsqueeze(1).transpose(-2, -1), err_e / g_row)
        m_neo = m_neo + lr * delta
        neo_pop = (neo_pop + eff_g.sum(dim=1)).clamp_max(1e4)
        return m_neo, neo_pop, pred, aux_lb

    def process_segment(
        self,
        seg_tokens: torch.Tensor,
        mem_state: S5HopeDGHNetSTCMemState,
        *,
        seg_idx: int,
        is_last: bool,
        sleep_steps: int = 2,
    ) -> Tuple[S5HopeDGHNetSTCMemState, Dict[str, Any]]:
        cw = self._CARRY_WIDTH
        ov = self._OVERLAP
        win = torch.cat((mem_state.carry_tokens, seg_tokens), dim=1)
        win_len = win.shape[1]
        win_pad = win == S3_PAD_ID

        emb_win = self.embedder(win)
        p_b, barrier, ratio_loss = self.hnet(emb_win, pad_mask=win_pad)
        u, r, v, sal, _ = self.binder_stem(
            emb_win, self.embedder.ent_codebook, pad_mask=win_pad, barrier=barrier
        )

        s_i = cw if seg_idx == 0 else ov
        e_i = (win_len - ov) if (not is_last) else win_len
        if win_len >= cw:
            next_carry = win[:, -cw:]
        else:
            next_carry = F.pad(win, (cw - win_len, 0), value=S3_PAD_ID)

        hnet_probs = p_b[:, cw:]

        with torch.amp.autocast(seg_tokens.device.type, enabled=False):
            m_hip = mem_state.m_hip.float()
            hip_k = mem_state.hip_k.float()
            hip_v = mem_state.hip_v.float()
            hip_sal = mem_state.hip_sal.float()
            m_neo = mem_state.m_neo.float()
            neo_pop = mem_state.neo_pop.float()

            aux_lb = seg_tokens.new_zeros((), dtype=torch.float32)

            if e_i > s_i:
                u_c = u[:, s_i:e_i].float()
                r_c = r[:, s_i:e_i].float()
                v_c = v[:, s_i:e_i].float()
                pad_c = win_pad[:, s_i:e_i]
                sal_c = sal[:, s_i:e_i].float().masked_fill(pad_c, 0.0)

                k = self.fhrr.bind(u_c, r_c)
                gram_seg = torch.bmm(k, k.transpose(1, 2)).abs()

                hip_decay = torch.sigmoid(self.hip_decay_logit.float()) * 0.25
                lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.95
                m_hip = (1.0 - hip_decay) * m_hip
                pred_h = torch.bmm(k, m_hip)
                err_h = (v_c - pred_h) * sal_c.unsqueeze(-1)
                g_row_h = (gram_seg * sal_c.unsqueeze(1)).sum(dim=-1, keepdim=True).clamp_min(1.0)
                m_hip = m_hip + lr_hip * torch.bmm(k.transpose(1, 2), err_h / g_row_h)

                n_ext = min(self.n_seg_extract, k.shape[1])
                seg_top_idx = torch.topk(sal_c, k=n_ext, dim=1).indices
                idx_k = seg_top_idx.unsqueeze(-1).expand(-1, -1, self.d_k)
                idx_v = seg_top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
                cand_k = k.gather(1, idx_k)
                cand_v = v_c.gather(1, idx_v)
                cand_sal = sal_c.gather(1, seg_top_idx)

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

                if sleep_steps > 0:
                    p_commit = p_b[:, s_i:e_i].float()
                    c_valid = (~pad_c).float()
                    p_mean = (p_commit * c_valid).sum(dim=-1, keepdim=True) / c_valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    b_mod = (0.5 + 0.5 * torch.sigmoid(self.boundary_gate(p_mean))).view(-1, 1, 1, 1)

                    neo_decay = torch.sigmoid(self.neo_decay_logit.float()) * 0.10
                    lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.2 * b_mod
                    lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.2 * b_mod

                    m_neo = (1.0 - neo_decay) * m_neo
                    gram_hip = torch.bmm(hip_k, hip_k.transpose(1, 2)).abs()
                    k_rem = max(1, self.k_hip // 2)

                    aux_acc = seg_tokens.new_zeros((), dtype=torch.float32)
                    aux_count = 0
                    for _ in range(sleep_steps):
                        m_neo, neo_pop, pred_neo, aux_sws = self._neocortex_delta_write(
                            m_neo, neo_pop, hip_k, hip_v, hip_sal, gram_hip, lr_sws
                        )
                        aux_acc = aux_acc + aux_sws
                        aux_count += 1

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

                    # Galen Sum-Invariant Synaptic Transfer (STC): clear accepted Neocortex memories from m_hip.
                    pred_neo_post, _ = self._neocortex_read(hip_k, m_neo)
                    cos_n = (
                        F.normalize(pred_neo_post, dim=-1, eps=1e-6)
                        * F.normalize(hip_v, dim=-1, eps=1e-6)
                    ).sum(dim=-1)
                    acc_w = torch.sigmoid(8.0 * (cos_n - 0.65)) * hip_sal
                    pred_h_post = torch.bmm(hip_k, m_hip)
                    g_row_stc = (gram_hip * acc_w.unsqueeze(1)).sum(dim=-1, keepdim=True).clamp_min(1.0)
                    lr_stc = torch.sigmoid(self.lr_stc_raw.float()) * 0.6
                    m_hip = m_hip - lr_stc * torch.bmm(
                        hip_k.transpose(1, 2), (pred_h_post * acc_w.unsqueeze(-1)) / g_row_stc
                    )

                    aux_lb = 0.02 * (aux_acc / max(aux_count, 1))

            aux_loss = aux_lb + 0.02 * ratio_loss.float()

        state_out = S5HopeDGHNetSTCMemState(
            m_hip=m_hip,
            hip_k=hip_k,
            hip_v=hip_v,
            hip_sal=hip_sal,
            m_neo=m_neo,
            neo_pop=neo_pop,
            carry_tokens=next_carry,
        )
        return state_out, {"aux_loss": aux_loss, "hnet_probs": hnet_probs}

    def _dual_read(
        self,
        u_q: torch.Tensor,
        r_q: torch.Tensor,
        mem_state: S5HopeDGHNetSTCMemState,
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
        mem_state: S5HopeDGHNetSTCMemState,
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
                cleanup_mode=self.cleanup_mode,
            )
            return self.head(u_ans)


def build_model(d_model: int = D_MODEL) -> BaseProseBrainModel:
    return S5HopeDGHNetSTCModel(d_model=d_model)
