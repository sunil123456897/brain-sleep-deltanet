"""Stage-2 s2_titans_delta: NeuralTupleBindStem + BochnerFHRR + FP32 linear delta matrix (O(1))."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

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
    RMSNorm,
    SharedTokenEmbedder,
    SwiGLU,
    TiedEntityHead,
)


class S2TitansDelta(BaseBrainModel):
    """Pure-neural tuple binder + frozen Bochner FHRR + chunk-parallel FP32 delta memory."""

    name = "s2_titans_delta"
    uses_full_context = False
    supports_sleep_scaling = False

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 256,
        max_window: int = 12,
        n_inner: int = 3,
        fhrr_sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.n_inner = n_inner

        self.embedder = SharedTokenEmbedder(d_model)
        self.tuple_stem = NeuralTupleBindStem(d_model, n_heads=n_heads, max_window=max_window)
        self.binder = BochnerFHRRBinder(d_model, d_k=d_k, sigma=fhrr_sigma)

        # Control-path adapter refines stem summary for adaptive (alpha, lr, sal) without warping
        # the raw entity codebook pathway used for zero-shot unseen entities and OOD 3-hop.
        self.ctrl_norm = RMSNorm(d_model)
        self.ctrl_adapter = SwiGLU(d_model, mlp_ratio=2.0)
        self.sal_delta = nn.Linear(d_model, 1, bias=True)
        nn.init.normal_(self.sal_delta.weight, std=0.02)
        nn.init.zeros_(self.sal_delta.bias)

        self.alpha_net = nn.Linear(d_model + 1, 1, bias=True)
        self.lr_net = nn.Linear(d_model + 1, 1, bias=True)
        nn.init.normal_(self.alpha_net.weight, std=0.02)
        nn.init.constant_(self.alpha_net.bias, -5.0)
        nn.init.normal_(self.lr_net.weight, std=0.02)
        nn.init.constant_(self.lr_net.bias, 0.5)

        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        # Strict O(1) state: [B, 256, 128] FP32 (128 KB/episode at B=1).
        return {
            "M": torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32)
        }

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        # Keep day-to-day carry differentiable so pure query CE gradients reach Day 0.
        m = mem_state["M"]
        emb = self.embedder(day_tokens)
        u, r, v, sal, h = self.tuple_stem(emb)
        k = self.binder.bind(u, r)  # [B, L, d_k], FP32 unit-norm

        with torch.amp.autocast(device_type=day_tokens.device.type, enabled=False):
            h_f = h.float()
            h_ctrl = self.ctrl_adapter(self.ctrl_norm(h_f))
            sal_eff = (sal.float() * torch.sigmoid(self.sal_delta(h_ctrl).squeeze(-1) + 2.0)).clamp(0.0, 1.0)
            v_f = v.float()

            m_cur = m.float()
            pred_0 = torch.bmm(k, m_cur)
            err_0 = (v_f - pred_0) * sal_eff.unsqueeze(-1)
            surprise = err_0.norm(dim=-1).mean(dim=-1, keepdim=True)
            ctx = torch.cat([h_ctrl.mean(dim=1), surprise], dim=-1)

            alpha = torch.sigmoid(self.alpha_net(ctx)).clamp(1e-5, 0.3).unsqueeze(-1)
            lr_total = (3.0 * torch.sigmoid(self.lr_net(ctx))).clamp(0.05, 3.0)
            lr_step = (lr_total / float(self.n_inner)).unsqueeze(-1)

            # Jacobi-style overlap guard keeps parallel chunk updates spectrally stable for any L.
            gram = torch.bmm(k, k.transpose(1, 2))
            overlap = torch.bmm(gram.pow(2), sal_eff.unsqueeze(-1)).squeeze(-1).clamp(min=1.0)
            w_sal = (sal_eff / overlap).unsqueeze(-1)

            m_cur = (1.0 - alpha) * m_cur
            m_max = 4.0 * math.sqrt(float(self.d_model))
            for _ in range(self.n_inner):
                err = (v_f - torch.bmm(k, m_cur)) * w_sal
                delta = torch.bmm(k.transpose(1, 2), err)
                m_cur = m_cur + lr_step * delta
                m_norm = m_cur.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
                m_cur = m_cur * (m_max / m_norm).clamp(max=1.0).unsqueeze(-1)

        return {"M": m_cur}, {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        del last_day_tokens
        m = mem_state["M"]
        with torch.amp.autocast(device_type=query_tokens.device.type, enabled=False):
            cur_u = self.embedder(query_tokens[:, :, 1]).float()
            rel_toks = query_tokens[:, :, 2:5]
            rel_active = rel_toks != PAD_ID
            rel_embs = self.embedder(rel_toks).float()
            m_f = m.float()

            for hop in range(rel_toks.shape[-1]):
                k_q = self.binder.bind(cur_u, rel_embs[:, :, hop, :])
                v_ret = torch.bmm(k_q, m_f)
                cur_u = torch.where(rel_active[:, :, hop].unsqueeze(-1), v_ret, cur_u)

        return self.head(cur_u)


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return S2TitansDelta(d_model=d_model)
