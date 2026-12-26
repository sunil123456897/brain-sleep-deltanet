"""Stage-4 s4_titans_delta: Stage-3 delta memory + HopfieldLocalPointerWalkReader (O(1))."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from arena_s3 import S3_ENT_OFFSET, S3_PAD_ID
from common import (
    BaseProseBrainModel,
    BochnerFHRRBinder,
    ChunkBidirectionalProseBinder,
    D_MODEL,
    HopfieldLateralScanReader,
    N_HEADS,
    ProseTokenEmbedder,
    RMSNorm,
    SwiGLU,
    TiedEntityHead,
)


class S4TitansDelta(BaseProseBrainModel):
    """Chunk-bidirectional prose binder + FP32 delta matrix + Hopfield local pointer walk."""

    name = "s4_titans_delta"
    uses_full_context = False
    supports_sleep_scaling = False
    supports_hnet_probe = False
    chunk_stride = 128

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 256,
        max_window: int = 14,
        max_q_step: int = 4,
        n_inner: int = 3,
        fhrr_sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.n_inner = n_inner
        self.cleanup_mode: str = "learned"

        self.embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID)
        self.tuple_stem = ChunkBidirectionalProseBinder(
            d_model=d_model, n_heads=n_heads, max_window=max_window
        )
        self.binder = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=fhrr_sigma)

        # Control-path adapter modulates (alpha, lr, sal) without warping raw codebook alignment.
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

        self.q_reader = HopfieldLateralScanReader(
            vocab_words=S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID, use_cleanup=True
        )
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        # Strict O(1) state: [B, 256, 128] FP32 (128.0 KB/episode at B=1).
        return {
            "M": torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32)
        }

    def process_segment(
        self,
        seg_tokens: torch.Tensor,
        mem_state: Any,
        *,
        seg_idx: int,
        is_last: bool,
        sleep_steps: int = 2,
    ) -> Tuple[Any, Dict[str, Any]]:
        del seg_idx, is_last, sleep_steps
        # Keep segment-to-segment carry differentiable so pure query CE hits segment 0.
        m = mem_state["M"]
        pad_mask = seg_tokens == S3_PAD_ID
        valid_f = (~pad_mask).float()

        emb = self.embedder(seg_tokens)
        u, r, v, sal, h = self.tuple_stem(emb, pad_mask=pad_mask)
        k = self.binder.bind(u, r)

        with torch.amp.autocast(device_type=seg_tokens.device.type, enabled=False):
            h_f = h.float()
            h_ctrl = self.ctrl_adapter(self.ctrl_norm(h_f))
            sal_eff = (
                sal.float()
                * torch.sigmoid(self.sal_delta(h_ctrl).squeeze(-1) + 2.0)
                * valid_f
            ).clamp(0.0, 1.0)
            v_f = v.float()

            m_cur = m.float()
            pred_0 = torch.bmm(k, m_cur)
            err_0 = (v_f - pred_0) * sal_eff.unsqueeze(-1)
            denom_tok = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            surprise = err_0.norm(dim=-1).sum(dim=-1, keepdim=True) / denom_tok
            h_mean = (h_ctrl * valid_f.unsqueeze(-1)).sum(dim=1) / denom_tok
            ctx = torch.cat((h_mean, surprise), dim=-1)

            alpha = torch.sigmoid(self.alpha_net(ctx)).clamp(1e-5, 0.3).unsqueeze(-1)
            lr_total = (3.0 * torch.sigmoid(self.lr_net(ctx))).clamp(0.05, 3.0)
            lr_step = (lr_total / float(self.n_inner)).unsqueeze(-1)

            # Jacobi/Gershgorin overlap guard keeps parallel chunk updates stable for any chunk length.
            gram = torch.bmm(k, k.transpose(1, 2))
            overlap = torch.bmm(gram.pow(2), sal_eff.unsqueeze(-1)).squeeze(-1).clamp_min(1.0)
            w_sal = (sal_eff / overlap).unsqueeze(-1)

            m_cur = (1.0 - alpha) * m_cur
            m_max = 4.0 * math.sqrt(float(self.d_model))
            for _ in range(self.n_inner):
                err = (v_f - torch.bmm(k, m_cur)) * w_sal
                delta = torch.bmm(k.transpose(1, 2), err)
                m_cur = m_cur + lr_step * delta
                m_norm = m_cur.flatten(1).norm(dim=-1, keepdim=True).clamp_min(1e-6)
                m_cur = m_cur * (m_max / m_norm).clamp(max=1.0).unsqueeze(-1)

        return {"M": m_cur}, {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_seg_tokens: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        del last_seg_tokens
        m_f = mem_state["M"].float()

        def _read_mem(u_q: torch.Tensor, r_q: torch.Tensor) -> torch.Tensor:
            k_q = self.binder.bind(u_q, r_q)
            return torch.bmm(k_q, m_f)

        u_final = self.q_reader(
            query_tokens,
            self.embedder,
            _read_mem,
            max_hops=max_hops,
            cleanup_mode=self.cleanup_mode,
        )
        return self.head(u_final)


def build_model(d_model: int = D_MODEL) -> BaseProseBrainModel:
    return S4TitansDelta(d_model=d_model)
