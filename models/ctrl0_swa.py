"""CTRL-0: 1-day sliding-window joint-attention Transformer baseline (mem_state=None)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from common import (
    BaseBrainModel,
    D_MODEL,
    L_DAY,
    LocalContextStem,
    N_HEADS,
    QUERY_LEN,
    RMSNorm,
    SharedTokenEmbedder,
    TiedEntityHead,
    TransformerBlock,
)


def _build_joint_mask(ctx_len: int, q_len: int, device: torch.device) -> torch.Tensor:
    """Boolean mask [1, 1, ctx+q, ctx+q]: ctx bidirectional in ctx; each q sees ctx + self only."""
    tot = ctx_len + q_len
    mask = torch.zeros(tot, tot, dtype=torch.bool, device=device)
    mask[:ctx_len, :ctx_len] = True
    mask[ctx_len:, :ctx_len] = True
    idx = torch.arange(q_len, device=device)
    mask[ctx_len + idx, ctx_len + idx] = True
    return mask.unsqueeze(0).unsqueeze(0)


class Ctrl0SWA(BaseBrainModel):
    """Pure 1-day sliding window baseline: causal Conv1d stem + 4-layer joint-attn RoPE Transformer."""

    name = "ctrl0_swa"
    uses_full_context = False
    supports_sleep_scaling = False

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = 4,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedder = SharedTokenEmbedder(d_model)
        self.stem = LocalContextStem(d_model, kernel_size=4)
        self.q_proj = nn.Linear(QUERY_LEN * d_model, d_model, bias=False)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, mlp_ratio=mlp_ratio, max_seq_len=max_seq_len)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        return None

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        # Intentionally discards prior days so this control measures single-day visibility only.
        return None, {}

    def _encode_days_independent(self, tokens: torch.Tensor) -> torch.Tensor:
        """Apply LocalContextStem strictly per day so day boundaries never bleed."""
        bsz, total_len = tokens.shape
        if total_len % L_DAY == 0:
            n_days = total_len // L_DAY
            per_day = tokens.view(bsz * n_days, L_DAY)
            h = self.stem(self.embedder(per_day))
            return h.view(bsz, total_len, self.d_model)
        return self.stem(self.embedder(tokens))

    def _forward_joint(self, ctx_tokens: torch.Tensor, query_tokens: torch.Tensor) -> torch.Tensor:
        bsz, n_q, q_len = query_tokens.shape
        ctx = self._encode_days_independent(ctx_tokens)
        q_emb = self.embedder(query_tokens.reshape(bsz * n_q, q_len))
        q_vec = self.q_proj(q_emb.view(bsz, n_q, q_len * self.d_model))

        x = torch.cat([ctx, q_vec], dim=1)
        ctx_len = ctx.shape[1]
        attn_mask = _build_joint_mask(ctx_len, n_q, x.device)
        for blk in self.blocks:
            x = blk(x, use_rope=True, attn_mask=attn_mask)
        q_out = x[:, ctx_len:, :]
        return self.head(self.out_norm(q_out))

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_joint(last_day_tokens, query_tokens)


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return Ctrl0SWA(d_model=d_model)
