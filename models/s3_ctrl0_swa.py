"""Stage-3 s3_ctrl0_swa: 1-segment sliding-window prose joint-attention baseline (O(1))."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arena_s3 import S3_ENT_OFFSET, S3_PAD_ID
from common import (
    BaseProseBrainModel,
    D_MODEL,
    LocalContextStem,
    N_HEADS,
    ProseTokenEmbedder,
    RMSNorm,
    TiedEntityHead,
    TransformerBlock,
)


class _ProseQueryPooler(nn.Module):
    """Compresses variable-length English questions [B, Q, L_Q] into [B, Q, d] query vectors."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.block = TransformerBlock(d_model, n_heads, mlp_ratio=2.0, max_seq_len=64)
        self.norm = RMSNorm(d_model)
        self.score = nn.Linear(d_model, 1, bias=False)

    def forward(self, embedder: ProseTokenEmbedder, query_tokens: torch.Tensor) -> torch.Tensor:
        bsz, n_q, q_len = query_tokens.shape
        qt = query_tokens.reshape(bsz * n_q, q_len)
        pad_mask = qt == S3_PAD_ID
        # Guard any hypothetical all-pad query row against softmax NaN.
        all_pad = pad_mask.all(dim=-1, keepdim=True)
        safe_valid = (~pad_mask) | all_pad

        emb = embedder(qt)
        attn_mask = safe_valid[:, None, None, :]
        h = self.norm(self.block(emb, use_rope=True, attn_mask=attn_mask))
        logits = self.score(h).squeeze(-1).masked_fill(~safe_valid, -1e4)
        weights = F.softmax(logits.float(), dim=-1).to(dtype=h.dtype).unsqueeze(-1)
        pooled = (h * weights).sum(dim=1)
        return pooled.view(bsz, n_q, h.shape[-1])


def _build_prose_joint_mask(ctx_pad: torch.Tensor, n_q: int) -> torch.Tensor:
    """Boolean mask [B, 1, C+Q, C+Q]: ctx sees non-pad ctx; each q sees non-pad ctx + self."""
    bsz, ctx_len = ctx_pad.shape
    tot = ctx_len + n_q
    device = ctx_pad.device
    ctx_valid = ~ctx_pad  # [B, C]

    mask = torch.zeros((bsz, tot, tot), dtype=torch.bool, device=device)
    # Every context row attends to all non-pad context tokens.
    mask[:, :ctx_len, :ctx_len] = ctx_valid.unsqueeze(1).expand(bsz, ctx_len, ctx_len)
    # Guard any padded or all-pad context row with self-attention so softmax stays finite.
    c_idx = torch.arange(ctx_len, device=device)
    mask[:, c_idx, c_idx] = True

    # Each query row attends to all non-pad context tokens plus itself only.
    mask[:, ctx_len:, :ctx_len] = ctx_valid.unsqueeze(1).expand(bsz, n_q, ctx_len)
    q_idx = torch.arange(n_q, device=device)
    mask[:, ctx_len + q_idx, ctx_len + q_idx] = True
    return mask.unsqueeze(1)


class S3Ctrl0SWA(BaseProseBrainModel):
    """Single-segment sliding-window baseline: stem + 4-layer joint-attention RoPE Transformer."""

    name = "s3_ctrl0_swa"
    uses_full_context = False
    supports_sleep_scaling = False
    supports_hnet_probe = False
    chunk_stride = 128

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = 4,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 4096,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=d_model, pad_id=S3_PAD_ID)
        self.stem = LocalContextStem(d_model, kernel_size=5)
        self.query_pooler = _ProseQueryPooler(d_model, n_heads)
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

    def process_segment(
        self,
        seg_tokens: torch.Tensor,
        mem_state: Any,
        *,
        seg_idx: int,
        is_last: bool,
        sleep_steps: int = 2,
    ) -> Tuple[Any, Dict[str, Any]]:
        # Intentionally discards prior segments; answers strictly from last_seg_tokens.
        return None, {}

    def _forward_joint(self, ctx_tokens: torch.Tensor, query_tokens: torch.Tensor) -> torch.Tensor:
        ctx_pad = ctx_tokens == S3_PAD_ID
        ctx_emb = self.stem(self.embedder(ctx_tokens))
        q_vec = self.query_pooler(self.embedder, query_tokens)

        x = torch.cat((ctx_emb, q_vec), dim=1)
        ctx_len = ctx_tokens.shape[1]
        attn_mask = _build_prose_joint_mask(ctx_pad, query_tokens.shape[1])
        for blk in self.blocks:
            x = blk(x, use_rope=True, attn_mask=attn_mask)
        return self.head(self.out_norm(x[:, ctx_len:, :]))

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_seg_tokens: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        del mem_state, max_hops
        return self._forward_joint(last_seg_tokens, query_tokens)


def build_model(d_model: int = D_MODEL) -> BaseProseBrainModel:
    return S3Ctrl0SWA(d_model=d_model)
