"""Stage-6 s6_ctrl1_fullctx_lm: 4-layer full-causal RoPE autoregressive LM oracle (O(L))."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BaseLMBrainModel, CausalSWABlock, RMSNorm


@dataclass
class S6FullCtxState:
    seen_tokens: torch.Tensor  # [B, T] int64 (grows linearly O(L))


class S6Ctrl1FullCtxLM(BaseLMBrainModel):
    """4-layer full-causal RoPE LM attending over all seen tokens with tied embeddings."""

    name = "s6_ctrl1_fullctx_lm"
    uses_full_context = True
    supports_sleep_scaling = False
    supports_hnet_probe = False

    def __init__(
        self,
        d_model: int = 256,
        vocab_size: int = 4096,
        pad_id: int = 0,
        n_heads: int = 4,
        n_layers: int = 4,
        mlp_ratio: float = 2.5,
        seg_len: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.seg_len = seg_len

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()

        self.blocks = nn.ModuleList(
            [
                CausalSWABlock(d_model=d_model, n_heads=n_heads, mlp_ratio=mlp_ratio, window=None)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_memory(self, batch_size: int, device: torch.device) -> S6FullCtxState:
        return S6FullCtxState(
            seen_tokens=torch.empty((batch_size, 0), device=device, dtype=torch.long)
        )

    def step_stream(
        self,
        tokens: torch.Tensor,
        mem_state: S6FullCtxState,
        *,
        sleep_steps: int = 2,
        commit: bool = True,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, S6FullCtxState, Dict[str, Any]]:
        del sleep_steps, memory_enabled
        seq_len = tokens.shape[1]
        if seq_len == 0:
            empty_lp = tokens.new_empty((tokens.shape[0], 0, self.vocab_size), dtype=torch.float32)
            return empty_lp, tokens.new_zeros((), dtype=torch.float32), mem_state, {}

        all_tok = torch.cat((mem_state.seen_tokens, tokens), dim=1)
        pad_mask = all_tok == self.pad_id

        h = self.tok_emb(all_tok)
        for blk in self.blocks:
            h = blk(h, pad_mask=pad_mask)

        h_cur = h[:, -seq_len:, :]
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = self.lm_head(self.out_norm(h_cur).float())
            log_probs = F.log_softmax(logits.float(), dim=-1)

        aux_loss = tokens.new_zeros((), dtype=torch.float32)
        new_state = S6FullCtxState(seen_tokens=all_tok.detach()) if commit else mem_state
        return log_probs, aux_loss, new_state, {}


def build_model(
    d_model: int = 256,
    vocab_size: int = 4096,
    pad_id: int = 0,
) -> BaseLMBrainModel:
    return S6Ctrl1FullCtxLM(d_model=d_model, vocab_size=vocab_size, pad_id=pad_id)
