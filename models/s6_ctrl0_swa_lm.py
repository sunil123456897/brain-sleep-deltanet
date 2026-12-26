"""Stage-6 s6_ctrl0_swa_lm: 4-layer causal SWA (W=128) autoregressive LM baseline (O(1))."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BaseLMBrainModel, CausalSWABlock, RMSNorm


@dataclass
class S6SWACarryState:
    carry_tokens: torch.Tensor  # [B, window] int64 (strict O(1) sliding window carry)


class S6Ctrl0SWALM(BaseLMBrainModel):
    """4-layer causal SWA (W=128) LM with tied embeddings and fixed-width carry."""

    name = "s6_ctrl0_swa_lm"
    uses_full_context = False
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
        window: int = 128,
        seg_len: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.window = window
        self.seg_len = seg_len

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()

        self.blocks = nn.ModuleList(
            [
                CausalSWABlock(d_model=d_model, n_heads=n_heads, mlp_ratio=mlp_ratio, window=window)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_memory(self, batch_size: int, device: torch.device) -> S6SWACarryState:
        return S6SWACarryState(
            carry_tokens=torch.full(
                (batch_size, self.window), self.pad_id, device=device, dtype=torch.long
            )
        )

    def _update_carry(self, win_tok: torch.Tensor) -> torch.Tensor:
        if win_tok.shape[1] >= self.window:
            return win_tok[:, -self.window :].detach()
        return F.pad(win_tok, (self.window - win_tok.shape[1], 0), value=self.pad_id).detach()

    def step_stream(
        self,
        tokens: torch.Tensor,
        mem_state: S6SWACarryState,
        *,
        sleep_steps: int = 2,
        commit: bool = True,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, S6SWACarryState, Dict[str, Any]]:
        del sleep_steps, memory_enabled
        seq_len = tokens.shape[1]
        carry = mem_state.carry_tokens
        lp_chunks: List[torch.Tensor] = []

        for start in range(0, seq_len, self.seg_len):
            end = min(start + self.seg_len, seq_len)
            seg = tokens[:, start:end]
            win = torch.cat((carry, seg), dim=1)
            win_pad = win == self.pad_id

            h = self.tok_emb(win)
            for blk in self.blocks:
                h = blk(h, pad_mask=win_pad)

            h_seg = h[:, self.window :, :]
            with torch.amp.autocast(tokens.device.type, enabled=False):
                logits = self.lm_head(self.out_norm(h_seg).float())
                lp_chunks.append(F.log_softmax(logits.float(), dim=-1))

            carry = self._update_carry(win)

        log_probs = torch.cat(lp_chunks, dim=1) if lp_chunks else tokens.new_empty(
            (tokens.shape[0], 0, self.vocab_size), dtype=torch.float32
        )
        aux_loss = tokens.new_zeros((), dtype=torch.float32)
        new_state = S6SWACarryState(carry_tokens=carry) if commit else mem_state
        return log_probs, aux_loss, new_state, {}


def build_model(
    d_model: int = 256,
    vocab_size: int = 4096,
    pad_id: int = 0,
) -> BaseLMBrainModel:
    return S6Ctrl0SWALM(d_model=d_model, vocab_size=vocab_size, pad_id=pad_id)
