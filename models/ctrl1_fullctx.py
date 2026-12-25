"""CTRL-1: Full-context oracle joint-attention Transformer (concatenates all D days, O(D) memory)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from common import BaseBrainModel, D_MODEL
from models.ctrl0_swa import Ctrl0SWA


class Ctrl1FullCtx(Ctrl0SWA):
    """Exact architectural twin of ctrl0_swa run over all concatenated day tokens."""

    name = "ctrl1_fullctx"
    uses_full_context = True
    supports_sleep_scaling = False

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
        if mem_state is None:
            return day_tokens, {}
        return torch.cat([mem_state, day_tokens], dim=1), {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        all_tokens = last_day_tokens if mem_state is None else mem_state
        return self._forward_joint(all_tokens, query_tokens)


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return Ctrl1FullCtx(d_model=d_model)
