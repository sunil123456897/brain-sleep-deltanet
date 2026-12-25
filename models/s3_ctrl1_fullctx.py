"""Stage-3 s3_ctrl1_fullctx: full-stream joint-attention prose Transformer oracle (O(L))."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from common import BaseProseBrainModel, D_MODEL
from models.s3_ctrl0_swa import S3Ctrl0SWA


class S3Ctrl1FullCtx(S3Ctrl0SWA):
    """Exact architectural twin of s3_ctrl0_swa attending over the full concatenated prose stream."""

    name = "s3_ctrl1_fullctx"
    uses_full_context = True
    supports_sleep_scaling = False
    supports_hnet_probe = False
    chunk_stride = 128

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
        if mem_state is None:
            return seg_tokens, {}
        return torch.cat((mem_state, seg_tokens), dim=1), {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_seg_tokens: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        del max_hops
        all_tokens = last_seg_tokens if mem_state is None else mem_state
        return self._forward_joint(all_tokens, query_tokens)


def build_model(d_model: int = D_MODEL) -> BaseProseBrainModel:
    return S3Ctrl1FullCtx(d_model=d_model)
