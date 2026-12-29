"""BrainV2 model family: TransformerPP, HybridGatedDeltaNet, and BrainV2SleepDeltaNet."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from brain_v2.config import BrainV2Config, get_tier_config
from brain_v2.layers import (
    CausalAttentionLayer,
    GatedDeltaNetLayer,
    RMSNorm,
    SleepMemoryState,
    SleepNeocortexModule,
    count_non_emb_params,
    count_trainable_params,
    measure_state_bytes,
)


@dataclass
class BackboneState:
    layers: List[Any]


@dataclass
class BrainV2State:
    backbone: BackboneState
    sleep_mem: SleepMemoryState


def detach_state(obj: Any) -> Any:
    """Recursively detach all tensors inside a recurrent state tree while preserving metadata."""
    if torch.is_tensor(obj):
        return obj.detach()
    if is_dataclass(obj) and not isinstance(obj, type):
        kw = {f.name: detach_state(getattr(obj, f.name)) for f in fields(obj)}
        return type(obj)(**kw)
    if isinstance(obj, list):
        return [detach_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(detach_state(v) for v in obj)
    if isinstance(obj, dict):
        return {k: detach_state(v) for k, v in obj.items()}
    return obj


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TransformerPP(nn.Module):
    """Strong modern baseline: full causal RoPE attention + SwiGLU + RMSNorm (O(L) KV cache)."""

    uses_full_context = True
    supports_sleep = False

    def __init__(self, cfg: BrainV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.name = cfg.model_key
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.layers = nn.ModuleList(
            [
                CausalAttentionLayer(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_head=cfg.d_head,
                    d_ff=cfg.d_ff,
                    window=None,
                    rope_theta=cfg.rope_theta,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.d_model)
        self.apply(_init_weights)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[cfg.pad_id].zero_()

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> BackboneState:
        return BackboneState(layers=[lyr.init_state(batch_size, device, dtype) for lyr in self.layers])

    def detach_state(self, state: Optional[BackboneState]) -> Optional[BackboneState]:
        return detach_state(state)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        state: Optional[BackboneState] = None,
        *,
        commit: bool = True,
        commit_last: bool = True,
        sleep_steps: int = 0,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, BackboneState, Dict[str, Any]]:
        bsz, _ = tokens.shape
        h = self.tok_emb(tokens)
        layer_states = [None] * len(self.layers) if state is None else state.layers
        new_states = []
        for lyr, st in zip(self.layers, layer_states):
            h, nst = lyr(h, state=st)
            new_states.append(nst)

        h = self.out_norm(h)
        aux = h.new_zeros((), dtype=torch.float32)
        out_state = BackboneState(layers=new_states) if commit else (
            state if state is not None else self.init_state(bsz, tokens.device, h.dtype)
        )
        return h, aux, out_state, {}


class HybridGatedDeltaNet(nn.Module):
    """Strong modern O(1) baseline: 3:1 repeating GatedDeltaNet + SWA(256) hybrid."""

    uses_full_context = False
    supports_sleep = False

    def __init__(self, cfg: BrainV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.name = cfg.model_key
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        layers: List[nn.Module] = []
        for i in range(cfg.n_layers):
            if (i + 1) % 4 == 0:
                layers.append(
                    CausalAttentionLayer(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_head=cfg.d_head,
                        d_ff=cfg.d_ff,
                        window=cfg.swa_window,
                        rope_theta=cfg.rope_theta,
                    )
                )
            else:
                layers.append(
                    GatedDeltaNetLayer(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_head=cfg.d_head,
                        d_ff=cfg.d_ff,
                        chunk_size=cfg.chunk_size,
                        kernel_backend=cfg.kernel_backend,
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.out_norm = RMSNorm(cfg.d_model)
        self.apply(_init_weights)
        for lyr in self.layers:
            if isinstance(lyr, GatedDeltaNetLayer):
                nn.init.constant_(lyr.a_proj.bias, -2.0)
                nn.init.constant_(lyr.b_proj.bias, -0.5)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[cfg.pad_id].zero_()

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> BackboneState:
        return BackboneState(layers=[lyr.init_state(batch_size, device, dtype) for lyr in self.layers])

    def detach_state(self, state: Optional[BackboneState]) -> Optional[BackboneState]:
        return detach_state(state)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        state: Optional[BackboneState] = None,
        *,
        commit: bool = True,
        commit_last: bool = True,
        sleep_steps: int = 0,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, BackboneState, Dict[str, Any]]:
        bsz, _ = tokens.shape
        pad_mask = tokens == self.cfg.pad_id
        if not pad_mask.any():
            pad_mask = None
        h = self.tok_emb(tokens)
        layer_states = [None] * len(self.layers) if state is None else state.layers
        new_states = []
        for lyr, st in zip(self.layers, layer_states):
            h, nst = lyr(h, state=st, pad_mask=pad_mask)
            new_states.append(nst)

        h = self.out_norm(h)
        aux = h.new_zeros((), dtype=torch.float32)
        out_state = BackboneState(layers=new_states) if commit else (
            state if state is not None else self.init_state(bsz, tokens.device, h.dtype)
        )
        return h, aux, out_state, {}


class BrainV2SleepDeltaNet(nn.Module):
    """Scalable BrainV2: 3:1 GatedDeltaNet + SWA(256) backbone + macro-sleep DG-MoE neocortex.

    Memory hook is attached after layer (n_layers - 3) so the final DeltaNet + final SWA layers
    refine recalled latent memories. During streaming, hippocampus updates every hip_seg=256 tokens
    (zero sleep) and neocortical SWS+REM sleep runs every macro_seg=512 tokens.
    """

    uses_full_context = False
    supports_sleep = True

    def __init__(self, cfg: BrainV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.name = cfg.model_key
        self.hook_after_layer = max(0, cfg.n_layers - 3)
        self.hip_seg = min(cfg.hip_seg, cfg.macro_seg)
        self.macro_seg = cfg.macro_seg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        layers: List[nn.Module] = []
        for i in range(cfg.n_layers):
            if (i + 1) % 4 == 0:
                layers.append(
                    CausalAttentionLayer(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_head=cfg.d_head,
                        d_ff=cfg.d_ff,
                        window=cfg.swa_window,
                        rope_theta=cfg.rope_theta,
                    )
                )
            else:
                layers.append(
                    GatedDeltaNetLayer(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_head=cfg.d_head,
                        d_ff=cfg.d_ff,
                        chunk_size=cfg.chunk_size,
                        kernel_backend=cfg.kernel_backend,
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.sleep_mem = SleepNeocortexModule(
            d_model=cfg.d_model,
            n_mem_heads=cfg.n_mem_heads,
            d_mem_head=cfg.d_mem_head,
            n_experts=cfg.n_experts,
            k_hip=cfg.k_hip,
            n_extract=cfg.n_extract,
            dg_expansion=cfg.dg_expansion,
            dg_sparse_k=cfg.dg_sparse_k,
            norm_cap_head=cfg.norm_cap_head,
            ep_drop_train=cfg.ep_drop_train,
            sleep_tol=cfg.sleep_tol,
        )
        self.out_norm = RMSNorm(cfg.d_model)

        self.apply(_init_weights)
        for lyr in self.layers:
            if isinstance(lyr, GatedDeltaNetLayer):
                nn.init.constant_(lyr.a_proj.bias, -2.0)
                nn.init.constant_(lyr.b_proj.bias, -0.5)
        nn.init.normal_(self.sleep_mem.out_proj.weight, mean=0.0, std=0.04)
        nn.init.constant_(self.sleep_mem.sal_net[-1].bias, -0.3)
        nn.init.zeros_(self.sleep_mem.fuse_gate[-1].bias)
        nn.init.zeros_(self.sleep_mem.mem_gate[-1].bias)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[cfg.pad_id].zero_()

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> BrainV2State:
        return BrainV2State(
            backbone=BackboneState(layers=[lyr.init_state(batch_size, device, dtype) for lyr in self.layers]),
            sleep_mem=self.sleep_mem.init_state(batch_size, device),
        )

    def detach_state(self, state: Optional[BrainV2State]) -> Optional[BrainV2State]:
        return detach_state(state)

    def sleep_consolidate(
        self,
        state: BrainV2State,
        *,
        max_sleep_steps: int = 8,
        tol: Optional[float] = None,
        adaptive: bool = True,
    ) -> Tuple[BrainV2State, Dict[str, Any]]:
        new_mem, info = self.sleep_mem.sleep_consolidate(
            state.sleep_mem, max_sleep_steps=max_sleep_steps, tol=tol, adaptive=adaptive
        )
        return BrainV2State(backbone=state.backbone, sleep_mem=new_mem), info

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        state: Optional[BrainV2State] = None,
        *,
        commit: bool = True,
        commit_last: bool = True,
        sleep_steps: Optional[int] = None,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, BrainV2State, Dict[str, Any]]:
        bsz, total_len = tokens.shape
        device = tokens.device
        n_sleep = self.cfg.sleep_steps_train if sleep_steps is None else max(int(sleep_steps), 0)

        if state is None:
            layer_states = [None] * len(self.layers)
            mem_state = self.sleep_mem.init_state(bsz, device)
            mem_populated = False
        else:
            layer_states = list(state.backbone.layers)
            mem_state = state.sleep_mem
            mem_populated = bool((mem_state.has_prev > 0.5).any().item())

        full_pad_mask = tokens == self.cfg.pad_id
        if not full_pad_mask.any():
            full_pad_mask = None

        # 1. Hoist ALL lower layers OUTSIDE the segment loop (1 parallel pass over full L).
        emb_all = self.tok_emb(tokens)
        h_mid = emb_all
        new_layer_states: List[Any] = []
        for li in range(self.hook_after_layer + 1):
            h_mid, nst = self.layers[li](h_mid, state=layer_states[li], pad_mask=full_pad_mask)
            new_layer_states.append(nst)

        # 2. Lightweight causal dual-memory read/commit loop (zero backbone calls inside!).
        inj_chunks: List[torch.Tensor] = []
        total_aux = tokens.new_zeros((), dtype=torch.float32)
        n_macro_sleeps = 0

        for start in range(0, total_len, self.hip_seg):
            end = min(start + self.hip_seg, total_len)
            h_seg = h_mid[:, start:end]
            seg_pad = full_pad_mask[:, start:end] if full_pad_mask is not None else None

            if memory_enabled and mem_populated:
                h_inj = self.sleep_mem.read(h_seg, mem_state, memory_enabled=True)
            else:
                h_inj = h_seg
            inj_chunks.append(h_inj)

            is_last_seg = end >= total_len
            if commit and (commit_last or not is_last_seg):
                will_sleep = (mem_state.tokens_since_sleep + (end - start)) >= self.macro_seg
                mem_state, aux_seg = self.sleep_mem.commit_segment(
                    h_mid=h_seg,
                    tok_emb_seg=emb_all[:, start:end],
                    state=mem_state,
                    pad_mask=seg_pad,
                    run_sleep=will_sleep,
                    sleep_steps=n_sleep,
                )
                mem_populated = True
                if will_sleep and n_sleep > 0:
                    n_macro_sleeps += 1
                total_aux = total_aux + aux_seg

        # 3. Hoist ALL upper layers OUTSIDE the segment loop (1 parallel pass over full L).
        h_up = torch.cat(inj_chunks, dim=1) if len(inj_chunks) > 1 else inj_chunks[0]
        for li in range(self.hook_after_layer + 1, len(self.layers)):
            h_up, nst = self.layers[li](h_up, state=layer_states[li], pad_mask=full_pad_mask)
            new_layer_states.append(nst)

        h_all = self.out_norm(h_up)
        if commit:
            out_state = BrainV2State(backbone=BackboneState(layers=new_layer_states), sleep_mem=mem_state)
        else:
            out_state = state if state is not None else self.init_state(bsz, device, h_all.dtype)
        return h_all, total_aux, out_state, {"n_macro_sleeps": n_macro_sleeps}


def build_v2_model(
    model_key: str,
    tier: str = "tier_s",
    **overrides: Any,
) -> nn.Module:
    cfg = get_tier_config(tier=tier, model_key=model_key, **overrides)
    if model_key == "v2_transformer_pp":
        return TransformerPP(cfg)
    if model_key == "v2_gated_deltanet":
        return HybridGatedDeltaNet(cfg)
    if model_key == "v2_brain_sleep_deltanet":
        return BrainV2SleepDeltaNet(cfg)
    raise ValueError(f"Unknown model_key {model_key!r}")


__all__ = [
    "BackboneState",
    "BrainV2State",
    "detach_state",
    "TransformerPP",
    "HybridGatedDeltaNet",
    "BrainV2SleepDeltaNet",
    "build_v2_model",
    "count_trainable_params",
    "count_non_emb_params",
    "measure_state_bytes",
]
