"""Dihedral-E8 causal language model."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .config import DihedralConfig
from .geometry_modules import (
    Cell600MessagePassing,
    ClockGate,
    GeometricAttentionBias,
    GeometryBuffers,
    GraphMessagePassing,
    HingeGate,
    LadderAttentionBias,
    LadderBuffers,
    ParityGate,
    PhononSplit,
    QuatNonlinearity,
    SameSignMessagePassing,
    SoftE8Quantizer,
    WindowCycle,
    residual_auxiliary_loss,
)
from .layers import CausalSelfAttention, RMSNorm, SwiGLU

try:
    from transformers.generation import GenerationMixin
except ImportError:  # older transformers
    from transformers import GenerationMixin  # type: ignore


class DecoderBlock(nn.Module):
    def __init__(
        self,
        config: DihedralConfig,
        geom: Optional[GeometryBuffers],
        layer_idx: int,
        ladder: Optional[LadderBuffers] = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.attn_norm = RMSNorm(config.d_model, config.rms_eps)
        self.ffn_norm = RMSNorm(config.d_model, config.rms_eps)
        bias = None
        if geom is not None and config.geometry_enabled("use_geom_attn_bias"):
            if ladder is not None and (
                config.ladder_enabled("use_chi_bias") or config.ladder_enabled("use_crossing_bias")
            ):
                bias = LadderAttentionBias(config, geom, ladder)
            else:
                bias = GeometricAttentionBias(config, geom)
        self.attn = CausalSelfAttention(config, geom_bias=bias)
        self.ffn = SwiGLU(config)
        self.quant = SoftE8Quantizer(config, geom) if geom is not None and config.geometry_enabled("use_soft_quant") else None
        self.parity = ParityGate(config, geom) if geom is not None and config.geometry_enabled("use_parity_gate") else None
        self.graph = GraphMessagePassing(config, geom) if geom is not None and config.geometry_enabled("use_graph_mp") else None
        self.quat = QuatNonlinearity(config) if config.geometry_enabled("use_quat_nonlinearity") else None
        self.clock = (
            ClockGate(config, geom, ladder=ladder)
            if geom is not None and config.geometry_enabled("use_clock_gate")
            else None
        )
        self.same_sign = (
            SameSignMessagePassing(config, geom, ladder)
            if geom is not None and ladder is not None and config.ladder_enabled("use_same_sign_mp")
            else None
        )
        self.cell600 = (
            Cell600MessagePassing(config, geom, ladder)
            if geom is not None and ladder is not None and config.ladder_enabled("use_cell600_mp")
            else None
        )
        self.window_cycle = (
            WindowCycle(config, ladder) if ladder is not None and config.ladder_enabled("use_window_cycle") else None
        )
        self.hinge = (
            HingeGate(config, geom, ladder)
            if geom is not None and ladder is not None and config.ladder_enabled("use_hinge_gate")
            else None
        )
        self.phonon = PhononSplit(config, ladder) if ladder is not None and config.ladder_enabled("use_phonon_split") else None
        self.dropout = nn.Dropout(config.dropout)
        self.use_fold = config.geometry_enabled("use_fold")
        self.clock_on_positions = config.clock_on_positions
        self.ladder = ladder
        self.use_clock_rope = bool(ladder is not None and config.ladder_enabled("use_clock_rope"))

    def _step(self) -> int:
        return self.layer_idx

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        step = self._step()
        gate = self.clock.multiplier(step) if self.clock is not None else 1.0
        rope_scale = 1.0
        if self.use_clock_rope and self.ladder is not None:
            rope_scale = self.ladder.clock_rope_scale[step % 14]
        hidden = hidden + gate * self.dropout(self.attn(self.attn_norm(hidden), rope_scale=rope_scale))
        hidden = hidden + gate * self.dropout(self.ffn(self.ffn_norm(hidden)))
        hard = None
        if self.quant is not None:
            hidden, hard = self.quant(hidden, step=step, use_fold=self.use_fold)
        if self.parity is not None:
            hidden = self.parity(hidden)
        if self.hinge is not None:
            hidden = self.hinge(hidden)
        if self.window_cycle is not None:
            hidden = self.window_cycle(hidden)
        if self.phonon is not None:
            hidden = self.phonon(hidden)
        if self.graph is not None:
            hidden = self.graph(hidden)
        if self.same_sign is not None:
            hidden = self.same_sign(hidden)
        if self.cell600 is not None:
            hidden = self.cell600(hidden)
        if self.quat is not None:
            hidden = self.quat(hidden)
        return hidden, hard


import transformers as _transformers

class DihedralPreTrainedModel(PreTrainedModel):
    config_class = DihedralConfig
    base_model_prefix = "dihedral"
    supports_gradient_checkpointing = True
    _tied_weights_keys = (
        {"lm_head.weight": "embed.weight"}
        if int(_transformers.__version__.split(".")[0]) >= 5
        else ["lm_head.weight"]
    )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


class DihedralForCausalLM(DihedralPreTrainedModel, GenerationMixin):
    def __init__(self, config: DihedralConfig) -> None:
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.geom = GeometryBuffers() if config.use_geometry else None
        self.ladder = (
            LadderBuffers(clock_base=config.clock_base, wave_amplitude=config.wave_amplitude)
            if config.use_geometry and config.use_ladder
            else None
        )
        if self.geom is not None:
            for name, tensor in self.geom.items().items():
                self.register_buffer(f"geom_{name}", tensor, persistent=True)
        if self.ladder is not None:
            for name, tensor in self.ladder.items().items():
                self.register_buffer(f"ladder_{name}", tensor, persistent=True)
        self.layers = nn.ModuleList(
            [DecoderBlock(config, self.geom, layer_idx=i, ladder=self.ladder) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self.post_init()
        if config.tie_embeddings:
            self.tie_weights()

    def tie_weights(self, *args, **kwargs) -> None:
        if getattr(self.config, "tie_embeddings", True) or getattr(self.config, "tie_word_embeddings", True):
            self.lm_head.weight = self.embed.weight
        self._sync_geom()

    def _sync_geom(self) -> None:
        if getattr(self, "geom", None) is not None:
            for name in self.geom.items():
                buf = getattr(self, f"geom_{name}", None)
                if buf is not None:
                    setattr(self.geom, name, buf)
        if getattr(self, "ladder", None) is not None:
            for name in self.ladder.items():
                buf = getattr(self, f"ladder_{name}", None)
                if buf is not None:
                    setattr(self.ladder, name, buf)

    def _apply(self, fn):
        super()._apply(fn)
        self._sync_geom()
        return self

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        del attention_mask, kwargs
        # This implementation recomputes the full prefix each step. Generation still works.
        use_cache = False
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        self._sync_geom()
        hidden = self.embed(input_ids)
        last_hard = None
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                def _run(h, lyr=layer):
                    out, hard = lyr(h)
                    # Checkpoint cannot easily return two tensors with None; stash hard outside.
                    return out
                hidden = checkpoint(_run, hidden, use_reentrant=False)
            else:
                hidden, hard = layer(hidden)
                if hard is not None:
                    last_hard = hard
        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            weight = float(self.config.residual_loss_weight)
            if weight > 0.0 and last_hard is not None and self.geom is not None:
                loss = loss + weight * residual_auxiliary_loss(last_hard, self.config.n_layers - 1, self.geom)

        if not return_dict:
            return ((loss, logits) if loss is not None else (logits,))
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
