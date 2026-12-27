"""Pass 5 Pillar 2: Real Bit-Packed E8P KIVI KV-Cache (PackedE8KVCache).

Replaces Pass 3's simulated FP16 QuantizedKVCache with REAL bit-packed GPU memory
storage using our 2 KiB L1-resident E8P (2-bit uint16) and Residual-E8 (3-bit
uint16 + uint8) codecs:
  - Preserves first `sink_tokens` (default 4) in exact FP16 (StreamingLLM fix).
  - Keys (KIVI per-channel): buffered in a tiny FP16 residual window (< k_group_size,
    default 32 or 64) and flushed into bit-packed uint16 (+ uint8 for 3-bit) blocks
    across time per channel, eliminating persistent FP16 key storage.
  - Values (per-token along head_dim): immediately bit-packed into uint16 (+ uint8
    for 3-bit) per token, giving ~7.1x real VRAM compression at 2-bit (head_dim=128).
  - Compatible with HuggingFace `transformers` Cache / DynamicCache APIs (both 4.46+
    and 4.57+) including `model(..., past_key_values=cache)` and `model.generate(...)`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .e8_quant import rht_forward, rht_inverse
from .e8p_codec import (
    E8P_ALPHA3,
    E8P_SCALE,
    decode_e8_root_8bit,
    decode_e8p_16bit,
    encode_e8_root_8bit,
    encode_e8p_16bit,
)

try:
    from transformers.cache_utils import Cache as _HFCacheBase
except Exception:
    _HFCacheBase = object  # type: ignore


def _pack_e8p_group_block(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    seed: int,
    center: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Pack tensor whose last dim == `group_size` (multiple of 8) into real uint16 (+ uint8) codes.

    Returns (codes_u16, aux_u8, inv_scale_fp16, mean_fp16).
    """
    xf = x.float()
    if center:
        mean = xf.mean(dim=-1, keepdim=True)
        xc = xf - mean
        mean_fp16: Optional[torch.Tensor] = mean.squeeze(-1).to(torch.float16).contiguous()
    else:
        xc = xf
        mean_fp16 = None

    x_rot = rht_forward(xc, block_size=group_size, seed=seed)
    rms = x_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    s = E8P_SCALE[bits] / rms
    y8 = (x_rot * s).reshape(*x_rot.shape[:-1], group_size // 8, 8)

    c1, q1 = encode_e8p_16bit(y8)
    aux_u8: Optional[torch.Tensor] = None
    if bits == 3:
        res = (y8 - q1) / E8P_ALPHA3
        c2, _ = encode_e8_root_8bit(res)
        aux_u8 = c2.contiguous()

    inv_scale_fp16 = (1.0 / s).squeeze(-1).to(torch.float16).contiguous()
    return c1.contiguous(), aux_u8, inv_scale_fp16, mean_fp16


def _unpack_e8p_group_block(
    codes_u16: torch.Tensor,
    aux_u8: Optional[torch.Tensor],
    inv_scale_fp16: torch.Tensor,
    mean_fp16: Optional[torch.Tensor],
    bits: int,
    group_size: int,
    seed: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode real packed uint16 (+ uint8) block back to float tensor (..., group_size)."""
    q = decode_e8p_16bit(codes_u16)
    if bits == 3 and aux_u8 is not None:
        q = q + E8P_ALPHA3 * decode_e8_root_8bit(aux_u8)
    q_flat = q.reshape(*codes_u16.shape[:-1], group_size)
    x_rot = q_flat * inv_scale_fp16.float().unsqueeze(-1)
    xc = rht_inverse(x_rot, block_size=group_size, seed=seed)
    if mean_fp16 is not None:
        xc = xc + mean_fp16.float().unsqueeze(-1)
    return xc.to(out_dtype)


class _PackedKVLayerState:
    """Per-layer bit-packed K & V storage (zero persistent full-length FP16 cache)."""

    is_sliding: bool = False
    is_compileable: bool = False

    def __init__(self) -> None:
        self.seq_len: int = 0
        self.dtype: torch.dtype = torch.float16
        self.device: Optional[torch.device] = None
        self.head_dim: int = 0
        self.num_heads: int = 0
        self.batch_size: int = 0

        # Exact FP16 attention-sink prefix (default 4 tokens)
        self.k_sink: Optional[torch.Tensor] = None
        self.v_sink: Optional[torch.Tensor] = None

        # Streaming FP16 key residual buffer (< k_group_size tokens)
        self.k_res: Optional[torch.Tensor] = None

        # Packed Keys in unit-stride-D coalesced layout: (B, H, n_blocks, k_group_size // 8, D) uint16
        self.k_codes_t: Optional[torch.Tensor] = None
        self.k_aux_t: Optional[torch.Tensor] = None
        self.k_scales: Optional[torch.Tensor] = None   # (B, H, n_blocks, D) fp16
        self.k_means: Optional[torch.Tensor] = None    # (B, H, n_blocks, D) fp16
        self.k_packed_tokens: int = 0

        # Packed Values: concatenated along token dim T: (B, H, T_packed, D // 8) uint16
        self.v_codes: Optional[torch.Tensor] = None
        self.v_aux: Optional[torch.Tensor] = None
        self.v_scales: Optional[torch.Tensor] = None
        self.v_means: Optional[torch.Tensor] = None

    @property
    def is_initialized(self) -> bool:
        return self.seq_len > 0

    def get_seq_length(self) -> int:
        return self.seq_len

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cache_position: Any) -> Tuple[int, int]:
        if isinstance(cache_position, int):
            q_len = cache_position
        elif hasattr(cache_position, "ndim") and cache_position.ndim == 0:
            q_len = int(cache_position.item())
        else:
            q_len = int(cache_position.shape[0])
        return self.seq_len + q_len, 0

    def reset(self) -> None:
        self.seq_len = 0
        self.k_sink = None
        self.v_sink = None
        self.k_res = None
        self.k_codes_t = None
        self.k_aux_t = None
        self.k_scales = None
        self.k_means = None
        self.k_packed_tokens = 0
        self.v_codes = None
        self.v_aux = None
        self.v_scales = None
        self.v_means = None

    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.k_sink,
            self.v_sink,
            self.k_res,
            self.k_codes_t,
            self.k_aux_t,
            self.k_scales,
            self.k_means,
            self.v_codes,
            self.v_aux,
            self.v_scales,
            self.v_means,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def fp16_equivalent_bytes(self) -> int:
        if self.seq_len == 0:
            return 0
        # 2 tensors (K and V) * B * H * T * D * 2 bytes (FP16)
        return 2 * self.batch_size * self.num_heads * self.seq_len * self.head_dim * 2


class PackedE8KVCache(_HFCacheBase):
    """Real bit-packed 2-bit / 3-bit E8P KIVI KV-Cache for HuggingFace transformers."""

    def __init__(
        self,
        bits: int = 2,
        k_group_size: int = 32,
        sink_tokens: int = 4,
        center: bool = True,
        seed: int = 42,
    ) -> None:
        if bits not in (2, 3):
            raise ValueError(f"PackedE8KVCache supports bits in {{2, 3}}, got {bits}")
        if k_group_size % 8 != 0 or k_group_size < 8:
            raise ValueError(f"k_group_size must be a multiple of 8 >= 8, got {k_group_size}")
        self.bits = int(bits)
        self.k_group_size = int(k_group_size)
        self.sink_tokens = int(sink_tokens)
        self.center = bool(center)
        self.seed = int(seed)
        # Named `layers` to match HuggingFace transformers 4.57+ Cache base properties (is_sliding, __repr__, etc.)
        self.layers: List[_PackedKVLayerState] = []

    def _ensure_layer(self, layer_idx: int) -> _PackedKVLayerState:
        while len(self.layers) <= layer_idx:
            self.layers.append(_PackedKVLayerState())
        return self.layers[layer_idx]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def is_initialized(self) -> bool:
        return len(self.layers) > 0 and self.layers[0].seq_len > 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].seq_len

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def get_mask_sizes(self, cache_position: Any, layer_idx: int = 0) -> Tuple[int, int]:
        kv_offset = 0
        if isinstance(cache_position, int):
            q_len = cache_position
        elif hasattr(cache_position, "ndim") and cache_position.ndim == 0:
            q_len = int(cache_position.item())
        else:
            q_len = int(cache_position.shape[0])
        kv_length = self.get_seq_length(layer_idx) + q_len
        return kv_length, kv_offset

    def memory_bytes(self) -> int:
        """Exact GPU/CPU memory bytes currently allocated by packed KV buffers across all layers."""
        return sum(st.memory_bytes() for st in self.layers)

    def fp16_equivalent_bytes(self) -> int:
        """Exact FP16 bytes that an uncompressed DynamicCache would allocate for the same tokens."""
        return sum(st.fp16_equivalent_bytes() for st in self.layers)

    def compression_ratio(self) -> float:
        alloc = self.memory_bytes()
        if alloc == 0:
            return 1.0
        return self.fp16_equivalent_bytes() / float(alloc)

    def get_contiguous_packed_keys(
        self, layer_idx: int
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """O(1) zero-copy view of coalesced packed keys (B, H_kv, n_blocks, G//8, D) for fused attention."""
        if layer_idx >= len(self.layers):
            return None, None, None, None
        st = self.layers[layer_idx]
        return st.k_codes_t, st.k_aux_t, st.k_scales, st.k_means

    def _decode_keys(self, st: _PackedKVLayerState, layer_idx: int) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if st.k_sink is not None:
            parts.append(st.k_sink.to(st.dtype))
        if st.k_codes_t is not None:
            assert st.k_scales is not None
            k_seed = self.seed + 2 * layer_idx
            # k_codes_t: (B, H, n_blocks, G//8, D) -> transpose last 2 to (B, H, n_blocks, D, G//8)
            c_u16 = st.k_codes_t.transpose(-1, -2).contiguous()
            aux = st.k_aux_t.transpose(-1, -2).contiguous() if (self.bits == 3 and st.k_aux_t is not None) else None
            # Decodes (B, H, n_blocks, D, G) -> permute to (B, H, n_blocks, G, D) -> (B, H, n_blocks*G, D)
            blk_t = _unpack_e8p_group_block(
                c_u16, aux, st.k_scales, st.k_means if self.center else None,
                self.bits, self.k_group_size, k_seed, st.dtype,
            )
            bsz, h_kv, n_blks, head_dim, g_sz = blk_t.shape
            parts.append(blk_t.permute(0, 1, 2, 4, 3).reshape(bsz, h_kv, n_blks * g_sz, head_dim))
        if st.k_res is not None:
            parts.append(st.k_res.to(st.dtype))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)

    def _decode_values(self, st: _PackedKVLayerState, layer_idx: int) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if st.v_sink is not None:
            parts.append(st.v_sink.to(st.dtype))
        if st.v_codes is not None:
            assert st.v_scales is not None
            v_seed = self.seed + 2 * layer_idx + 1
            v_dec = _unpack_e8p_group_block(
                st.v_codes,
                st.v_aux,
                st.v_scales,
                st.v_means,
                self.bits,
                st.head_dim,
                v_seed,
                st.dtype,
            )
            parts.append(v_dec)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self._ensure_layer(layer_idx)
        bsz, n_heads, new_t, head_dim = key_states.shape
        st.batch_size = int(bsz)
        st.num_heads = int(n_heads)
        st.head_dim = int(head_dim)
        st.dtype = key_states.dtype
        st.device = key_states.device

        cur_len = st.seq_len
        keep = max(0, min(self.sink_tokens - cur_len, new_t))

        # 1) Attention-sink prefix kept in exact FP16
        if keep > 0:
            ks_new = key_states[:, :, :keep, :].to(torch.float16).contiguous()
            vs_new = value_states[:, :, :keep, :].to(torch.float16).contiguous()
            st.k_sink = ks_new if st.k_sink is None else torch.cat([st.k_sink, ks_new], dim=-2)
            st.v_sink = vs_new if st.v_sink is None else torch.cat([st.v_sink, vs_new], dim=-2)

        # 2) Keys: KIVI per-channel streaming residual -> flush full k_group_size blocks into real uint16
        k_tail = key_states[:, :, keep:, :]
        if k_tail.shape[-2] > 0:
            k_tail_fp16 = k_tail.to(torch.float16)
            res = k_tail_fp16 if st.k_res is None else torch.cat([st.k_res, k_tail_fp16], dim=-2)
            k_seed = self.seed + 2 * layer_idx
            n_full = res.shape[-2] // self.k_group_size
            if n_full > 0:
                t_pack = n_full * self.k_group_size
                full_blks = res[:, :, :t_pack, :].reshape(bsz, n_heads, n_full, self.k_group_size, head_dim)
                res = res[:, :, t_pack:, :]
                # (B, H, n_full, G, D) -> (B, H, n_full, D, G) for per-channel packing across time
                blks_t = full_blks.transpose(-1, -2).contiguous()
                c1, aux, inv_sc, mn = _pack_e8p_group_block(
                    blks_t, self.bits, self.k_group_size, k_seed, center=self.center
                )
                # Store unit-stride along D: (B, H, n_full, G//8, D) for coalesced fused Triton Q@K^T!
                c1_d = c1.transpose(-1, -2).contiguous()
                st.k_codes_t = c1_d if st.k_codes_t is None else torch.cat([st.k_codes_t, c1_d], dim=2)
                if aux is not None:
                    aux_d = aux.transpose(-1, -2).contiguous()
                    st.k_aux_t = aux_d if st.k_aux_t is None else torch.cat([st.k_aux_t, aux_d], dim=2)
                st.k_scales = inv_sc if st.k_scales is None else torch.cat([st.k_scales, inv_sc], dim=2)
                if mn is not None:
                    st.k_means = mn if st.k_means is None else torch.cat([st.k_means, mn], dim=2)
                st.k_packed_tokens += t_pack
            st.k_res = res.contiguous() if res.shape[-2] > 0 else None

        # 3) Values: immediately bit-pack per-token along head_dim into real uint16 (+ uint8 for 3-bit)
        v_tail = value_states[:, :, keep:, :]
        if v_tail.shape[-2] > 0:
            if head_dim % 8 != 0:
                raise ValueError(f"head_dim must be a multiple of 8 for PackedE8KVCache, got {head_dim}")
            v_seed = self.seed + 2 * layer_idx + 1
            vc, vaux, vsc, vmn = _pack_e8p_group_block(
                v_tail, self.bits, head_dim, v_seed, center=self.center
            )
            st.v_codes = vc if st.v_codes is None else torch.cat([st.v_codes, vc], dim=-2)
            if vaux is not None:
                st.v_aux = vaux if st.v_aux is None else torch.cat([st.v_aux, vaux], dim=-2)
            st.v_scales = vsc if st.v_scales is None else torch.cat([st.v_scales, vsc], dim=-1)
            if vmn is not None:
                st.v_means = vmn if st.v_means is None else torch.cat([st.v_means, vmn], dim=-1)

        st.seq_len += int(new_t)
        return self._decode_keys(st, layer_idx), self._decode_values(st, layer_idx)

    def reset(self) -> None:
        self.layers.clear()
