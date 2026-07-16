import os
import math
from dataclasses import dataclass, field
from numbers import Real
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    full_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    is_hybrid: bool = False
    max_state_slots: int = 0
    enable_vision: bool = True
    enable_mtp: bool = False
    # Dynamic sparse KV-cache compression (decode only).
    kv_compress_enabled: bool = False
    kv_compress_period: int = 1024
    kv_compress_topk: int = 20
    kv_compress_window_blocks: int = 4
    kv_compress_keep_ratio: float = 0.5
    kv_compress_smoothing_window: int = 5
    kv_compress_sink_tokens: int = 1
    kv_compress_min_tokens: int = 0
    kv_compress_window_tokens: int = field(init=False, default=0)
    kv_compress_keep_tokens: int = field(init=False, default=0)
    prefix_cache_enabled: bool = field(init=False, default=True)
    num_kv_layers: int = field(init=False, default=0)
    # Vision / multimodal
    vision_config: object | None = None
    image_token_id: int = -1
    vision_start_token_id: int = -1
    vision_end_token_id: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self._validate_kv_compression_options()
        self.full_config = AutoConfig.from_pretrained(self.model)
        # Extract multimodal token IDs from full config
        if hasattr(self.full_config, 'image_token_id'):
            self.image_token_id = self.full_config.image_token_id
        if hasattr(self.full_config, 'vision_start_token_id'):
            self.vision_start_token_id = self.full_config.vision_start_token_id
        if hasattr(self.full_config, 'vision_end_token_id'):
            self.vision_end_token_id = self.full_config.vision_end_token_id
        # Extract vision config
        if self.enable_vision and hasattr(self.full_config, 'vision_config'):
            self.vision_config = self.full_config.vision_config
        # For multimodal configs (Qwen3.5), use the text sub-config as hf_config
        if hasattr(self.full_config, 'text_config'):
            self.hf_config = self.full_config.text_config
        else:
            self.hf_config = self.full_config
        # Ensure dtype is set
        if not hasattr(self.hf_config, 'dtype') or self.hf_config.dtype is None:
            import torch
            self.hf_config.dtype = torch.bfloat16
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        self.hf_config.max_model_len = self.max_model_len
        self.hf_config.enable_mtp = self.enable_mtp
        layer_types = getattr(self.hf_config, 'layer_types', None)
        self.is_hybrid = layer_types is not None
        if self.is_hybrid:
            self.num_kv_layers = sum(
                layer_type == 'full_attention' for layer_type in layer_types
            )
        else:
            self.num_kv_layers = self.hf_config.num_hidden_layers
        self.prefix_cache_enabled = not (
            self.is_hybrid or self.kv_compress_enabled
        )

        if self.kv_compress_enabled:
            if self.num_kv_layers <= 0:
                raise ValueError(
                    'KV compression requires at least one full-attention KV layer'
                )
            if self.kv_compress_min_tokens > self.max_model_len:
                raise ValueError(
                    'kv_compress_min_tokens must not exceed max_model_len '
                    'when KV compression is enabled'
                )

        for name in (
            'kv_compress_enabled',
            'kv_compress_period',
            'kv_compress_topk',
            'kv_compress_window_blocks',
            'kv_compress_keep_ratio',
            'kv_compress_smoothing_window',
            'kv_compress_sink_tokens',
            'kv_compress_min_tokens',
            'kv_compress_window_tokens',
            'kv_compress_keep_tokens',
            'num_kv_layers',
        ):
            setattr(self.hf_config, name, getattr(self, name))

    def _validate_kv_compression_options(self):
        if not isinstance(self.kv_compress_enabled, bool):
            raise ValueError('kv_compress_enabled must be a boolean')
        if self.kv_compress_enabled and self.enable_mtp:
            raise ValueError(
                'KV compression and MTP are mutually exclusive; '
                'disable either kv_compress_enabled or enable_mtp'
            )

        positive_int_options = {
            'kv_compress_period': self.kv_compress_period,
            'kv_compress_topk': self.kv_compress_topk,
            'kv_compress_window_blocks': self.kv_compress_window_blocks,
            'kv_compress_smoothing_window': self.kv_compress_smoothing_window,
        }
        for name, value in positive_int_options.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')

        if self.kv_compress_smoothing_window % 2 == 0:
            raise ValueError(
                'kv_compress_smoothing_window must be odd to preserve score length'
            )
        if (
            isinstance(self.kv_compress_sink_tokens, bool)
            or not isinstance(self.kv_compress_sink_tokens, int)
            or self.kv_compress_sink_tokens < 0
        ):
            raise ValueError('kv_compress_sink_tokens must be a non-negative integer')
        if (
            isinstance(self.kv_compress_min_tokens, bool)
            or not isinstance(self.kv_compress_min_tokens, int)
            or self.kv_compress_min_tokens < 0
        ):
            raise ValueError('kv_compress_min_tokens must be a non-negative integer')
        if (
            isinstance(self.kv_compress_keep_ratio, bool)
            or not isinstance(self.kv_compress_keep_ratio, Real)
            or not math.isfinite(self.kv_compress_keep_ratio)
            or not 0 < self.kv_compress_keep_ratio < 1
        ):
            raise ValueError('kv_compress_keep_ratio must be between 0 and 1')

        self.kv_compress_window_tokens = (
            self.kv_compress_window_blocks * self.kvcache_block_size
        )
        if self.kv_compress_smoothing_window > self.kv_compress_window_tokens:
            raise ValueError(
                'kv_compress_smoothing_window must not exceed the compression window'
            )
        self.kv_compress_keep_tokens = math.floor(
            self.kv_compress_window_tokens * self.kv_compress_keep_ratio
        )
        if not 1 <= self.kv_compress_keep_tokens < self.kv_compress_window_tokens:
            raise ValueError(
                'kv_compress_keep_ratio must retain at least one token and '
                'fewer tokens than the compression window'
            )

        minimum_compressible_tokens = (
            self.kv_compress_sink_tokens + self.kv_compress_window_tokens
        )
        if self.kv_compress_min_tokens == 0:
            self.kv_compress_min_tokens = minimum_compressible_tokens
        elif self.kv_compress_min_tokens < minimum_compressible_tokens:
            raise ValueError(
                'kv_compress_min_tokens must cover sink tokens and one full '
                'compression window'
            )
