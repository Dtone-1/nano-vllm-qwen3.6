from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()
    serialization_version = 1

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0    # tokens that don't need prefill
        self.num_scheduled_tokens = 0
        self.block_table = []
        self.state_slot_id = -1       # GDN state slot (-1 = not allocated)
        self.state_slot_needs_reset = False
        # Logical history and physical full-attention KV state have separate
        # lifetimes. A sampled token receives KV only after a successful call.
        self.kv_num_tokens = 0
        self.kv_uncompressed_start = 0
        self.pending_compression = None
        self.last_applied_compression_id = -1
        self.compression_count = 0
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        # Multimodal data (consumed on first prefill, then cleared)
        self.pixel_values = None       # torch.Tensor | None
        self.image_grid_thw = None     # torch.Tensor | None

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def num_kv_blocks(self):
        return (self.kv_num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_kv_block_num_tokens(self):
        if self.kv_num_tokens == 0:
            return 0
        return self.kv_num_tokens - (self.num_kv_blocks - 1) * self.block_size

    @property
    def num_uncompressed_kv_tokens(self):
        return self.kv_num_tokens - self.kv_uncompressed_start

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def commit_kv_tokens(self, num_tokens: int):
        '''Commit KV entries produced by one successful model invocation.'''
        if not isinstance(num_tokens, int) or isinstance(num_tokens, bool):
            raise TypeError('committed KV token count must be an integer')
        if num_tokens < 0:
            raise ValueError('committed KV token count must be non-negative')
        new_kv_num_tokens = self.kv_num_tokens + num_tokens
        if new_kv_num_tokens > self.num_tokens:
            raise ValueError(
                'committed KV length cannot exceed the logical token length: '
                f'{new_kv_num_tokens} > {self.num_tokens}'
            )
        self.kv_num_tokens = new_kv_num_tokens
        return self.kv_num_tokens

    def validate_kv_compression(
        self,
        request_id,
        source_kv_num_tokens: int,
        new_kv_num_tokens: int,
        kv_uncompressed_start: int,
    ):
        '''Validate one request-level compression event without mutating state.

        The source may be the committed physical length or the projected
        length after the current scheduled call. The latter lets a decode
        event include the KV entry written before scheduler-side commit.
        '''
        if not isinstance(request_id, int) or isinstance(request_id, bool):
            raise TypeError('compression request_id must be an integer')
        if request_id <= self.last_applied_compression_id:
            return False
        for name, value in (
            ('source_kv_num_tokens', source_kv_num_tokens),
            ('new_kv_num_tokens', new_kv_num_tokens),
            ('kv_uncompressed_start', kv_uncompressed_start),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f'{name} must be an integer')
        if (
            not isinstance(self.num_scheduled_tokens, int)
            or isinstance(self.num_scheduled_tokens, bool)
            or self.num_scheduled_tokens < 0
        ):
            raise TypeError(
                'num_scheduled_tokens must be a non-negative integer'
            )
        expected_source_kv_num_tokens = self.kv_num_tokens + (
            self.num_scheduled_tokens
            if self.num_scheduled_tokens > 0
            else 0
        )
        if source_kv_num_tokens != expected_source_kv_num_tokens:
            raise ValueError(
                'compression source length must include every scheduled KV '
                f'token: {source_kv_num_tokens} != '
                f'{expected_source_kv_num_tokens}'
            )
        if source_kv_num_tokens > self.num_tokens:
            raise ValueError(
                'compression source length cannot exceed the logical token '
                f'length: {source_kv_num_tokens} > {self.num_tokens}'
            )
        if not 0 <= new_kv_num_tokens < source_kv_num_tokens:
            raise ValueError(
                'compression must strictly shorten the physical KV length: '
                f'{source_kv_num_tokens} -> {new_kv_num_tokens}'
            )
        if not 0 <= kv_uncompressed_start <= new_kv_num_tokens:
            raise ValueError(
                'uncompressed KV frontier must be within the compressed '
                f'context: {kv_uncompressed_start} not in '
                f'[0, {new_kv_num_tokens}]'
            )
        return True

    def apply_kv_compression(
        self,
        request_id,
        source_kv_num_tokens: int,
        new_kv_num_tokens: int,
        kv_uncompressed_start: int,
    ):
        '''Apply one previously completed request-level compression event.'''
        should_apply = self.validate_kv_compression(
            request_id=request_id,
            source_kv_num_tokens=source_kv_num_tokens,
            new_kv_num_tokens=new_kv_num_tokens,
            kv_uncompressed_start=kv_uncompressed_start,
        )
        if not should_apply:
            return False

        self.kv_num_tokens = new_kv_num_tokens
        self.kv_uncompressed_start = kv_uncompressed_start
        self.pending_compression = None
        self.last_applied_compression_id = request_id
        self.compression_count += 1
        return True

    def reset_kv_state(self):
        '''Discard physical KV state while retaining logical history.'''
        self.kv_num_tokens = 0
        self.kv_uncompressed_start = 0
        self.pending_compression = None

    def __getstate__(self):
        last_state = self.token_ids if self.num_completion_tokens == 0 or self.num_cached_tokens < self.num_tokens else self.last_token
        return {
            'version': self.serialization_version,
            'seq_id': self.seq_id,
            'num_tokens': self.num_tokens,
            'num_prompt_tokens': self.num_prompt_tokens,
            'num_cached_tokens': self.num_cached_tokens,
            'num_scheduled_tokens': self.num_scheduled_tokens,
            'kv_num_tokens': self.kv_num_tokens,
            'kv_uncompressed_start': self.kv_uncompressed_start,
            'pending_compression': self.pending_compression,
            'last_applied_compression_id': self.last_applied_compression_id,
            'compression_count': self.compression_count,
            'block_table': self.block_table,
            'state_slot_id': self.state_slot_id,
            'state_slot_needs_reset': self.state_slot_needs_reset,
            'last_state': last_state,
            'temperature': self.temperature,
        }

    def __setstate__(self, state):
        if isinstance(state, dict):
            version = state.get('version', 1)
            if version > self.serialization_version:
                raise ValueError(
                    f'unsupported Sequence serialization version: {version}'
                )
            self.seq_id = state.get('seq_id')
            if self.seq_id is None:
                self.seq_id = next(Sequence.counter)
            self.num_tokens = state['num_tokens']
            self.num_prompt_tokens = state['num_prompt_tokens']
            self.num_cached_tokens = state.get('num_cached_tokens', 0)
            self.num_scheduled_tokens = state.get(
                'num_scheduled_tokens', 0
            )
            self.block_table = state.get('block_table', [])
            self.state_slot_id = state.get('state_slot_id', -1)
            self.state_slot_needs_reset = state.get(
                'state_slot_needs_reset', False
            )
            last_state = state.get('last_state', state.get('token_ids'))
            if last_state is None:
                last_state = state.get('last_token')
            self.temperature = state.get('temperature', 1.0)
            self.kv_num_tokens = state.get('kv_num_tokens', 0)
            self.kv_uncompressed_start = state.get(
                'kv_uncompressed_start', 0
            )
            self.pending_compression = state.get('pending_compression')
            self.last_applied_compression_id = state.get(
                'last_applied_compression_id', -1
            )
            self.compression_count = state.get('compression_count', 0)
        else:
            if len(state) == 7:
                self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, self.state_slot_id, last_state = state
                self.temperature = 1.0
            elif len(state) == 8:
                self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, self.state_slot_id, last_state, self.temperature = state
            else:
                raise ValueError(
                    'legacy Sequence state must contain 7 or 8 items'
                )
            self.seq_id = next(Sequence.counter)
            # A scalar legacy state identified decode: its latest sampled
            # logical token had not been written to KV yet. A list represented
            # prefill or re-prefill state.
            self.kv_num_tokens = min(
                self.num_cached_tokens - (not isinstance(last_state, list)),
                self.num_tokens,
            )
            self.kv_num_tokens = max(self.kv_num_tokens, 0)
            self.kv_uncompressed_start = 0
            self.pending_compression = None
            self.last_applied_compression_id = -1
            self.compression_count = 0
            self.state_slot_needs_reset = False
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
        if not 0 <= self.kv_uncompressed_start <= self.kv_num_tokens:
            raise ValueError(
                'serialized uncompressed KV frontier must be within physical '
                'KV length'
            )
        if not 0 <= self.kv_num_tokens <= self.num_tokens:
            raise ValueError(
                'serialized physical KV length must be within logical length'
            )
        if not isinstance(self.state_slot_needs_reset, bool):
            raise TypeError('state_slot_needs_reset must be a boolean')
        # Attributes not serialized (only live on rank 0 / scheduler side)
        self.pixel_values = None
        self.image_grid_thw = None
