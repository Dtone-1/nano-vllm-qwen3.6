from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        prefix_cache_enabled: bool = True,
    ):
        self.block_size = block_size
        self.prefix_cache_enabled = prefix_cache_enabled
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    def _num_blocks_for_tokens(self, num_tokens: int) -> int:
        if num_tokens < 0:
            raise ValueError('KV token length must be non-negative')
        return (num_tokens + self.block_size - 1) // self.block_size

    def _projected_append_length(self, seq: Sequence) -> int:
        scheduled = seq.num_scheduled_tokens
        if not isinstance(scheduled, int) or isinstance(scheduled, bool):
            raise TypeError('num_scheduled_tokens must be an integer')
        if scheduled < 0:
            raise ValueError('num_scheduled_tokens must be non-negative')
        projected = seq.kv_num_tokens + max(scheduled, 1)
        if projected > seq.num_tokens:
            raise ValueError(
                'projected physical KV length cannot exceed logical length: '
                f'{projected} > {seq.num_tokens}'
            )
        return projected

    def _invalidate_block_hash(self, block_id: int):
        block = self.blocks[block_id]
        if self.hash_to_block_id.get(block.hash) == block_id:
            self.hash_to_block_id.pop(block.hash)
        block.hash = -1
        block.token_ids = []

    def _validate_active_block_table(self, seq: Sequence):
        if len(set(seq.block_table)) != len(seq.block_table):
            raise RuntimeError('block table contains duplicate IDs')
        invalid = [
            block_id
            for block_id in seq.block_table
            if block_id < 0
            or block_id >= len(self.blocks)
            or block_id not in self.used_block_ids
            or block_id in self.free_block_ids
            or self.blocks[block_id].ref_count <= 0
        ]
        if invalid:
            raise RuntimeError(f'block table contains invalid IDs: {invalid}')

    def are_blocks_exclusive(self, seq: Sequence) -> bool:
        self._validate_active_block_table(seq)
        return all(self.blocks[block_id].ref_count == 1 for block_id in seq.block_table)

    def assert_blocks_exclusive(self, seq: Sequence):
        self._validate_active_block_table(seq)
        shared = [
            block_id
            for block_id in seq.block_table
            if self.blocks[block_id].ref_count != 1
        ]
        if shared:
            details = ', '.join(
                f'{block_id}:{self.blocks[block_id].ref_count}'
                for block_id in shared
            )
            raise RuntimeError(
                'KV compression requires request-exclusive blocks; '
                f'non-exclusive block ref_counts are {details}'
            )

    def _update_full_block_hash(self, seq: Sequence, block_index: int):
        block_id = seq.block_table[block_index]
        block = self.blocks[block_id]
        token_ids = seq.block(block_index)
        if len(token_ids) != self.block_size:
            raise ValueError('only full logical blocks can be prefix hashed')
        prefix = (
            self.blocks[seq.block_table[block_index - 1]].hash
            if block_index > 0
            else -1
        )
        if block_index > 0 and prefix == -1:
            self._update_full_block_hash(seq, block_index - 1)
            prefix = self.blocks[seq.block_table[block_index - 1]].hash
        self._invalidate_block_hash(block_id)
        h = self.compute_hash(token_ids, prefix)
        block.update(h, token_ids)
        self.hash_to_block_id[h] = block_id

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if self.hash_to_block_id.get(block.hash) == block_id:
            self.hash_to_block_id.pop(block.hash)
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def _required_free_blocks(
        self,
        seq: Sequence,
        *,
        use_prefix_cache: bool,
    ) -> int:
        if not use_prefix_cache:
            return seq.num_blocks
        h = -1
        used_cache_hits = 0
        for i in range(max(seq.num_blocks - 1, 0)):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if (
                block_id == -1
                or self.blocks[block_id].token_ids != token_ids
            ):
                break
            if block_id in self.used_block_ids:
                used_cache_hits += 1
        return seq.num_blocks - used_cache_hits

    def can_allocate(
        self,
        seq: Sequence,
        disable_prefix_cache: bool = False,
    ) -> bool:
        use_prefix_cache = self.prefix_cache_enabled and not disable_prefix_cache
        required = self._required_free_blocks(
            seq, use_prefix_cache=use_prefix_cache
        )
        return len(self.free_block_ids) >= required

    def allocate(self, seq: Sequence, disable_prefix_cache: bool = False):
        assert not seq.block_table
        use_prefix_cache = self.prefix_cache_enabled and not disable_prefix_cache
        required = self._required_free_blocks(
            seq, use_prefix_cache=use_prefix_cache
        )
        if len(self.free_block_ids) < required:
            raise RuntimeError('insufficient free KV blocks for allocation')
        h = -1
        cache_miss = not use_prefix_cache
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            cacheable = use_prefix_cache and i < seq.num_blocks - 1
            if cacheable:
                h = self.compute_hash(token_ids, h)
                block_id = self.hash_to_block_id.get(h, -1)
                if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                    cache_miss = True
            else:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id)
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)

    def hash_computed_blocks(self, seq: Sequence, physical_end: int):
        if not self.prefix_cache_enabled:
            return
        if not 0 <= physical_end <= seq.num_tokens:
            raise ValueError(
                'computed physical prefix must lie inside logical tokens: '
                f'{physical_end} not in [0, {seq.num_tokens}]'
            )
        num_full_blocks = physical_end // self.block_size
        if num_full_blocks > len(seq.block_table):
            raise RuntimeError('computed prefix exceeds allocated block table')
        for block_index in range(num_full_blocks):
            block_id = seq.block_table[block_index]
            if self.blocks[block_id].hash == -1:
                self._update_full_block_hash(seq, block_index)

    def deallocate(self, seq: Sequence):
        self._validate_active_block_table(seq)
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()
        seq.reset_kv_state()

    def can_append(self, seq: Sequence) -> bool:
        self._validate_active_block_table(seq)
        projected_kv_num_tokens = self._projected_append_length(seq)
        required_blocks = self._num_blocks_for_tokens(projected_kv_num_tokens)
        if len(seq.block_table) > required_blocks:
            raise RuntimeError('block table exceeds projected physical KV length')
        additional_blocks = max(required_blocks - len(seq.block_table), 0)
        return len(self.free_block_ids) >= additional_blocks

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        self._validate_active_block_table(seq)
        projected_kv_num_tokens = self._projected_append_length(seq)
        required_blocks = self._num_blocks_for_tokens(projected_kv_num_tokens)
        if len(block_table) > required_blocks:
            raise RuntimeError('block table exceeds projected physical KV length')
        additional_blocks = required_blocks - len(block_table)
        if additional_blocks > len(self.free_block_ids):
            raise RuntimeError(
                'insufficient free KV blocks for projected physical append'
            )
        while len(block_table) < required_blocks:
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)

    def release_unused_tail_blocks(
        self,
        seq: Sequence,
        *,
        source_kv_num_tokens: int,
        new_kv_num_tokens: int,
    ) -> list[int]:
        '''Release only blocks outside a completed compressed KV context.'''
        if self.prefix_cache_enabled:
            raise RuntimeError(
                'KV compression block release requires prefix cache disabled'
            )
        for name, value in (
            ('source_kv_num_tokens', source_kv_num_tokens),
            ('new_kv_num_tokens', new_kv_num_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f'{name} must be an integer')
        if (
            not isinstance(seq.num_scheduled_tokens, int)
            or isinstance(seq.num_scheduled_tokens, bool)
            or seq.num_scheduled_tokens < 0
        ):
            raise TypeError(
                'num_scheduled_tokens must be a non-negative integer'
            )

        expected_source_kv_num_tokens = seq.kv_num_tokens + (
            seq.num_scheduled_tokens
            if seq.num_scheduled_tokens > 0
            else 0
        )
        if source_kv_num_tokens != expected_source_kv_num_tokens:
            raise ValueError(
                'compression source length must include every scheduled KV '
                f'token: {source_kv_num_tokens} != '
                f'{expected_source_kv_num_tokens}'
            )
        if not 0 <= new_kv_num_tokens < source_kv_num_tokens:
            raise ValueError(
                'compression must strictly reduce physical KV length: '
                f'{source_kv_num_tokens} -> {new_kv_num_tokens}'
            )

        source_blocks = self._num_blocks_for_tokens(source_kv_num_tokens)
        if len(seq.block_table) != source_blocks:
            raise RuntimeError(
                'block table length does not match compression source: '
                f'{len(seq.block_table)} != {source_blocks}'
            )
        if len(set(seq.block_table)) != len(seq.block_table):
            raise RuntimeError('compression block table contains duplicate IDs')
        invalid_block_ids = [
            block_id
            for block_id in seq.block_table
            if block_id < 0
            or block_id >= len(self.blocks)
            or block_id not in self.used_block_ids
            or block_id in self.free_block_ids
        ]
        if invalid_block_ids:
            raise RuntimeError(
                'compression block table contains invalid or free IDs: '
                f'{invalid_block_ids}'
            )
        hash_conflicts = [
            block_id
            for block_id in seq.block_table
            if self.blocks[block_id].hash != -1
            and self.hash_to_block_id.get(self.blocks[block_id].hash)
            != block_id
        ]
        if hash_conflicts:
            raise RuntimeError(
                'compression block hashes have inconsistent mappings: '
                f'{hash_conflicts}'
            )
        keep_blocks = self._num_blocks_for_tokens(new_kv_num_tokens)
        if keep_blocks > source_blocks:
            raise RuntimeError('compressed KV length requires more source blocks')

        self.assert_blocks_exclusive(seq)
        released_block_ids = list(seq.block_table[keep_blocks:])

        # Compaction rewrites physical contents in every retained destination
        # block, so no old logical prefix hash remains valid.
        for block_id in seq.block_table:
            self._invalidate_block_hash(block_id)

        for block_id in reversed(released_block_ids):
            block = self.blocks[block_id]
            block.ref_count -= 1
            self._deallocate_block(block_id)
        del seq.block_table[keep_blocks:]
        return released_block_ids
