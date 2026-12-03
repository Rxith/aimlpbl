"""Ranked and queue-based cache eviction policies."""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .features import History
from .model import reuse_probability

@dataclass
class Entry:
    object_id: int
    size_bytes: int
    inserted: int
    last_access: int
    frequency: int = 1  # LFU counts the insertion. S3-FIFO counts only hits.

class LRU:
    name = "LRU"
    def eviction_order(self, entries: dict[int, Entry], history: History,
                       index: int, timestamp: float) -> list[int]:
        return sorted(entries, key=lambda k: (entries[k].last_access, k))

class LFU:
    name = "LFU"
    def eviction_order(self, entries: dict[int, Entry], history: History,
                       index: int, timestamp: float) -> list[int]:
        return sorted(entries, key=lambda k: (entries[k].frequency, entries[k].last_access, k))

class ML:
    name = "ML"
    def __init__(self, model: RandomForestClassifier) -> None:
        self.model = model

    def eviction_order(self, entries: dict[int, Entry], history: History,
                       index: int, timestamp: float) -> list[int]:
        keys = list(entries)
        x = np.asarray([history.features(k, entries[k].size_bytes, index, timestamp) for k in keys])
        probability = reuse_probability(self.model, x)
        # Reuse probability per byte is a heuristic, not an optimal knapsack solution.
        values = {k: p / entries[k].size_bytes for k, p in zip(keys, probability)}
        return sorted(keys, key=lambda k: (values[k], entries[k].last_access, k))


@dataclass(eq=False)
class _SIEVENode:
    object_id: int
    visited: bool = False
    older: "_SIEVENode | None" = None
    newer: "_SIEVENode | None" = None


class SIEVE:
    name = "SIEVE"

    def __init__(self) -> None:
        self._nodes: dict[int, _SIEVENode] = {}
        self._oldest: _SIEVENode | None = None
        self._newest: _SIEVENode | None = None
        self._hand: _SIEVENode | None = None

    def hit(self, entry: Entry) -> None:
        self._nodes[entry.object_id].visited = True

    def insert(self, entry: Entry) -> None:
        node = _SIEVENode(entry.object_id, older=self._newest)
        if self._newest is None:
            self._oldest = node
        else:
            self._newest.newer = node
        self._newest = self._nodes[entry.object_id] = node

    def evict(self, _capacity_bytes: int) -> int:
        oldest = self._oldest
        assert oldest is not None
        node = self._hand or oldest
        while node.visited:
            node.visited = False
            node = node.newer or oldest

        self._hand = node.newer
        if node.older is None:
            self._oldest = node.newer
        else:
            node.older.newer = node.newer
        if node.newer is None:
            self._newest = node.older
        else:
            node.newer.older = node.older
        del self._nodes[node.object_id]
        return node.object_id


class S3FIFO:
    name = "S3-FIFO"

    def __init__(self) -> None:
        self._small: OrderedDict[int, Entry] = OrderedDict()
        self._main: OrderedDict[int, Entry] = OrderedDict()
        self._ghost: OrderedDict[int, int] = OrderedDict()
        self._small_bytes = self._main_bytes = self._ghost_bytes = 0

    def hit(self, entry: Entry) -> None:
        entry.frequency = min(entry.frequency + 1, 3)

    def insert(self, entry: Entry) -> None:
        entry.frequency = 0
        ghost_cost = self._ghost.pop(entry.object_id, 0)
        if ghost_cost:
            self._ghost_bytes -= ghost_cost
            self._main[entry.object_id] = entry
            self._main_bytes += entry.size_bytes
        else:
            self._small[entry.object_id] = entry
            self._small_bytes += entry.size_bytes

    def evict(self, capacity_bytes: int) -> int:
        small_target = (capacity_bytes + 9) // 10
        main_target = capacity_bytes - small_target
        if self._main and self._small_bytes < small_target:
            return self._evict_main()

        while self._small:
            key, entry = self._small.popitem(last=False)
            self._small_bytes -= entry.size_bytes
            if entry.frequency <= 1:
                self._remember(key, max(16, main_target // 8))
                return key
            entry.frequency = 0
            self._main[key] = entry
            self._main_bytes += entry.size_bytes
            if self._main_bytes > main_target:
                return self._evict_main()
        return self._evict_main()

    def _evict_main(self) -> int:
        while self._main:
            key, entry = self._main.popitem(last=False)
            if entry.frequency == 0:
                self._main_bytes -= entry.size_bytes
                return key
            entry.frequency -= 1
            self._main[key] = entry
        raise RuntimeError("S3-FIFO eviction requires at least one resident")

    def _remember(self, key: int, budget: int) -> None:
        # Charge a signed ID and eight bytes of modeled queue bookkeeping.
        cost = 8 + (int(key).bit_length() + 8) // 8
        if cost <= budget:
            while self._ghost_bytes + cost > budget:
                _, expired_cost = self._ghost.popitem(last=False)
                self._ghost_bytes -= expired_cost
            self._ghost[key] = cost
            self._ghost_bytes += cost
