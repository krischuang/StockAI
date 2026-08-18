"""
Random alpha formula generator.

Generates trees from the factor/operator pools using weighted random selection,
depth and operator count limits, and deduplication via canonical string hashes.
"""

from __future__ import annotations

import random
from typing import Optional

from .formula import (
    FACTOR_NAMES,
    FACTOR_WINDOWS,
    OPERATOR_DEFS,
    Node,
)


class AlphaGenerator:
    def __init__(
        self,
        seed: int | None = None,
        max_depth: int = 4,
        max_operators: int = 6,
        force_rank_root: bool = True,
    ) -> None:
        self.max_depth = max_depth
        self.max_operators = max_operators
        self.force_rank_root = force_rank_root
        self._rng = random.Random(seed)
        self._seen: set[str] = set()

        # Pre-compute weighted operator list
        self._ops = list(OPERATOR_DEFS.keys())
        self._op_weights = [OPERATOR_DEFS[op].weight for op in self._ops]

        # Separate unary and binary ops for smarter selection
        self._unary_ops = [k for k, v in OPERATOR_DEFS.items() if v.arity == 1]
        self._unary_weights = [OPERATOR_DEFS[k].weight for k in self._unary_ops]
        self._binary_ops = [k for k, v in OPERATOR_DEFS.items() if v.arity == 2]
        self._binary_weights = [OPERATOR_DEFS[k].weight for k in self._binary_ops]

        # Factor list (excluding bare factors that are less interesting alone)
        self._interesting_factors = list(FACTOR_NAMES)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_one(self) -> Node | None:
        """Generate a unique formula Node.  Returns None after 100 failed attempts."""
        for _ in range(100):
            node = self._build(depth=0, op_count=[0])
            formula_str = node.to_string()
            if formula_str not in self._seen:
                self._seen.add(formula_str)
                return node
        return None

    def generate_batch(self, n: int) -> list[Node]:
        results = []
        for _ in range(n * 10):
            if len(results) >= n:
                break
            node = self.generate_one()
            if node is not None:
                results.append(node)
        return results

    def reset_seen(self) -> None:
        self._seen.clear()

    # ── Private tree builder ──────────────────────────────────────────────────

    def _build(self, depth: int, op_count: list[int]) -> Node:
        """Recursively build a random formula sub-tree."""
        # Terminal conditions: max depth OR max ops used
        force_factor = (
            depth >= self.max_depth
            or op_count[0] >= self.max_operators
        )
        # Probabilistic early termination (more likely at deeper levels)
        early_stop_prob = max(0.0, 0.15 * depth)
        if not force_factor and self._rng.random() < early_stop_prob:
            force_factor = True

        if force_factor:
            return self._random_factor()

        # At root with force_rank, always use a cross-sectional op
        if depth == 0 and self.force_rank_root and self._rng.random() < 0.65:
            op_name = self._rng.choice(["rank", "zscore", "neg"])
            op_def = OPERATOR_DEFS[op_name]
        else:
            # Weighted choice among all operators
            op_name = self._rng.choices(self._ops, weights=self._op_weights, k=1)[0]
            op_def = OPERATOR_DEFS[op_name]

        op_count[0] += 1
        window: int | None = None
        if op_def.windows:
            window = self._rng.choice(op_def.windows)

        args: list[Node] = []
        if op_def.arity == 1:
            args = [self._build(depth + 1, op_count)]
        elif op_def.arity == 2:
            child1 = self._build(depth + 1, op_count)
            child2 = self._build(depth + 1, op_count)
            args = [child1, child2]

        return Node(name=op_name, args=args, window=window)

    def _random_factor(self) -> Node:
        name = self._rng.choice(self._interesting_factors)
        windows = FACTOR_WINDOWS.get(name)
        window = self._rng.choice(windows) if windows else None
        return Node(name=name, window=window)
