"""
IF-SURE: Influence-Function-guided layer selection for quantization-robust unlearning.

Uses pre-computed DataInf influence scores to select which transformer blocks
to update during unlearning. Non-selected blocks are frozen via requires_grad=False.
"""

import json
import re

import numpy as np
from transformers import AutoModelForCausalLM

from .iterative import IterativeUnlearner


class IFSURE(IterativeUnlearner):
    """
    Influence-Function-guided SURE: Uses pre-computed block-level IF scores
    to select which transformer blocks to update during unlearning.

    Extends IterativeUnlearner (inherits compute_loss for GA/NPO + GDR/KLR).
    No optimizer_step override needed — block freezing via requires_grad=False.
    """

    def __init__(self, *args,
                 if_scores_file: str,
                 threshold: int = 95,
                 **kwargs):
        self.threshold = threshold
        super().__init__(*args, threshold=threshold, **kwargs)

        # Load pre-computed IF scores
        with open(if_scores_file) as f:
            scores_data = json.load(f)
        block_scores = scores_data["block_scores"]

        # Determine which blocks to update based on threshold percentile
        scores = [block_scores[str(i)] for i in range(len(block_scores))]
        gamma = np.percentile(scores, self.threshold)
        self.selected_blocks = {int(k) for k, v in block_scores.items() if v >= gamma}

        # Freeze all non-selected blocks
        frozen_count = 0
        trainable_count = 0
        for name, param in self.model.named_parameters():
            block_idx = self._extract_block_idx(name)
            if block_idx is not None and block_idx not in self.selected_blocks:
                param.requires_grad = False
                frozen_count += 1
            else:
                trainable_count += 1

        print(f'IF-SURE: Selected blocks {sorted(self.selected_blocks)} '
              f'(threshold={self.threshold}th percentile, gamma={gamma:.6f})')
        print(f'IF-SURE: {trainable_count} trainable / {trainable_count + frozen_count} total parameters')
        print(f'IF-SURE: Block scores: {dict(sorted(block_scores.items(), key=lambda x: float(x[1]), reverse=True))}')

    @staticmethod
    def _extract_block_idx(param_name: str) -> int | None:
        """Extract block index from parameter name like 'model.layers.15.self_attn.q_proj.weight'."""
        match = re.match(r'model\.layers\.(\d+)\.', param_name)
        return int(match.group(1)) if match else None
