"""
Never compute the same thing twice.

Every steering method starts from the same noise, so until its first different decision it asks the
UNet exactly what the other methods asked. UNetMemo remembers the answers within one group of
matched runs. With a first check at step 15 of 50, that is about a third of every method after the first.
The images are the same as without it, because an answer is only reused for an identical question.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch


class UNetMemo:
    def __init__(self, unet: torch.nn.Module):
        self.compute = unet.forward
        self.answers: Dict[int, List[Tuple[torch.Tensor, tuple, float]]] = {}
        self.group = None
        self.saved_seconds = 0.0  # added back to the measured times, so every method shows its full cost
        unet.forward = self.forward

    def start(self, group) -> None:
        """Call before every run. Runs of one group must share prompt and face; a new group forgets the old answers."""
        if group != self.group:
            self.group = group
            self.answers.clear()

    def forward(self, sample, timestep, *args, **kwargs):
        known = self.answers.setdefault(int(timestep), [])
        for question, answer, seconds in known:
            if torch.equal(question, sample):
                self.saved_seconds += seconds
                return answer
        started = _now(sample)
        answer = self.compute(sample, timestep, *args, **kwargs)
        known.append((sample.clone(), answer, _now(sample) - started))
        return answer


def _now(tensor: torch.Tensor) -> float:
    if tensor.is_cuda:
        torch.cuda.synchronize()  # GPU work runs in the background; wait for it before reading the clock
    return time.time()
