"""Batched autoregressive rollout with a per-case score at every step."""

import torch

from .data import STATS


def loss(task, pred, target):
    error = pred.float() - target
    if task in ("ns", "demo"):
        return 6 * (error.square() + error.abs()).mean()
    return error.square().mean()


@torch.no_grad()
def rollout(model, task, x, y, *, validation=False):
    # Targets are used only for scoring. Static medium fields are never forecast.
    n = y.shape[2]
    state, material = x[:, :n], x[:, n:]
    scale = 1
    if not validation and task in ("ns", "demo"):
        ref = torch.cat([state[:, None], y], 1).flatten(1)
        span = ref.amax(1) - ref.amin(1)
        if torch.any(span <= 0):
            raise ValueError("Undefined nMSE for a constant reference")
        scale = span[:, None, None, None].reciprocal()
    if not validation and task == "rd":
        scale = y.new_tensor(STATS["rd"]["std"])[None, :, None, None]
    scores = []
    for target in y.unbind(1):
        state = model(torch.cat((state, material), 1) if material.size(1) else state)
        err = (state - target) * scale
        score = err.square()
        if validation and task in ("ns", "demo"):
            score = 6 * (score + err.abs())
        scores.append(score.mean((1, 2, 3)))
    return torch.stack(scores, 1)
