"""Verification metrics. A pair is accepted when similarity > threshold."""
import torch


def threshold_at_far(sim, same, far):
    """Threshold that accepts at most `far` of the impostor pairs (same == False)."""
    impostor = sim[~same].sort(descending=True).values
    return impostor[int(far * len(impostor))].item()  # only the scores strictly above it are accepted


def rates(sim, same, thr):
    accept = sim > thr
    return {
        "tar": accept[same].float().mean().item(),  # genuine pairs accepted
        "far": accept[~same].float().mean().item(),  # impostor pairs accepted
        "accuracy": (accept == same).float().mean().item(),
    }
