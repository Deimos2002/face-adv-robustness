"""Verification metrics and the statistics used to report them. A pair is accepted when similarity > threshold."""
import math

import torch


def threshold_at_far(sim, same, far):
    """Threshold that accepts at most `far` of the impostor pairs (same == False)."""
    impostor = sim[~same].sort(descending=True).values
    return impostor[int(far * len(impostor))].item()  # only the scores strictly above it are accepted


def threshold_at_tar(sim, same, tar):
    """Highest threshold that accepts at least `tar` of the genuine pairs (same == True)."""
    genuine = sim[same].sort(descending=True).values
    k = math.ceil(tar * len(genuine) - 1e-9)  # guard: 0.7 * 10 is 7.000000000000001 in floating point
    return torch.nextafter(genuine[k - 1], torch.tensor(-math.inf)).item()  # just below the k-th best genuine score


def rates(sim, same, thr):
    accept = sim > thr
    return {
        "tar": accept[same].float().mean().item(),  # genuine pairs accepted
        "far": accept[~same].float().mean().item(),  # impostor pairs accepted
        "accuracy": (accept == same).float().mean().item(),
    }


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes out of n (Wilson 1927; recommended by Brown, Cai, DasGupta 2001)."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value: b pairs flipped by attack A only, c by attack B only (same pairs for both)."""
    b, c = int(b), int(c)  # numpy ints would overflow in 2 ** n
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    """Holm (1979) adjusted p-values, in the input order: controls the chance of any false positive over the family."""
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        running = max(running, (len(ps) - rank) * ps[i])
        adjusted[i] = min(1.0, running)
    return adjusted
