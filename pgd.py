"""L-inf PGD on a face embedding model (Madry et al., 2017), against one model or an ensemble of surrogates,
with the two standard transfer boosters as options: momentum (MI-FGSM) and input diversity (DI)."""
import torch
import torch.nn.functional as F


def glasses_mask(h=128, w=128):
    """0/1 mask (1, 1, h, w) shaped like an eyeglass frame on the fixed LFW crop (common.CROP): two elliptical rims
    around the eyes, a bridge and two temples, as in Sharif et al. (CCS 2016). Eye centres (38, 45) and (85, 45) were
    read off the mean test face. shortcut: one frame for every face, since the crop is not aligned; fit per face
    (landmarks) if the patch should sit exactly on each person's eyes."""
    y, x = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    sy, sx = h / 128, w / 128
    rim = lambda cx, cy: (((x - cx * sx) / (19 * sx)) ** 2 + ((y - cy * sy) / (13 * sy)) ** 2 <= 1) & (
        ((x - cx * sx) / (14 * sx)) ** 2 + ((y - cy * sy) / (8.5 * sy)) ** 2 > 1)
    bar = lambda x0, x1: (x >= x0 * sx) & (x < x1 * sx) & (y >= 40 * sy) & (y < 45 * sy)
    m = rim(38, 45) | rim(85, 45) | bar(56, 67) | bar(0, 20) | bar(103, 128)
    return m.float()[None, None]


def ensemble(models):
    """Several embedding models as one: concatenated unit embeddings / sqrt(k), so a dot product is their mean cosine similarity."""
    k = len(models)
    return lambda x: torch.cat([m(x) for m in models], dim=1) / k ** 0.5


def diverse(x, p):
    """Input diversity (Xie et al., CVPR 2019): with probability p, shrink the batch to a random size in [0.9 H, H]
    and zero-pad it back to H x H at a random offset. One draw per call, as in the authors' code.

    Xie et al. pad up to a larger size; padding back to the input size keeps every surrogate's input shape unchanged
    (FaceNet resizes to 160 x 160 anyway). shortcut: square inputs only (all crops here are 128 x 128), generalise if
    a non-square model input is added.
    """
    if p == 0 or torch.rand(()) >= p:  # p == 0 draws nothing, so plain PGD keeps its random stream
        return x
    h = x.shape[-1]
    r = torch.randint(int(0.9 * h), h + 1, ()).item()
    top, left = torch.randint(0, h - r + 1, (2,)).tolist()
    return F.pad(F.interpolate(x, size=(r, r), mode="nearest"), (left, h - r - left, top, h - r - top))


def pgd(model, x, ref_emb, eps, steps=20, sign=-1, momentum=0.0, diversity=0.0, mask=None):
    """Perturb x within an L-inf ball of radius eps, staying in [0, 1].

    sign = -1 pushes model(x) away from ref_emb (dodging: a genuine pair is rejected);
    sign = +1 pulls it towards ref_emb (impersonation: an impostor pair is accepted).
    sign may also be a (N, 1, 1, 1) tensor of +-1, one direction per pair (used by adversarial training).
    momentum > 0: MI-FGSM (Dong et al., CVPR 2018), the step follows an accumulated, L1-normalised gradient.
    diversity > 0: each gradient is taken through diverse(x, diversity) (DI, Xie et al., CVPR 2019).
    Both keep the random start, step size and projection of PGD, so only the named booster changes.
    mask (1, 1, H, W) of 0/1: perturb only where it is 1 (a patch attack, e.g. glasses_mask()).
    """
    if eps == 0:
        return x.clone()
    alpha = 2.5 * eps / steps  # step size from Madry et al.
    m = 1 if mask is None else mask
    x_adv = (x + m * torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)  # random start
    g = torch.zeros_like(x)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        sim = (model(diverse(x_adv, diversity)) * ref_emb).sum()  # pairs are independent in eval mode, so summing is per-sample
        (grad,) = torch.autograd.grad(sim, x_adv)
        if momentum:
            g = momentum * g + grad / grad.abs().sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
            grad = g
        x_adv = x_adv.detach() + sign * alpha * grad.sign()
        x_adv = (x + m * (x_adv - x).clamp(-eps, eps)).clamp(0, 1)
    return x_adv.detach()


@torch.no_grad()
def square(model, x, ref_emb, eps, queries=1000, sign=-1, p_init=0.05):
    """L-inf Square attack (Andriushchenko et al., ECCV 2020): random search with no gradients, one model query per step.

    A masking check: if this beats PGD on the same model, PGD's gradients were misleading. It maximises sign * cosine
    similarity to ref_emb, like pgd(); each step redraws one random square window per image to +-eps per channel and
    keeps it only where the objective improves. The window shrinks on the paper's schedule (rescaled to `queries`).
    """
    if eps == 0:
        return x.clone()
    n, c, h, w = x.shape
    score = lambda z: sign * (model(z) * ref_emb).sum(1)
    x_best = (x + eps * torch.randint(0, 2, (n, c, 1, w), device=x.device).mul(2).sub(1)).clamp(0, 1)  # vertical stripes
    best = score(x_best)
    for i in range(queries):
        it = int(i / queries * 10000)  # the paper's schedule is written for 10,000 queries
        p = p_init / 2 ** sum(it > t for t in (10, 50, 200, 500, 1000, 2000, 4000, 6000, 8000))
        s = max(round((p * h * w) ** 0.5), 1)
        top, left = torch.randint(0, h - s + 1, ()).item(), torch.randint(0, w - s + 1, ()).item()
        delta = x_best - x
        delta[:, :, top:top + s, left:left + s] = eps * torch.randint(0, 2, (n, c, 1, 1), device=x.device).mul(2).sub(1)
        cand = (x + delta).clamp(0, 1)
        new = score(cand)
        better = new > best
        x_best[better], best[better] = cand[better], new[better]
    return x_best
