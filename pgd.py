"""L-inf PGD on a face embedding model (Madry et al., 2017), against one model or an ensemble of surrogates,
with the two standard transfer boosters as options: momentum (MI-FGSM) and input diversity (DI)."""
import torch
import torch.nn.functional as F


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


def pgd(model, x, ref_emb, eps, steps=20, sign=-1, momentum=0.0, diversity=0.0):
    """Perturb x within an L-inf ball of radius eps, staying in [0, 1].

    sign = -1 pushes model(x) away from ref_emb (dodging: a genuine pair is rejected);
    sign = +1 pulls it towards ref_emb (impersonation: an impostor pair is accepted).
    sign may also be a (N, 1, 1, 1) tensor of +-1, one direction per pair (used by adversarial training).
    momentum > 0: MI-FGSM (Dong et al., CVPR 2018), the step follows an accumulated, L1-normalised gradient.
    diversity > 0: each gradient is taken through diverse(x, diversity) (DI, Xie et al., CVPR 2019).
    Both keep the random start, step size and projection of PGD, so only the named booster changes.
    """
    if eps == 0:
        return x.clone()
    alpha = 2.5 * eps / steps  # step size from Madry et al.
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)  # random start
    g = torch.zeros_like(x)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        sim = (model(diverse(x_adv, diversity)) * ref_emb).sum()  # pairs are independent in eval mode, so summing is per-sample
        (grad,) = torch.autograd.grad(sim, x_adv)
        if momentum:
            g = momentum * g + grad / grad.abs().sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
            grad = g
        x_adv = x_adv.detach() + sign * alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1)
    return x_adv.detach()
