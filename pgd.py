"""L-inf PGD on a face embedding model (Madry et al., 2017), against one model or an ensemble of surrogates."""
import torch


def ensemble(models):
    """Several embedding models as one: concatenated unit embeddings / sqrt(k), so a dot product is their mean cosine similarity."""
    k = len(models)
    return lambda x: torch.cat([m(x) for m in models], dim=1) / k ** 0.5


def pgd(model, x, ref_emb, eps, steps=20, sign=-1):
    """Perturb x within an L-inf ball of radius eps, staying in [0, 1].

    sign = -1 pushes model(x) away from ref_emb (dodging: a genuine pair is rejected);
    sign = +1 pulls it towards ref_emb (impersonation: an impostor pair is accepted).
    sign may also be a (N, 1, 1, 1) tensor of +-1, one direction per pair (used by adversarial training).
    """
    if eps == 0:
        return x.clone()
    alpha = 2.5 * eps / steps  # step size from Madry et al.
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)  # random start
    for _ in range(steps):
        x_adv.requires_grad_(True)
        sim = (model(x_adv) * ref_emb).sum()  # pairs are independent in eval mode, so summing is per-sample
        (grad,) = torch.autograd.grad(sim, x_adv)
        x_adv = x_adv.detach() + sign * alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(0, 1)
    return x_adv.detach()
