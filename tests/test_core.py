import pytest
import torch
import torch.nn.functional as F

from common import JpegDefense, sample_pairs


def test_sample_pairs_gives_half_genuine_half_impostor():
    labels = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3])
    i1, i2, same = sample_pairs(labels, 40, torch.Generator().manual_seed(0))
    assert same.sum() == 20
    assert torch.equal(labels[i1] == labels[i2], same)  # genuine pairs share an identity, impostors never do
    assert (i1[same] != i2[same]).all()  # a genuine pair is two different photos
from metrics import rates, threshold_at_far
from pgd import ensemble, pgd


def test_jpeg_defense_forward_is_jpeg_and_backward_is_identity():
    x = F.interpolate(torch.rand(2, 3, 8, 8), size=32, mode="bilinear").requires_grad_(True)
    y = JpegDefense(lambda z: z, quality=50)(x)  # identity "model" exposes the JPEG output
    assert not torch.allclose(y, x, atol=1e-3)  # JPEG really changed the image
    assert torch.allclose(y * 255, (y * 255).round(), atol=1e-4)  # and quantised it to 8 bits
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))  # BPDA: gradient passes straight through


def test_ensemble_dot_product_is_mean_cosine_similarity():
    m1, m2 = (lambda x: F.normalize(x[:, :4], dim=1)), (lambda x: F.normalize(x[:, 4:], dim=1))
    x, y = torch.randn(2, 3, 8)
    e = ensemble([m1, m2])
    expected = ((m1(x) * m1(y)).sum(1) + (m2(x) * m2(y)).sum(1)) / 2
    assert torch.allclose((e(x) * e(y)).sum(1), expected)
    assert torch.allclose(ensemble([m1])(x), m1(x))


def test_threshold_at_far_accepts_at_most_far_of_impostors():
    sim = torch.tensor([0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.05, 0.15, 0.25])
    same = torch.tensor([True, True] + [False] * 10)
    r = rates(sim, same, threshold_at_far(sim, same, far=0.2))
    assert r["far"] == pytest.approx(0.2) and r["tar"] == 1.0
    assert rates(sim, same, threshold_at_far(sim, same, far=0.0))["far"] == 0.0


@pytest.mark.parametrize("sign", [-1, +1])
def test_pgd_stays_in_budget_and_moves_similarity_the_right_way(sign):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 14 * 14, 16))
    model = lambda x: F.normalize(net(x), dim=1)  # stand-in for the face model: unit-norm embeddings
    x, y = torch.rand(2, 4, 3, 16, 16)
    ref = model(y).detach()
    eps = 4 / 255

    adv = pgd(model, x, ref, eps, steps=10, sign=sign)

    assert (adv - x).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    clean_sim, adv_sim = (model(x) * ref).sum(1), (model(adv) * ref).sum(1)
    assert ((adv_sim - clean_sim) * sign > 0).all()


def test_pgd_per_pair_sign_moves_each_pair_its_own_way():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 14 * 14, 16))
    model = lambda x: F.normalize(net(x), dim=1)
    x, y = torch.rand(2, 4, 3, 16, 16)
    ref = model(y).detach()
    sign = torch.tensor([-1.0, 1.0, -1.0, 1.0]).view(-1, 1, 1, 1)

    adv = pgd(model, x, ref, 4 / 255, steps=10, sign=sign)

    delta = (model(adv) * ref).sum(1) - (model(x) * ref).sum(1)
    assert (delta * sign.flatten() > 0).all()
