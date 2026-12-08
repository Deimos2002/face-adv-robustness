import numpy as np
import pytest
import torch
import torch.nn.functional as F

from common import VIT_PATH, AdaFaceViT, JpegDefense, load_vit, mix_weights, sample_pairs
from metrics import holm, mcnemar_p, rates, threshold_at_far, threshold_at_tar, wilson
from pgd import diverse, ensemble, glasses_mask, pgd, square
from unseen import paired


def test_sample_pairs_gives_half_genuine_half_impostor():
    labels = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3])
    i1, i2, same = sample_pairs(labels, 40, torch.Generator().manual_seed(0))
    assert same.sum() == 20
    assert torch.equal(labels[i1] == labels[i2], same)  # genuine pairs share an identity, impostors never do
    assert (i1[same] != i2[same]).all()  # a genuine pair is two different photos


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


def test_threshold_at_tar_accepts_exactly_the_requested_share_of_genuine_pairs():
    sim = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.95, 0.85])
    same = torch.tensor([True] * 10 + [False] * 2)
    for tar in (0.1, 0.5, 0.7, 1.0):  # 0.7 * 10 = 7.000000000000001 in floating point: must still give 7 pairs
        assert rates(sim, same, threshold_at_tar(sim, same, tar))["tar"] == pytest.approx(tar)


def test_wilson_interval_matches_hand_computed_values():
    assert wilson(0, 200) == pytest.approx((0.0, 0.01885), abs=1e-5)  # upper bound z^2 / (n + z^2)
    assert wilson(100, 200) == pytest.approx((0.43136, 0.56864), abs=1e-5)
    lo, hi = wilson(200, 200)
    assert hi == 1.0 and lo == pytest.approx(1 - 0.01885, abs=1e-5)  # symmetric to 0 / 200


def test_mcnemar_exact_p_value():
    assert mcnemar_p(0, 10) == pytest.approx(2 * 0.5 ** 10)  # all 10 discordant pairs go one way
    assert mcnemar_p(5, 5) == 1.0 and mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 9) == pytest.approx(mcnemar_p(9, 3))
    assert mcnemar_p(np.int64(0), np.int64(100)) == pytest.approx(2 * 0.5 ** 100)  # no int64 overflow


def test_diverse_keeps_shape_and_is_identity_when_off():
    x = torch.rand(4, 3, 20, 20)
    assert diverse(x, 0.0) is x
    torch.manual_seed(0)
    y = diverse(x, 1.0)
    assert y.shape == x.shape and not torch.equal(y, x)


def test_pgd_without_new_options_draws_the_same_random_numbers():
    """momentum=0 and diversity=0 must reproduce plain PGD bit for bit, so earlier result CSVs stay valid."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 14 * 14, 16))
    model = lambda x: F.normalize(net(x), dim=1)
    x, y = torch.rand(2, 4, 3, 16, 16)
    ref = model(y).detach()
    torch.manual_seed(1)
    plain = pgd(model, x, ref, 4 / 255, steps=5, sign=1)
    torch.manual_seed(1)
    off = pgd(model, x, ref, 4 / 255, steps=5, sign=1, momentum=0.0, diversity=0.0)
    assert torch.equal(plain, off)


@pytest.mark.parametrize("momentum,diversity", [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.5)])
@pytest.mark.parametrize("sign", [-1, +1])
def test_pgd_stays_in_budget_and_moves_similarity_the_right_way(sign, momentum, diversity):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 14 * 14, 16))
    model = lambda x: F.normalize(net(x), dim=1)  # stand-in for the face model: unit-norm embeddings
    x, y = torch.rand(2, 4, 3, 16, 16)
    ref = model(y).detach()
    eps = 4 / 255

    adv = pgd(model, x, ref, eps, steps=10, sign=sign, momentum=momentum, diversity=diversity)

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


def test_mix_weights_interpolates_floats_and_is_exact_at_the_ends():
    a = {"w": torch.randn(5), "n": torch.tensor(3)}
    b = {"w": torch.randn(5), "n": torch.tensor(7)}
    assert torch.equal(mix_weights(a, b, 0.0)["w"], a["w"]) and torch.equal(mix_weights(a, b, 1.0)["w"], b["w"])
    assert torch.allclose(mix_weights(a, b, 0.25)["w"], 0.75 * a["w"] + 0.25 * b["w"])
    assert mix_weights(a, b, 0.25)["n"] == 7


@pytest.mark.parametrize("sign", [-1, +1])
def test_square_stays_in_budget_and_moves_similarity_the_right_way(sign):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 14 * 14, 16))
    model = lambda x: F.normalize(net(x), dim=1)
    x, y = torch.rand(2, 4, 3, 16, 16)
    ref = model(y).detach()
    eps = 4 / 255

    adv = square(model, x, ref, eps, queries=200, sign=sign)

    assert (adv - x).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    clean_sim, adv_sim = (model(x) * ref).sum(1), (model(adv) * ref).sum(1)
    assert ((adv_sim - clean_sim) * sign > 0).all()


def test_masked_pgd_changes_only_the_mask():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 30 * 30, 16))
    model = lambda x: F.normalize(net(x), dim=1)
    x, y = torch.rand(2, 4, 3, 32, 32)
    mask = glasses_mask(32, 32)
    assert 0 < mask.mean() < 0.2

    adv = pgd(model, x, model(y).detach(), 1.0, steps=10, sign=+1, mask=mask)

    assert ((adv - x) * (1 - mask)).abs().max() == 0
    assert ((adv - x) * mask).abs().max() > 0.1


def test_vit_outputs_unit_norm_embeddings_that_depend_on_the_image():
    out = AdaFaceViT(dim=32, depth=2, heads=4)(torch.rand(3, 3, 128, 128))
    assert out.shape == (3, 512) and torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)
    assert not torch.allclose(out[0], out[1])


@pytest.mark.skipif(not VIT_PATH.exists(), reason="ViT weights not downloaded")
def test_vit_weights_load_strictly():
    load_vit()  # raises on any missing, extra or misshapen weight


def test_holm_matches_hand_computed_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])  # 3 * 0.01; 2 * 0.03; max(0.06, 1 * 0.04)
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_paired_counts_gain_and_direction():
    old, new = dict.fromkeys(range(100), 0), {i: int(i < 20) for i in range(100)}
    r = paired(old, new)
    assert (r["old_only"], r["new_only"], r["gain"]) == (0, 20, 0.2) and 0 < r["gain_lo"] < 0.2 < r["gain_hi"]
    assert paired(new, old)["gain"] == -0.2
    with pytest.raises(AssertionError):
        paired(old, {0: 1})
