"""Step 5: adversarial fine-tuning of facenet-vggface2 (Madry et al., 2017).

Training data: every LFW photo of a person with >= 2 photos, except the people in the LFW test pairs and in the
held-out calibration pairs (every 5th train pair), so thresholds and evaluation only ever see unseen people.
Each epoch draws fresh pairs (half same person, half different). For each pair PGD finds the worst-case probe
(dodging for genuine pairs, impersonation for impostors); the model learns to decide both the clean and the attacked
pair correctly, while an anchor term keeps its embeddings close to the original model's.
"""
import argparse

import torch
import torch.nn.functional as F

from common import AT_PATH, DEVICE, at_calibration_split, load_model, load_people, pair_names, sample_pairs
from pgd import glasses_mask, pgd

parser = argparse.ArgumentParser()
parser.add_argument("--eps", type=float, default=8, help="training L-inf budget, in 1/255 units")
parser.add_argument("--steps", type=int, default=5, help="PGD steps while training (evaluation uses more)")
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--anchor", type=float, default=1, help="weight of the stay-close-to-the-original-model term")
parser.add_argument("--pairs", type=int, default=4000, help="fresh training pairs per epoch")
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--occlude", type=float, default=0, help="probability of a random-colour eyeglass frame on each probe")
parser.add_argument("--seed", type=int, default=0, help="seed of the training pairs, flips, PGD starts and frames")
parser.add_argument("--tag", default="", help="save as models/facenet-vggface2-at<tag>.pt (load as facenet-vggface2-at<tag>)")
args = parser.parse_args()

model = load_model("facenet-vggface2")
model.net.requires_grad_(True)  # stays in eval mode: BatchNorm statistics frozen, no dropout
teacher = load_model("facenet-vggface2")  # frozen original, the anchor
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
train_names = pair_names("train")
calibration = at_calibration_split(len(train_names))
excluded = set().union(*pair_names("test"), *(n for n, c in zip(train_names, calibration) if c))
images, labels = load_people(exclude=excluded)
print(f"training on {len(images)} photos of {labels.unique().numel()} people ({len(excluded)} test/calibration people excluded)", flush=True)
torch.manual_seed(args.seed)
gen = torch.Generator().manual_seed(args.seed)
frame = glasses_mask().to(DEVICE)


def decision_logit(e1, e2):
    return 10 * ((e1 * e2).sum(1) - 0.4)  # accept/reject as a logit centred near the original 1 %-FAR threshold (0.41)


for epoch in range(args.epochs):
    i1, i2, same = sample_pairs(labels, args.pairs, gen)
    total, correct_adv = 0.0, 0
    for i in range(0, args.pairs, args.batch):
        j = slice(i, i + args.batch)
        x, y, s = images[i1[j]].to(DEVICE), images[i2[j]].to(DEVICE), same[j].float().to(DEVICE)
        flip = torch.rand(len(s), device=DEVICE) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)  # horizontal-flip augmentation
        if args.occlude:  # a solid random-colour frame, shifted up to +-6 px so no single frame position is learned
            m = torch.roll(frame, tuple(torch.randint(-6, 7, (2,)).tolist()), dims=(2, 3))
            on = (torch.rand(len(s), 1, 1, 1, device=DEVICE) < args.occlude) * m
            x = x * (1 - on) + on * torch.rand(len(s), 3, 1, 1, device=DEVICE)

        ex, ey = model(x), model(y)
        with torch.no_grad():
            tx, ty = teacher(x), teacher(y)
        sign = (1 - 2 * s).view(-1, 1, 1, 1)  # genuine pair -> push apart (-1), impostor -> pull together (+1)
        x_adv = pgd(model, x, ey.detach(), args.eps / 255, args.steps, sign)

        adv_logits = decision_logit(model(x_adv), ey)
        anchor = 2 - (ex * tx).sum(1).mean() - (ey * ty).sum(1).mean()  # mean cosine distance to the original embeddings
        loss = (F.binary_cross_entropy_with_logits(decision_logit(ex, ey), s)
                + F.binary_cross_entropy_with_logits(adv_logits, s)
                + args.anchor * anchor)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(s)
        correct_adv += ((adv_logits > 0).float() == s).sum().item()
    print(f"epoch {epoch + 1}/{args.epochs}: loss {total / args.pairs:.3f} | train accuracy under PGD-{args.steps} {correct_adv / args.pairs:.1%}", flush=True)

path = AT_PATH.with_stem(AT_PATH.stem + args.tag)
path.parent.mkdir(exist_ok=True)
torch.save(model.net.state_dict(), path)
print(f"saved {path}")
