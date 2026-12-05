"""Face models and LFW pairs, all working on images in [0, 1] so attacks run in pixel space."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from sklearn.datasets import fetch_lfw_pairs, fetch_lfw_people, get_data_home
from torchvision.io import decode_jpeg, encode_jpeg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# shortcut: fixed 128x128 crop of the 250x250 LFW images instead of MTCNN / 5-point alignment;
# costs accuracy (more for ArcFace, trained on aligned faces), switch to alignment if a baseline is too weak.
CROP = (slice(68, 196), slice(61, 189))
ARCFACE_PATH = Path("models/w600k_r50.onnx")
ARCFACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
AT_PATH = Path("models/facenet-vggface2-at.pt")  # written by train_at.py


class FaceModel(torch.nn.Module):
    """FaceNet (InceptionResnetV1), differentiable. Input: (N, 3, H, W) in [0, 1]. Output: unit-norm 512-d embeddings."""

    def __init__(self, pretrained):
        super().__init__()
        self.net = InceptionResnetV1(pretrained=pretrained).eval()
        self.net.requires_grad_(False)

    def forward(self, x):
        x = F.interpolate(x, size=(160, 160), mode="bilinear", align_corners=False)
        return self.net((x * 255 - 127.5) / 128)  # facenet-pytorch's fixed_image_standardization


class ArcFaceONNX:
    """InsightFace ArcFace ResNet-50 (WebFace600K), run with onnxruntime: a black-box target, forward pass only."""

    def __init__(self):
        import onnxruntime as ort

        if not ARCFACE_PATH.exists():
            raise FileNotFoundError(f"{ARCFACE_PATH} missing: download {ARCFACE_URL} and extract w600k_r50.onnx into models/")
        # shortcut: CPU provider avoids matching onnxruntime-gpu to torch's CUDA; fine for ~2000 images per run
        self.sess = ort.InferenceSession(str(ARCFACE_PATH), providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, x):
        x = F.interpolate(x.float().cpu(), size=(112, 112), mode="bilinear", align_corners=False)
        out = self.sess.run(None, {self.input: ((x * 255 - 127.5) / 127.5).numpy()})[0]  # RGB, InsightFace normalisation
        return F.normalize(torch.from_numpy(out), dim=1)


class JpegDefense(torch.nn.Module):
    """A model that JPEG re-encodes every input first (input-transformation defense, Guo et al. 2018).

    Backward pass is the identity (BPDA, Athalye et al. 2018): JPEG has no useful gradient, so an attacker who
    knows the defense approximates it by x -> x. The forward pass, and so every decision, is the real JPEG.
    """

    def __init__(self, model, quality):
        super().__init__()
        self.model, self.quality = model, quality

    def forward(self, x):
        jpeg = torch.stack([
            decode_jpeg(encode_jpeg((xi.detach().cpu() * 255).round().to(torch.uint8), quality=self.quality))
            for xi in x
        ]).to(x.device, x.dtype) / 255
        return self.model(x + (jpeg - x).detach())  # value: jpeg; gradient w.r.t. x: identity


def mix_weights(a, b, t):
    """State dict t of the way from a to b (WiSE-FT, Wortsman et al. 2022): float tensors interpolated, exact at t = 0
    and 1; integer buffers (BatchNorm batch counters) taken from b."""
    return {k: torch.lerp(a[k], b[k], t) if a[k].is_floating_point() else b[k] for k in a}


def load_model(name):
    """'facenet-vggface2', 'facenet-casia', 'facenet-vggface2-at' (adversarially fine-tuned, see train_at.py),
    'facenet-vggface2-at<pct>' (weights pct % of the way from facenet-vggface2 to facenet-vggface2-at),
    'facenet-vggface2-at<tag>[<pct>]' (a variant written by train_at.py --tag <tag>, e.g. -atocc, -atocc75),
    all differentiable, or 'arcface-r50' (black-box target only).
    Suffix '-jpeg<q>' puts the model behind a JPEG defense of quality q, e.g. 'facenet-vggface2-jpeg75'."""
    name, _, quality = name.partition("-jpeg")
    if name == "arcface-r50":
        model = ArcFaceONNX()
    else:
        weights = {"facenet-vggface2": "vggface2", "facenet-casia": "casia-webface", "facenet-vggface2-at": "vggface2"}
        base, at, rest = name.partition("-at")
        tag = rest.rstrip("0123456789")
        pct = rest[len(tag):]
        if base + at not in weights or not tag.isalpha() and tag or not (pct == "" or 0 <= int(pct) <= 100):
            raise ValueError(f"unknown model {name!r}; choose from {[*weights, 'arcface-r50']}, '-at' optionally + "
                             "'<pct>' (0-100), optionally + '-jpeg<q>'")
        model = FaceModel(weights[base + at])
        if at:
            path = AT_PATH.with_stem(AT_PATH.stem + tag)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run python train_at.py" + (f" --tag {tag}" if tag else ""))
            at_weights = torch.load(path, map_location="cpu")
            model.net.load_state_dict(mix_weights(model.net.state_dict(), at_weights, int(pct) / 100) if pct else at_weights)
        model = model.to(DEVICE)
    return JpegDefense(model, int(quality)) if quality else model


def pair_names(subset):
    """Identity names in each LFW pair ('train' or 'test'), in the same order as load_pairs(subset)."""
    file = {"train": "pairsDevTrain.txt", "test": "pairsDevTest.txt"}[subset]
    rows = [line.split() for line in (Path(get_data_home()) / "lfw_home" / file).read_text().splitlines()]
    # lines: "name i j" (same person) or "name1 i name2 j"; sklearn writes names with spaces, the files with underscores
    return [{r[0].replace("_", " ")} if len(r) == 3 else {r[0].replace("_", " "), r[2].replace("_", " ")}
            for r in rows if len(r) > 2]


def load_people(exclude):
    """LFW images of people with >= 2 images, minus the names in `exclude`: (N, 3, 128, 128) in [0, 1] and identity ids."""
    d = fetch_lfw_people(min_faces_per_person=2, color=True, resize=1.0, slice_=CROP)
    keep = torch.tensor([d.target_names[t] not in exclude for t in d.target])
    images = torch.from_numpy(d.images).float().permute(0, 3, 1, 2)[keep]
    if images.max() > 1:  # sklearn versions differ on 0-255 vs 0-1
        images = images / 255
    return images, torch.from_numpy(d.target)[keep]


def sample_pairs(labels, n, gen):
    """n shuffled index pairs into labels, half same identity, half different, identities drawn uniformly
    (so the few people with hundreds of photos do not dominate). Returns (i1, i2, same)."""
    groups = [torch.nonzero(labels == u).flatten() for u in labels.unique()]
    pick = lambda k: torch.randint(k, (1,), generator=gen).item()
    i1, i2 = [], []
    for _ in range(n // 2):  # genuine: two different photos of one person
        g = groups[pick(len(groups))]
        a, b = torch.randperm(len(g), generator=gen)[:2]
        i1.append(g[a].item()), i2.append(g[b].item())
    for _ in range(n - n // 2):  # impostor: one photo each of two different people
        ga = pick(len(groups))
        gb = (ga + 1 + pick(len(groups) - 1)) % len(groups)
        i1.append(groups[ga][pick(len(groups[ga]))].item()), i2.append(groups[gb][pick(len(groups[gb]))].item())
    same = torch.arange(n) < n // 2
    order = torch.randperm(n, generator=gen)
    return torch.tensor(i1)[order], torch.tensor(i2)[order], same[order]


def at_calibration_split(n):
    """Every 5th LFW train pair: kept out of adversarial training and used only to calibrate -at models' thresholds."""
    return torch.arange(n) % 5 == 0


def threshold_for(name):
    path = Path(f"results/baseline_{name}.json")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python baseline.py --model {name}")
    return json.loads(path.read_text())["threshold"]


def load_pairs(subset):
    """LFW pairs for subset 'train' (2200) or 'test' (1000): images a, b as (N, 3, 128, 128) in [0, 1], and same-person flags."""
    d = fetch_lfw_pairs(subset=subset, color=True, resize=1.0, slice_=CROP)
    p = torch.from_numpy(d.pairs).float().permute(0, 1, 4, 2, 3)  # (N, 2, H, W, C) -> (N, 2, C, H, W)
    if p.max() > 1:  # sklearn versions differ on 0-255 vs 0-1
        p = p / 255
    return p[:, 0], p[:, 1], torch.from_numpy(d.target).bool()


@torch.no_grad()
def embed(model, x, batch=64):
    return torch.cat([model(x[i:i + batch].to(DEVICE)).cpu() for i in range(0, len(x), batch)])


def similarity(model, a, b):
    """Cosine similarity per pair (embeddings are unit-norm)."""
    return (embed(model, a) * embed(model, b)).sum(1)
