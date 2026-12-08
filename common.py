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
INSIGHTFACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/"
ONNX_MODELS = {"arcface-r50": ("w600k_r50.onnx", "buffalo_l.zip"),  # ResNet-50, WebFace600K
               "arcface-mbf": ("w600k_mbf.onnx", "buffalo_sc.zip"),  # MobileFaceNet, WebFace600K
               "arcface-r100": ("glintr100.onnx", "antelopev2.zip")}  # ResNet-100, Glint360K
VIT_PATH = Path("models/adaface_vit_base_webface4m.safetensors")
VIT_URL = ("https://huggingface.co/minchul/cvlface_adaface_vit_base_webface4m/resolve/"
           "c6fed2ff09ac0a29cccc72c09127ad7b4bd3fa9e/model.safetensors")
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
    """An InsightFace recognition model (ONNX_MODELS), run with onnxruntime: a black-box target, forward pass only."""

    def __init__(self, name):
        import onnxruntime as ort

        file, pack = ONNX_MODELS[name]
        path = Path("models") / file
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: download {INSIGHTFACE_URL}{pack} and extract {file} into models/")
        # shortcut: CPU provider avoids matching onnxruntime-gpu to torch's CUDA; fine for ~2000 images per run
        options = ort.SessionOptions()
        options.add_session_config_entry("session.set_denormal_as_zero", "1")  # same embeddings, 3x faster on glintr100
        self.sess = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, x):
        x = F.interpolate(x.float().cpu(), size=(112, 112), mode="bilinear", align_corners=False)
        out = self.sess.run(None, {self.input: ((x * 255 - 127.5) / 127.5).numpy()})[0]  # RGB, InsightFace normalisation
        return F.normalize(torch.from_numpy(out), dim=1)


class ViTBlock(torch.nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = torch.nn.LayerNorm(dim), torch.nn.LayerNorm(dim)
        self.attn = torch.nn.ModuleDict({"qkv": torch.nn.Linear(dim, 3 * dim, bias=False), "proj": torch.nn.Linear(dim, dim)})
        self.mlp = torch.nn.ModuleDict({"fc1": torch.nn.Linear(dim, mlp_ratio * dim), "fc2": torch.nn.Linear(mlp_ratio * dim, dim)})

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).reshape(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.attn["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))
        return x + self.mlp["fc2"](F.relu6(self.mlp["fc1"](self.norm2(x))))


class AdaFaceViT(torch.nn.Module):
    """AdaFace ViT-Base (CVLface, WebFace4M). Inference-only rewrite of the published network with the same parameter names,
    so its weights load strictly without running the repository's code. Used as a target only."""

    def __init__(self, dim=512, depth=24, heads=16, mlp_ratio=3, patch=8):
        super().__init__()
        tokens = (112 // patch) ** 2
        self.patch_embed = torch.nn.ModuleDict({"proj": torch.nn.Conv2d(3, dim, patch, patch)})
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, tokens, dim))
        self.blocks = torch.nn.ModuleList(ViTBlock(dim, heads, mlp_ratio) for _ in range(depth))
        self.norm = torch.nn.LayerNorm(dim)
        self.feature = torch.nn.Sequential(
            torch.nn.Linear(dim * tokens, dim, bias=False), torch.nn.BatchNorm1d(dim, eps=2e-5),
            torch.nn.Linear(dim, 512, bias=False), torch.nn.BatchNorm1d(512, eps=2e-5))
        self.eval().requires_grad_(False)

    def forward(self, x):
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        x = self.patch_embed["proj"](x * 2 - 1).flatten(2).transpose(1, 2) + self.pos_embed  # RGB, mean and std 0.5
        for block in self.blocks:
            x = block(x)
        return F.normalize(self.feature(self.norm(x).flatten(1)), dim=1)


def load_vit():
    from safetensors.torch import load_file

    if not VIT_PATH.exists():
        raise FileNotFoundError(f"{VIT_PATH} missing: download {VIT_URL} and save it under that name")
    model = AdaFaceViT()
    model.load_state_dict({k.removeprefix("model.net."): v for k, v in load_file(VIT_PATH).items()})  # strict
    return model.to(DEVICE)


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
    all differentiable, or a black-box target: 'arcface-r50', 'arcface-mbf', 'arcface-r100', 'adaface-vit'.
    Suffix '-jpeg<q>' puts the model behind a JPEG defense of quality q, e.g. 'facenet-vggface2-jpeg75'."""
    name, _, quality = name.partition("-jpeg")
    if name in ONNX_MODELS:
        model = ArcFaceONNX(name)
    elif name == "adaface-vit":
        model = load_vit()
    else:
        weights = {"facenet-vggface2": "vggface2", "facenet-casia": "casia-webface", "facenet-vggface2-at": "vggface2"}
        base, at, rest = name.partition("-at")
        tag = rest.rstrip("0123456789")
        pct = rest[len(tag):]
        if base + at not in weights or not tag.isalpha() and tag or not (pct == "" or 0 <= int(pct) <= 100):
            raise ValueError(f"unknown model {name!r}; choose from {[*weights, *ONNX_MODELS, 'adaface-vit']}, '-at' optionally + "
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
