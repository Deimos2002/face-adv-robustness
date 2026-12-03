"""Face models and LFW pairs, all working on images in [0, 1] so attacks run in pixel space."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from sklearn.datasets import fetch_lfw_pairs
from torchvision.io import decode_jpeg, encode_jpeg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# shortcut: fixed 128x128 crop of the 250x250 LFW images instead of MTCNN / 5-point alignment;
# costs accuracy (more for ArcFace, trained on aligned faces), switch to alignment if a baseline is too weak.
CROP = (slice(68, 196), slice(61, 189))
ARCFACE_PATH = Path("models/w600k_r50.onnx")
ARCFACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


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


def load_model(name):
    """'facenet-vggface2', 'facenet-casia' (differentiable) or 'arcface-r50' (black-box target only).
    Suffix '-jpeg<q>' puts the model behind a JPEG defense of quality q, e.g. 'facenet-vggface2-jpeg75'."""
    name, _, quality = name.partition("-jpeg")
    if name == "arcface-r50":
        model = ArcFaceONNX()
    else:
        weights = {"facenet-vggface2": "vggface2", "facenet-casia": "casia-webface"}
        if name not in weights:
            raise ValueError(f"unknown model {name!r}; choose from {[*weights, 'arcface-r50']}, optionally + '-jpeg<q>'")
        model = FaceModel(weights[name]).to(DEVICE)
    return JpegDefense(model, int(quality)) if quality else model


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
