"""Umumiy modul: sozlamalar, ma'lumotlar, CLIP dvigatellari (PyTorch / ONNX), metrikalar."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

# ----------------------------------------------------------------- sozlamalar
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
IMG_DIR = DATA / "images"            # dataset/images/<condition>/<label>/*.jpg
OUT = ROOT / "outputs"
ONNX_DIR = OUT / "onnx"
for _d in (OUT, ONNX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CLIP_NAME = "openai/clip-vit-base-patch16"
SAM_NAME = "facebook/sam-vit-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VARIANTS = ["pytorch", "fp32", "fp16", "int8"]

TEMPLATES = [
    "a photo of {}.", "a picture of {}.", "an image containing {}.",
    "a close-up photo of {}.", "a photo of {} in the scene.",
]

# CLIP inglizcha ishlaydi; GUI uchun kichik o'zbekcha-inglizcha lug'at (demo uchun)
UZ_EN = {
    "qizil": "red", "sariq": "yellow", "yashil": "green", "ko'k": "blue", "oq": "white",
    "qora": "black", "avtomobil": "car", "mashina": "car", "taksi": "taxi", "avtobus": "bus",
    "it": "dog", "mushuk": "cat", "odam": "person", "bino": "building", "daraxt": "tree",
    "gul": "flower", "velosiped": "bicycle", "samolyot": "airplane", "qush": "bird",
    "rangdagi": "", "va": "and",
}


def uz2en(text: str) -> str:
    """So'zma-so'z tarjima (lug'atda bo'lmagan so'zlar o'zgarishsiz qoladi)."""
    words = [UZ_EN.get(w.lower(), w) for w in text.replace("‘", "'").replace("’", "'").split()]
    words = [w for w in words if w]
    out = " ".join(words)
    return out if out != text else text


# ------------------------------------------------------------ ma'lumotlar
def load_manifest() -> pd.DataFrame:
    df = pd.read_csv(DATA / "manifest.csv")
    df["abs"] = df["path"].map(lambda p: str(DATA / p))
    return df


def load_queries() -> list[dict]:
    return json.loads((DATA / "queries.json").read_text(encoding="utf-8"))


def relevant_mask(mf: pd.DataFrame, q: dict) -> np.ndarray:
    return (mf["label"] == q["label"]).values.astype(bool)


def open_rgb(x) -> Image.Image:
    return x.convert("RGB") if isinstance(x, Image.Image) else Image.open(x).convert("RGB")


def center_crop(img: Image.Image, size: int = 224) -> Image.Image:
    """CLIP protsessori bilan bir xil: qisqa tomonni `size` ga keltirib, markazdan kesish."""
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    return img.crop((l, t, l + size, t + size))


def crop_views(img: Image.Image) -> list[Image.Image]:
    """Lokal-global qidiruv uchun 5 ta qism: 4 burchak + markaz."""
    w, h = img.size
    boxes = [(0, 0, .6, .6), (.4, 0, 1, .6), (0, .4, .6, 1), (.4, .4, 1, 1), (.2, .2, .8, .8)]
    return [img.crop((int(a * w), int(b * h), int(c * w), int(d * h))) for a, b, c, d in boxes]


def save_grid(paths, titles, out_path, ncols=4, size=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(paths)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.05))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, p, t in zip(np.atleast_1d(axes).ravel(), paths, titles):
        ax.imshow(open_rgb(p))
        ax.set_title(t, fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------- dvigatellar
def _as_tensor(x):
    return x if torch.is_tensor(x) else x.pooler_output


def _norm(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


class TorchCLIP:
    """HuggingFace CLIP (PyTorch). `attn_implementation='eager'` — attention xaritasi uchun."""
    name = "pytorch"

    def __init__(self, device: str = DEVICE):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_NAME, attn_implementation="eager").to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    @torch.no_grad()
    def encode_images(self, items, bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(items), bs):
            imgs = [open_rgb(x) for x in items[i:i + bs]]
            px = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
            f = _as_tensor(self.model.get_image_features(pixel_values=px))
            out.append(F.normalize(f, dim=-1).float().cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def encode_texts(self, texts, bs: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            inp = self.proc(text=list(texts[i:i + bs]), return_tensors="pt", padding=True,
                            truncation=True, max_length=77).to(self.device)
            f = _as_tensor(self.model.get_text_features(**inp))
            out.append(F.normalize(f, dim=-1).float().cpu().numpy())
        return np.concatenate(out)


class OnnxCLIP:
    """ONNX Runtime orqali CLIP (variant: fp32 | fp16 | int8)."""

    def __init__(self, variant: str, providers=None, threads: int = 0):
        import onnxruntime as ort
        from transformers import CLIPProcessor
        self.name = variant
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        providers = providers or ["CPUExecutionProvider"]
        self.img = ort.InferenceSession(str(ONNX_DIR / f"image_{variant}.onnx"), so, providers=providers)
        self.txt = ort.InferenceSession(str(ONNX_DIR / f"text_{variant}.onnx"), so, providers=providers)
        self.proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    def encode_images(self, items, bs: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(items), bs):
            imgs = [open_rgb(x) for x in items[i:i + bs]]
            px = self.proc(images=imgs, return_tensors="np")["pixel_values"].astype(np.float32)
            out.append(self.img.run(None, {"pixel_values": px})[0])
        return _norm(np.concatenate(out).astype(np.float32))

    def encode_texts(self, texts, bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            tok = self.proc.tokenizer(list(texts[i:i + bs]), padding="max_length", max_length=77,
                                      truncation=True, return_tensors="np")
            feeds = {"input_ids": tok["input_ids"].astype(np.int64),
                     "attention_mask": tok["attention_mask"].astype(np.int64)}
            out.append(self.txt.run(None, feeds)[0])
        return _norm(np.concatenate(out).astype(np.float32))


_ENGINES: dict = {}


def get_engine(variant: str = "pytorch"):
    if variant not in _ENGINES:
        _ENGINES[variant] = TorchCLIP() if variant == "pytorch" else OnnxCLIP(variant)
    return _ENGINES[variant]


def image_embeddings(variant: str = "pytorch", crops: bool = False) -> np.ndarray:
    """Barcha tasvirlar embeddinglari (diskda keshlanadi). crops=True -> (N, 5, D)."""
    mf = load_manifest()
    f = OUT / f"emb_{variant}{'_crops' if crops else ''}.npy"
    if f.exists():
        arr = np.load(f)
        if len(arr) == len(mf):
            return arr
    eng = get_engine(variant)
    if not crops:
        arr = eng.encode_images(list(mf["abs"]))
    else:
        arr = np.stack([eng.encode_images(crop_views(open_rgb(p))) for p in mf["abs"]])
    np.save(f, arr)
    return arr


# ----------------------------------------------------------------- metrikalar
def average_precision(scores, rel) -> float:
    r = rel[np.argsort(-scores)]
    if r.sum() == 0:
        return 0.0
    prec = np.cumsum(r) / (np.arange(len(r)) + 1)
    return float((prec * r).sum() / r.sum())


def retrieval_metrics(scores, rel, k: int = 5) -> dict:
    order = np.argsort(-scores)
    r = rel[order]
    first = np.where(r)[0]
    return {
        f"P@{k}": float(r[:k].mean()),
        f"R@{k}": float(r[:k].sum() / max(rel.sum(), 1)),
        "AP": average_precision(scores, rel),
        "MRR": float(1 / (first[0] + 1)) if len(first) else 0.0,
    }
