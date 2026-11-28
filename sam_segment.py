"""SAM bilan avtomatik segmentatsiya (3-bosqich).
Usul: SAM barcha nomzod niqoblarni yaratadi -> har bir niqoblangan bo'lak CLIP bilan
so'rovga solishtiriladi -> eng mos niqob tanlanadi (so'rovga yo'naltirilgan segmentatsiya)."""
from __future__ import annotations
import numpy as np
from PIL import Image
from common import SAM_NAME, DEVICE, open_rgb

_gen = None


def get_generator():
    global _gen
    if _gen is None:
        from transformers import pipeline
        _gen = pipeline("mask-generation", model=SAM_NAME, device=0 if DEVICE == "cuda" else -1)
    return _gen


def segment(image, query: str, eng, points_per_crop: int = 16, max_cand: int = 40,
            min_area: float = 0.01, max_area: float = 0.90, max_side: int = 768):
    """Qaytaradi: (kichraytirilgan tasvir, bool niqob (H,W), CLIP bali)."""
    image = open_rgb(image)
    image.thumbnail((max_side, max_side))                  # CPU da tezlik uchun
    out = get_generator()(image, points_per_batch=64, points_per_crop=points_per_crop)
    masks = [np.asarray(m).astype(bool) for m in out["masks"]]
    scores = np.asarray(out["scores"], dtype=float)
    idx = [i for i in np.argsort(-scores) if min_area < masks[i].mean() < max_area][:max_cand]
    if not idx:
        idx = list(np.argsort(-scores))[:max_cand]
    arr = np.asarray(image)
    crops = []
    for i in idx:
        m = masks[i]
        ys, xs = np.where(m)
        c = np.where(m[..., None], arr, 127).astype(np.uint8)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        crops.append(Image.fromarray(c))
    emb = eng.encode_images(crops)
    t = eng.encode_texts([query])[0]
    sim = emb @ t
    b = int(np.argmax(sim))
    return image, masks[idx[b]], float(sim[b])


def overlay_mask(image: Image.Image, mask: np.ndarray, color=(255, 40, 40), alpha=0.45) -> Image.Image:
    """Niqobni yarim shaffof rang va kontur bilan chizish."""
    from scipy.ndimage import binary_erosion
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    col = np.array(color, dtype=np.float32)
    arr[mask] = arr[mask] * (1 - alpha) + col * alpha
    edge = mask & ~binary_erosion(mask, iterations=2)
    arr[edge] = (0, 255, 0)
    return Image.fromarray(arr.astype(np.uint8))


def cutout(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rgba = np.dstack([np.asarray(image.convert("RGB")), (mask * 255).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def iou_dice(a: np.ndarray, b: np.ndarray):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / max(union, 1)), float(2 * inter / max(a.sum() + b.sum(), 1))
