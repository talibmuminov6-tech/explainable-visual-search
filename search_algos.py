"""Oltita qidiruv algoritmi (4-bosqich) va semantik filtr (5-bosqich).
Har bir algoritm: (ctx, query) -> (N,) ball vektori (katta = mosroq)."""
from __future__ import annotations
from dataclasses import dataclass
import json
import numpy as np
from common import TEMPLATES, OUT, _norm, image_embeddings


@dataclass
class Ctx:
    eng: object          # TorchCLIP yoki OnnxCLIP
    variant: str
    img: np.ndarray      # (N, D) normallashgan tasvir embeddinglari


NEGATIVES = ["a photo of something else", "a blurry photo", "background",
             "an object", "a photo of a scene"]


def _t(ctx, q):
    return ctx.eng.encode_texts([q])[0]


def a1_raw(ctx, q):
    """1) Oddiy kosinus o'xshashlik (baseline)."""
    return ctx.img @ _t(ctx, q)


def a2_prompt_ensemble(ctx, q):
    """2) Prompt ansambli: bir nechta shablon embeddinglarining o'rtachasi."""
    T = ctx.eng.encode_texts([tp.format(q) for tp in TEMPLATES])
    return ctx.img @ _norm(T.mean(0))


def a3_neg_softmax(ctx, q):
    """3) Manfiy promptlarga nisbatan softmax (kontrastiv normallashtirish)."""
    T = ctx.eng.encode_texts([q] + NEGATIVES)
    logits = 100.0 * ctx.img @ T.T
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return (p / p.sum(1, keepdims=True))[:, 0]


def a4_centered(ctx, q):
    """4) Markazlashtirish: to'plam o'rtachasini ayirish (hubness va modallik tafovutini kamaytiradi)."""
    X = _norm(ctx.img - ctx.img.mean(0))
    return X @ _t(ctx, q)


def a5_rocchio(ctx, q, m: int = 5, beta: float = 1.0):
    """5) Pseudo-relevance feedback (Rocchio): top-m natijalar bilan so'rovni boyitish."""
    t = _t(ctx, q)
    top = np.argsort(-(ctx.img @ t))[:m]
    return ctx.img @ _norm(t + beta * ctx.img[top].mean(0))


def a6_multicrop(ctx, q):
    """6) Lokal-global: butun tasvir va 5 ta qism ballarining aralashmasi."""
    crops = image_embeddings(ctx.variant, crops=True)      # (N, 5, D)
    t = _t(ctx, q)
    return 0.5 * (ctx.img @ t) + 0.5 * (crops @ t).max(1)


ALGOS = {
    "1_raw": a1_raw, "2_prompt_ensemble": a2_prompt_ensemble, "3_neg_softmax": a3_neg_softmax,
    "4_centered": a4_centered, "5_rocchio": a5_rocchio, "6_multicrop": a6_multicrop,
}


# ------------------------------------------------------------ semantik filtr
def apply_filter(s_cos, p_neg, tau, p_min, delta):
    """Tasvir o'tadi, agar: kosinus >= tau, manfiylarga nisbatan ehtimol >= p_min
    va ball eng yuqori balldan `delta` dan ko'p tushmagan bo'lsa."""
    return (s_cos >= tau) & (p_neg >= p_min) & (s_cos >= s_cos.max() - delta)


def load_filter_params():
    f = OUT / "filter_params.json"
    return json.loads(f.read_text()) if f.exists() else {"tau": 0.2, "p_min": 0.0, "delta": 0.08}
