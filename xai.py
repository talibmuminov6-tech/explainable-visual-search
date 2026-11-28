"""XAI (7-bosqich): CLIP ViT uchun Attention Rollout va gradient-og'irlikli rollout.
- rollout : Abnar & Zuidema (2020) — so'rovdan mustaqil, modelning umumiy e'tibori.
- grad    : Chefer va boshq. (2021) — matn so'roviga bog'liq (o'xshashlik gradienti bilan)."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import open_rgb, center_crop


def relevance_map(eng, image, text: str | None = None, mode: str = "rollout"):
    """eng: TorchCLIP. Qaytaradi: (224x224 tasvir, [0,1] issiqlik xaritasi (224,224))."""
    img = center_crop(open_rgb(image))                      # xarita tasvirga aynan mos tushadi
    px = eng.proc(images=img, return_tensors="pt")["pixel_values"].to(eng.device)
    m = eng.model
    with torch.set_grad_enabled(mode == "grad"):
        out = m.vision_model(pixel_values=px, output_attentions=True)
        attns = out.attentions                              # L ta (1, H, T, T)
        grads = None
        if mode == "grad":
            feat = F.normalize(m.visual_projection(out.pooler_output), dim=-1)
            t = torch.tensor(eng.encode_texts([text]), device=eng.device)
            grads = torch.autograd.grad((feat * t).sum(), attns)
    T = attns[0].shape[-1]
    eye = torch.eye(T, device=attns[0].device)
    R = eye.clone()
    for i, a in enumerate(attns):
        a = a[0].detach()
        if mode == "grad":
            a = (a * grads[i][0]).clamp(min=0).mean(0)
            R = R + a @ R
        else:
            a = a.mean(0) + eye
            a = a / a.sum(-1, keepdim=True)
            R = a @ R
    g = int(round((T - 1) ** 0.5))
    cls = R[0, 1:].reshape(1, 1, g, g).float()
    heat = F.interpolate(cls, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return img, heat


def overlay_heat(img: Image.Image, heat: np.ndarray, alpha: float = 0.5) -> Image.Image:
    import matplotlib
    h = (matplotlib.colormaps["jet"](heat)[..., :3] * 255).astype(np.float32)
    return Image.fromarray((np.asarray(img).astype(np.float32) * (1 - alpha) + h * alpha).astype(np.uint8))


def energy_in_mask(heat: np.ndarray, mask224: np.ndarray) -> float:
    """E'tibor energiyasining ob'ekt niqobi ichidagi ulushi (pointing-game ga o'xshash miqdoriy ko'rsatkich)."""
    return float(heat[mask224].sum() / (heat.sum() + 1e-8))
