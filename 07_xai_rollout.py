"""7-bosqich: XAI — Attention Rollout (so'rovdan mustaqil) va gradient-og'irlikli rollout (so'rovga bog'liq).
Kamida 5 ta (so'rov, tasvir) juftligi uchun vizualizatsiya. `--with_sam` bilan e'tibor energiyasining
ob'ekt niqobi ichidagi ulushi ham hisoblanadi.
Fayl `xai_pairs.json` bo'lsa: [{"query": "a red car", "image": "images/day/car_red/1.jpg"}, ...]"""
import argparse
import json
import math
import numpy as np
import pandas as pd
from PIL import Image
from common import DATA, OUT, center_crop, get_engine, image_embeddings, load_manifest, load_queries
from search_algos import ALGOS, Ctx
from xai import relevance_map, overlay_heat, energy_in_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_pairs", type=int, default=6)
    ap.add_argument("--with_sam", action="store_true")
    a = ap.parse_args()

    eng, mf, qs = get_engine("pytorch"), load_manifest(), load_queries()
    pf = DATA / "xai_pairs.json"
    if pf.exists():
        pairs = [(p["query"], str(DATA / p["image"])) for p in json.loads(pf.read_text())]
    else:
        ctx = Ctx(eng, "pytorch", image_embeddings("pytorch"))
        n = max(1, math.ceil(a.min_pairs / len(qs)))
        pairs = []
        for q in qs:
            s = ALGOS["2_prompt_ensemble"](ctx, q["text"])
            pairs += [(q["text"], mf["abs"][i]) for i in np.argsort(-s)[:n]]
    if len(pairs) < 5:
        print("[OGOHLANTIRISH] topshiriq kamida 5 ta juftlikni talab qiladi.")

    (OUT / "xai").mkdir(exist_ok=True)
    cols = 4 if a.with_sam else 3
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(pairs), cols, figsize=(3 * cols, 3.1 * len(pairs)))
    axes = np.atleast_2d(axes)
    rows = []
    for r, (q, p) in enumerate(pairs):
        img, h_roll = relevance_map(eng, p, mode="rollout")
        _, h_grad = relevance_map(eng, p, text=q, mode="grad")
        items = [(img, "Tasvir"), (overlay_heat(img, h_roll), "Attention rollout"),
                 (overlay_heat(img, h_grad), f"Grad-og'irlikli: '{q}'")]
        row = dict(query=q, image=p)
        if a.with_sam:
            from sam_segment import segment, overlay_mask
            simg, mask, _ = segment(p, q, eng)
            m224 = np.asarray(center_crop(Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB")))[..., 0] > 127
            items.append((overlay_mask(center_crop(simg), m224), "SAM niqobi"))
            row.update(rollout_in_mask=energy_in_mask(h_roll, m224), grad_in_mask=energy_in_mask(h_grad, m224),
                       mask_area=float(m224.mean()))
        rows.append(row)
        for c, (im, title) in enumerate(items):
            axes[r, c].imshow(im); axes[r, c].set_title(title, fontsize=8); axes[r, c].axis("off")
    plt.tight_layout(); fig.savefig(OUT / "xai" / "xai_all.png", dpi=130)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xai_summary.csv", index=False)
    if a.with_sam:
        print(df[["rollout_in_mask", "grad_in_mask", "mask_area"]].mean().round(3).to_string())
        print("(Agar *_in_mask > mask_area bo'lsa, e'tibor ob'ekt tomon siljigan.)")
    print("Saqlandi:", OUT / "xai" / "xai_all.png")


if __name__ == "__main__":
    main()