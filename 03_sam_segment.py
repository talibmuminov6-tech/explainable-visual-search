"""3-bosqich: qidiruv natijasidagi ob'ektni SAM bilan segmentatsiyalash.
Misol: python 03_sam_segment.py --query "a yellow taxi" --topn 3"""
import argparse
import time
import numpy as np
from PIL import Image
from common import OUT, get_engine, image_embeddings, load_manifest, uz2en
from search_algos import ALGOS, Ctx
from sam_segment import segment, overlay_mask, cutout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--image", default=None, help="berilmasa, qidiruvning top-N natijalari olinadi")
    ap.add_argument("--topn", type=int, default=3)
    a = ap.parse_args()

    q = uz2en(a.query)
    eng = get_engine("pytorch")
    if a.image:
        paths = [a.image]
    else:
        mf = load_manifest()
        s = ALGOS["2_prompt_ensemble"](Ctx(eng, "pytorch", image_embeddings("pytorch")), q)
        paths = [mf["abs"][i] for i in np.argsort(-s)[:a.topn]]
    for n, p in enumerate(paths, 1):
        t0 = time.perf_counter()
        img, mask, sc = segment(p, q, eng)
        dt = time.perf_counter() - t0
        stem = f"seg_{q.replace(' ', '_')}_{n}"
        overlay_mask(img, mask).save(OUT / f"{stem}_overlay.png")
        cutout(img, mask).save(OUT / f"{stem}_cutout.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(OUT / f"{stem}_mask.png")
        print(f"{p}: niqob maydoni {mask.mean() * 100:.1f}% | CLIP bali {sc:.3f} | {dt:.1f} s")


if __name__ == "__main__":
    main()