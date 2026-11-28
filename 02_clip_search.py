"""2-bosqich: CLIP zero-shot matnli qidiruv.
Misol: python 02_clip_search.py --query "a yellow taxi" --k 8"""
import argparse
import time
import numpy as np
from common import OUT, get_engine, image_embeddings, load_manifest, save_grid, uz2en
from search_algos import ALGOS, Ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--algo", default="2_prompt_ensemble", choices=list(ALGOS))
    ap.add_argument("--variant", default="pytorch", choices=["pytorch", "fp32", "fp16", "int8"])
    a = ap.parse_args()

    q = uz2en(a.query)
    eng = get_engine(a.variant)
    mf = load_manifest()
    img = image_embeddings(a.variant)                     # birinchi marta hisoblanadi, keyin keshdan
    t0 = time.perf_counter()
    s = ALGOS[a.algo](Ctx(eng, a.variant, img), q)
    dt = (time.perf_counter() - t0) * 1000
    top = np.argsort(-s)[:a.k]
    print(f"So'rov: '{q}' | {len(mf)} ta tasvir | qidiruv vaqti: {dt:.1f} ms")
    for r, i in enumerate(top, 1):
        print(f"{r:2d}. ball={s[i]:.4f}  {mf.path[i]}  [{mf.label[i]}, {mf.condition[i]}]")
    out = OUT / f"search_{q.replace(' ', '_')}.png"
    save_grid([mf["abs"][i] for i in top], [f"#{r} {s[i]:.3f} {mf.label[i]}" for r, i in enumerate(top, 1)], out)
    print("Saqlandi:", out)


if __name__ == "__main__":
    main()