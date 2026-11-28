"""4-bosqich: oltita qidiruv algoritmini taqqoslash (P@k, R@k, mAP, MRR)."""
import argparse
import time
import numpy as np
import pandas as pd
from common import OUT, get_engine, image_embeddings, load_manifest, load_queries, relevant_mask, retrieval_metrics
from search_algos import ALGOS, Ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--variant", default="pytorch")
    a = ap.parse_args()

    eng, mf, qs = get_engine(a.variant), load_manifest(), load_queries()
    ctx = Ctx(eng, a.variant, image_embeddings(a.variant))
    rows = []
    for name, fn in ALGOS.items():
        for q in qs:
            rel = relevant_mask(mf, q)
            t0 = time.perf_counter()
            s = fn(ctx, q["text"])
            ms = (time.perf_counter() - t0) * 1000
            rows.append(dict(algo=name, query=q["id"], ms=ms, **retrieval_metrics(s, rel, a.k)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "algorithms_per_query.csv", index=False)
    summ = df.groupby("algo").mean(numeric_only=True).rename(columns={"AP": "mAP", "ms": "ms/so'rov"}).round(4)
    summ.to_csv(OUT / "algorithms.csv")
    print(summ.to_string())
    print("\nEng yaxshi (mAP):", summ["mAP"].idxmax())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = summ[[f"P@{a.k}", "mAP", "MRR"]].plot.bar(figsize=(8, 4), rot=20)
    ax.set_title("Qidiruv algoritmlari taqqosi"); ax.set_ylim(0, 1.05)
    plt.tight_layout(); plt.savefig(OUT / "algorithms.png", dpi=150)


if __name__ == "__main__":
    main()
