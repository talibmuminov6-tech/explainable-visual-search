"""5-bosqich: semantik filtr parametrlarini (tau, p_min, delta) tekshirish.
Filtr: kosinus >= tau  VA  manfiylarga nisbatan ehtimol >= p_min  VA  ball >= max - delta.
Maqsad: o'rtacha F1 ni maksimal qiluvchi parametrlarni topish."""
import itertools
import json
import numpy as np
import pandas as pd
from common import OUT, get_engine, image_embeddings, load_manifest, load_queries, relevant_mask
from search_algos import Ctx, a2_prompt_ensemble, a3_neg_softmax, apply_filter


def prf(sel, rel):
    tp = (sel & rel).sum()
    p = tp / sel.sum() if sel.sum() else 0.0
    r = tp / rel.sum() if rel.sum() else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    eng, mf, qs = get_engine("pytorch"), load_manifest(), load_queries()
    ctx = Ctx(eng, "pytorch", image_embeddings("pytorch"))
    data = [(a2_prompt_ensemble(ctx, q["text"]), a3_neg_softmax(ctx, q["text"]), relevant_mask(mf, q)) for q in qs]
    allc = np.concatenate([d[0] for d in data])
    taus = np.round(np.arange(np.percentile(allc, 5), np.percentile(allc, 99), 0.01), 3)
    p_mins = [0.0, 0.3, 0.5, 0.7, 0.9]
    deltas = [0.02, 0.04, 0.06, 0.10, 1.0]            # 1.0 = delta sharti o'chirilgan

    rows = []
    for tau, pm, dl in itertools.product(taus, p_mins, deltas):
        res = [prf(apply_filter(s, p, tau, pm, dl), rel) for s, p, rel in data]
        P, R, F1 = np.mean(res, axis=0)
        rows.append(dict(tau=tau, p_min=pm, delta=dl, precision=P, recall=R, f1=F1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "filter_grid.csv", index=False)
    best = df.loc[df.f1.idxmax()]
    print("Eng yaxshi parametrlar:\n", best.round(4).to_string())
    (OUT / "filter_params.json").write_text(json.dumps(
        {"tau": float(best.tau), "p_min": float(best.p_min), "delta": float(best.delta)}))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = df[df.delta == best.delta].pivot(index="p_min", columns="tau", values="f1")
    fig, ax = plt.subplots(figsize=(9, 3.5))
    im = ax.imshow(sub.values, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(sub.columns))[::2]); ax.set_xticklabels(sub.columns[::2], rotation=45)
    ax.set_yticks(range(len(sub.index))); ax.set_yticklabels(sub.index)
    ax.set_xlabel("tau (kosinus chegarasi)"); ax.set_ylabel("p_min")
    ax.set_title(f"O'rtacha F1 (delta={best.delta})"); fig.colorbar(im)
    plt.tight_layout(); plt.savefig(OUT / "filter_heatmap.png", dpi=150)

    # bitta so'rov uchun precision-recall egri chizig'i (tau bo'yicha)
    pr = df[(df.p_min == best.p_min) & (df.delta == 1.0)].sort_values("tau")
    pr.to_csv(OUT / "filter_pr_curve.csv", index=False)


if __name__ == "__main__":
    main()
