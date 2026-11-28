"""11-bosqich: optimallashtirilgan modellarda aniqlik + barqarorlik/adolatlilik tahlili.
Aniqlik = zero-shot klassifikatsiya aniqligi (tasvir -> eng mos sinf matni) hamda qidiruv mAP/P@k.
Barqarorlik: sharoitlar (day/night...) bo'yicha aniqlik farqi + bootstrap 95% ishonch oralig'i.
Adolatlilik/bias: sinf x sharoit jadvali, eng yomon guruh va guruhlar orasidagi farq."""
import argparse
import itertools
import numpy as np
import pandas as pd
from common import (OUT, get_engine, image_embeddings, load_manifest, load_queries, relevant_mask, retrieval_metrics)


def boot_diff(a, b, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evaluate(variant, mf, qs, labels, label_text, k):
    eng = get_engine(variant)
    img = image_embeddings(variant)
    T = eng.encode_texts([f"a photo of {label_text[l]}." for l in labels])
    pred = np.argmax(img @ T.T, axis=1)
    y = np.array([labels.index(l) for l in mf.label])
    ok = pred == y
    Q = eng.encode_texts([f"a photo of {q['text']}." for q in qs])
    res = dict(variant=variant, acc=ok.mean())
    ap_all, per_cond = [], {c: {"ap": [], "p": []} for c in mf.condition.unique()}
    for q, t in zip(qs, Q):
        s, rel = img @ t, relevant_mask(mf, q)
        m = retrieval_metrics(s, rel, k); ap_all.append((m["AP"], m[f"P@{k}"]))
        for c in per_cond:
            idx = (mf.condition == c).values
            if rel[idx].sum():
                mm = retrieval_metrics(s[idx], rel[idx], k)
                per_cond[c]["ap"].append(mm["AP"]); per_cond[c]["p"].append(mm[f"P@{k}"])
    res["mAP"], res[f"P@{k}"] = np.mean(ap_all, axis=0)
    for c in per_cond:
        res[f"acc_{c}"] = ok[(mf.condition == c).values].mean()
        res[f"mAP_{c}"] = np.mean(per_cond[c]["ap"]) if per_cond[c]["ap"] else np.nan
    return res, pred, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    mf, qs = load_manifest(), load_queries()
    labels = sorted(mf.label.unique())
    label_text = {l: next((q["text"] for q in qs if q["label"] == l), l.replace("_", " ")) for l in labels}

    rows, preds, oks = [], {}, {}
    for v in ("pytorch", "fp32", "fp16", "int8"):
        try:
            r, p, ok = evaluate(v, mf, qs, labels, label_text, a.k)
        except Exception as e:
            print(f"[{v}] o'tkazib yuborildi: {str(e)[:80]}"); continue
        preds[v], oks[v] = p, ok; rows.append(r)
    df = pd.DataFrame(rows)
    base = df.loc[df.variant == "pytorch"].iloc[0]
    df["acc_pasayishi_%"] = ((base.acc - df.acc) * 100).round(2)
    df["pytorch_bilan_bir_xil_bashorat_%"] = [round(100 * (preds[v] == preds["pytorch"]).mean(), 2) for v in df.variant]
    df.round(4).to_csv(OUT / "accuracy_variants.csv", index=False)
    print(df.round(4).to_string(index=False))

    # ---- barqarorlik va bias (asosiy model: PyTorch FP32)
    ok = oks["pytorch"]
    conds = sorted(mf.condition.unique())
    rob = []
    for c1, c2 in itertools.combinations(conds, 2):
        a1, a2 = ok[(mf.condition == c1).values], ok[(mf.condition == c2).values]
        d, lo, hi = boot_diff(a1, a2)
        rob.append(dict(sharoit_1=c1, aniqlik_1=a1.mean(), sharoit_2=c2, aniqlik_2=a2.mean(),
                        farq=d, ci95_low=lo, ci95_high=hi, ahamiyatli=not (lo <= 0 <= hi)))
    rob = pd.DataFrame(rob); rob.round(4).to_csv(OUT / "robustness.csv", index=False)
    print("\nBarqarorlik:\n", rob.round(3).to_string(index=False))

    tab = mf.assign(ok=ok).pivot_table(index="label", columns="condition", values="ok", aggfunc="mean")
    tab["farq(max-min)"] = tab.max(1) - tab.min(1)
    tab.round(3).to_csv(OUT / "bias_label_condition.csv")
    print("\nSinf x sharoit aniqligi:\n", tab.round(3).to_string())
    worst = tab[conds].stack().idxmin()
    print(f"\nEng zaif guruh: sinf='{worst[0]}', sharoit='{worst[1]}' (aniqlik {tab.loc[worst[0], worst[1]]:.3f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = tab[conds].plot.bar(figsize=(8, 4), rot=30); ax.set_ylabel("Aniqlik"); ax.set_ylim(0, 1.05)
    ax.set_title("Sinf va sharoit bo'yicha zero-shot aniqlik (bias tahlili)")
    plt.tight_layout(); plt.savefig(OUT / "robustness.png", dpi=150)


if __name__ == "__main__":
    main()
