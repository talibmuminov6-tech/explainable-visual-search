"""6-bosqich: qo'lda aniqlik va niqoblarni baholash.
1) python 06_manual_eval.py template   -> outputs/manual_eval.csv (+ niqob rasmlari) yaratadi
2) CSV ni Excel'da oching: 'relevant' (0/1) va 'mask_quality' (0=yomon,1=qoniqarli,2=aniq) ustunlarini to'ldiring
3) python 06_manual_eval.py score      -> hisoblaydi (agar dataset/gt_masks/<fayl_nomi>.png bo'lsa, IoU/Dice ham)"""
import argparse
import json
import numpy as np
import pandas as pd
from PIL import Image
from common import DATA, OUT, get_engine, image_embeddings, load_manifest, load_queries
from search_algos import ALGOS, Ctx
from sam_segment import segment, overlay_mask, iou_dice
from pathlib import Path

CSV = OUT / "manual_eval.csv"
XLSX = OUT / "manual_eval.xlsx"


def template(a):
    eng, mf, qs = get_engine("pytorch"), load_manifest(), load_queries()
    ctx = Ctx(eng, "pytorch", image_embeddings("pytorch"))
    (OUT / "masks").mkdir(exist_ok=True)
    rows = []
    for q in qs:
        s = ALGOS[a.algo](ctx, q["text"])
        for r, i in enumerate(np.argsort(-s)[:a.k], 1):
            row = dict(query_id=q["id"], query=q["text"], rank=r, path=mf.path[i], score=round(float(s[i]), 4),
                       auto_relevant=int(mf.label[i] == q["label"]), relevant="", mask_quality="", mask_file="")
            if not a.no_sam and r <= a.sam_top:
                img, mask, _ = segment(mf["abs"][i], q["text"], eng)
                f = OUT / "masks" / f"{q['id']}_{r}"
                Image.fromarray((mask * 255).astype(np.uint8)).save(f"{f}_mask.png")
                overlay_mask(img, mask).save(f"{f}_overlay.png")
                row["mask_file"] = f"{f}_mask.png"
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    try:
        df.to_excel(XLSX, index=False)                      # Excel'da ustunlar to'g'ri ochiladi
        print("Yaratildi:", XLSX, "(tavsiya) va", CSV)
    except ImportError:
        print("Yaratildi:", CSV, "(Excel uchun: pip install openpyxl va qayta ishga tushiring)")
    print("'relevant' va 'mask_quality' ustunlarini to'ldiring.")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in (0, 1))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def score(a):
    # CSV va XLSX dan oxirgi saqlanganini o'qiymiz
    cands = [f for f in (XLSX, CSV) if f.exists()]
    src = max(cands, key=lambda f: f.stat().st_mtime)
    print("O'qilmoqda:", src)
    df = pd.read_excel(src) if src.suffix == ".xlsx" else pd.read_csv(src)
    done = df[df["relevant"].notna() & (df["relevant"] != "")].copy()
    done["relevant"] = done["relevant"].astype(int)
    res = {"baholangan_juftliklar": int(len(done))}
    res[f"manual_P@{a.k}"] = float(done.groupby("query_id")["relevant"].mean().mean())
    res["avto_etiket_bilan_mos_kelish"] = float((done.relevant == done.auto_relevant).mean())
    res["cohen_kappa"] = kappa(done.relevant, done.auto_relevant)
    mq = done[done["mask_quality"].notna() & (done["mask_quality"] != "")]
    if len(mq):
        res["niqob_sifati_o'rtacha(0-2)"] = float(mq.mask_quality.astype(float).mean())
        res["niqob_qoniqarli_va_aniq_ulushi"] = float((mq.mask_quality.astype(float) >= 1).mean())
    ious, dices = [], []
    for _, r in df[df.mask_file.notna() & (df.mask_file != "")].iterrows():
        gt = DATA / "gt_masks" / (Path(r.path).stem + ".png")
        if gt.exists():
            pm = np.asarray(Image.open(r.mask_file)) > 127
            gm = np.asarray(Image.open(gt).convert("L").resize(pm.shape[::-1], Image.NEAREST)) > 127
            i, d = iou_dice(pm, gm); ious.append(i); dices.append(d)
    if ious:
        res.update({"IoU_o'rtacha": float(np.mean(ious)), "Dice_o'rtacha": float(np.mean(dices)), "IoU_soni": len(ious)})
    (OUT / "manual_eval_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["template", "score"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--algo", default="2_prompt_ensemble")
    ap.add_argument("--sam_top", type=int, default=2, help="har so'rov uchun nechta natijaga niqob chiqarish")
    ap.add_argument("--no_sam", action="store_true")
    args = ap.parse_args()
    template(args) if args.mode == "template" else score(args)