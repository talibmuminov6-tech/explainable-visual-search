"""1-bosqich: dataset tayyorlash va verifikatsiya.

Kutilayotgan tuzilma:  dataset/images/<condition>/<label>/*.jpg
   condition: day | night (yoki simple | cluttered ...) — barqarorlik tahlili uchun kamida 2 ta
   label    : car_red, taxi_yellow, dog, ...  (kamida 5 ta so'rov uchun 5+ sinf)
Manbalar: COCO / Open Images / Unsplash / o'z suratlaringiz. Har bir (label, condition) uchun ~20-50 ta rasm.

Tekshiruvlar: buzilgan fayl, minimal o'lcham, aniq nusxa (MD5), deyarli bir xil rasm (aHash),
sinflar balansi. Natija: dataset/manifest.csv, dataset/queries.json (shablon), outputs/dataset_bad.csv
"""
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from PIL import Image
from common import DATA, IMG_DIR, OUT

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_SIDE = 128


def ahash(img, s=8):
    g = np.asarray(img.convert("L").resize((s, s), Image.BILINEAR), dtype=np.float32)
    return "".join("1" if v else "0" for v in (g > g.mean()).flatten())


def main():
    files = sorted(p for p in IMG_DIR.rglob("*") if p.suffix.lower() in EXT)
    if not files:
        sys.exit(f"Rasm topilmadi: {IMG_DIR}/<condition>/<label>/*.jpg tuzilmasini yarating.")
    rows, bad, md5s, ahs = [], [], {}, {}
    for p in files:
        rel = p.relative_to(DATA).as_posix()
        parts = p.relative_to(IMG_DIR).parts
        if len(parts) < 3:
            bad.append((rel, "papka tuzilishi noto'g'ri")); continue
        cond, label = parts[0], parts[1]
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im = im.convert("RGB"); w, h = im.size; ah = ahash(im)
        except Exception as e:
            bad.append((rel, f"o'qib bo'lmadi: {e}")); continue
        if min(w, h) < MIN_SIDE:
            bad.append((rel, f"juda kichik ({w}x{h})")); continue
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        if md5 in md5s:
            bad.append((rel, f"aniq nusxa: {md5s[md5]}")); continue
        md5s[md5] = rel
        near = ah in ahs
        ahs.setdefault(ah, rel)
        rows.append(dict(path=rel, label=label, condition=cond, width=w, height=h, near_dup=near))

    mf = pd.DataFrame(rows)
    mf.drop(columns="near_dup").to_csv(DATA / "manifest.csv", index=False)
    pd.DataFrame(bad, columns=["path", "sabab"]).to_csv(OUT / "dataset_bad.csv", index=False)

    print(f"Jami fayl: {len(files)} | yaroqli: {len(mf)} | rad etilgan: {len(bad)} | "
          f"deyarli nusxa (ogohlantirish): {int(mf.near_dup.sum())}")
    ct = pd.crosstab(mf["label"], mf["condition"])
    print("\nSinf x sharoit jadvali:\n", ct)
    if ct.min().min() < 10:
        print("\n[OGOHLANTIRISH] ba'zi (sinf, sharoit) juftliklarida 10 tadan kam rasm bor — "
              "natijalar statistik jihatdan ishonchsiz bo'lishi mumkin.")
    if mf["condition"].nunique() < 2:
        print("[OGOHLANTIRISH] barqarorlik tahlili uchun kamida 2 ta sharoit kerak.")

    qf = DATA / "queries.json"
    if not qf.exists():
        qs = [{"id": f"q{i + 1}", "text": f"a {l.replace('_', ' ')}", "label": l}
              for i, l in enumerate(sorted(mf["label"].unique()))]
        qf.write_text(json.dumps(qs, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nShablon {qf} yaratildi — 'text' maydonini inglizcha so'rov bilan tahrirlang "
              "(masalan: 'a red car', 'a yellow taxi').")


if __name__ == "__main__":
    main()
