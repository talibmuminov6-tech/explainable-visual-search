import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
CACHE = DATA / "_coco"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"


def download(url, dst, timeout=30):
    """Vaqt chegarasi bilan yuklash; yarim yuklangan fayl .part sifatida qoladi (buzilgan fayl qolmaydi)."""
    if dst.exists() and dst.stat().st_size > 0:
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dst)
        return True
    except Exception as e:
        print("yuklab bo'lmadi:", url.split("/")[-1], "-", e)
        return False


def get_annotations():
    """Faqat instances_val2017.json kerak (~25 MB, siqilgan ~4 MB). To'liq 241 MB arxiv shart emas."""
    jpath = CACHE / "instances_val2017.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    zpath = CACHE / "annotations_trainval2017.zip"
    if zpath.exists() and zipfile.is_zipfile(zpath):          # brauzer bilan to'liq yuklangan bo'lsa
        with zipfile.ZipFile(zpath) as z:
            data = z.read("annotations/instances_val2017.json")
        jpath.write_bytes(data)
        return json.loads(data)
    try:
        from remotezip import RemoteZip
    except ImportError:
        raise SystemExit("Avval bajaring:  pip install remotezip")
    print("Arxivdan faqat kerakli fayl yuklanmoqda (~4 MB)...")
    with RemoteZip(ANN_URL, timeout=60) as z:
        data = z.read("annotations/instances_val2017.json")
    jpath.write_bytes(data)
    return json.loads(data)


def brightness(path):
    g = np.asarray(Image.open(path).convert("L").resize((64, 64)), dtype=np.float32)
    return float(g.mean() / 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["car", "bus", "dog", "cat", "bicycle"])
    ap.add_argument("--per_cond", type=int, default=20, help="har (sinf, sharoit) uchun rasm soni")
    ap.add_argument("--cand", type=int, default=80, help="har sinf uchun yuklanadigan nomzodlar soni")
    ap.add_argument("--min_area", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    (CACHE / "img").mkdir(parents=True, exist_ok=True)

    # 1) annotatsiyalar
    coco = get_annotations()
    name2id = {c["name"]: c["id"] for c in coco["categories"]}
    bad = [c for c in a.classes if c not in name2id]
    if bad:
        raise SystemExit(f"COCO da bunday sinf yo'q: {bad}. Mavjudlari: {sorted(name2id)}")
    id2name = {name2id[c]: c for c in a.classes}
    imgs = {i["id"]: i for i in coco["images"]}

    area = defaultdict(lambda: defaultdict(float))        # img_id -> {cat_id: umumiy maydon}
    for ann in coco["annotations"]:
        if ann["category_id"] in id2name and not ann["iscrowd"]:
            area[ann["image_id"]][ann["category_id"]] += ann["area"]

    # 2) nomzodlar: rasmda faqat bitta tanlangan sinf va u yetarlicha katta
    cands = defaultdict(list)
    for iid, d in area.items():
        if len(d) != 1:
            continue
        cid, ar = next(iter(d.items()))
        im = imgs[iid]
        if ar / (im["width"] * im["height"]) >= a.min_area:
            cands[id2name[cid]].append(im["file_name"])
    chosen = {}
    for c in a.classes:
        pool = sorted(cands[c]); random.shuffle(pool)
        chosen[c] = pool[:a.cand]
        print(f"{c}: mos nomzodlar {len(pool)} ta, yuklanadi {len(chosen[c])} ta")

    # 3) yuklash (parallel)
    jobs = [(IMG_URL.format(f), CACHE / "img" / f) for c in a.classes for f in chosen[c]]
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda j: download(*j), jobs))
    print(f"Yuklandi: {sum(ok)}/{len(jobs)}")

    # 4) yorqinlik bo'yicha bo'lish va joylash
    summary = {}
    for c in a.classes:
        files = [f for f in chosen[c] if (CACHE / "img" / f).exists()]
        n = min(a.per_cond, len(files) // 2)
        if n < a.per_cond:
            print(f"[OGOHLANTIRISH] '{c}' uchun faqat {n} tadan rasm chiqadi (--cand ni oshiring).")
        br = sorted((brightness(CACHE / "img" / f), f) for f in files)
        groups = {"dark": br[:n], "bright": br[-n:]}
        for cond, items in groups.items():
            dst = DATA / "images" / cond / c
            dst.mkdir(parents=True, exist_ok=True)
            for _, f in items:
                shutil.copy(CACHE / "img" / f, dst / f)
            summary[(c, cond)] = (len(items), float(np.mean([b for b, _ in items])) if items else 0)

    print("\nSinf / sharoit / soni / o'rtacha yorqinlik")
    for (c, cond), (n, b) in sorted(summary.items()):
        print(f"{c:10s} {cond:7s} {n:3d}   {b:.3f}")

    qs = [{"id": f"q{i + 1}", "text": f"a {c}", "label": c} for i, c in enumerate(a.classes)]
    (DATA / "queries.json").write_text(json.dumps(qs, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nTayyor. Endi: python 01_dataset.py")


if __name__ == "__main__":
    main()