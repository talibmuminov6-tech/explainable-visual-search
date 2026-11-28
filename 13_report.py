"""13-bosqich: hisobot jadvallari, grafiklar va taqdimot (PPTX) ni avtomatik yig'ish.
Natija: report/report_tables.md, report/tradeoff.png, report/hisobot_skeleton.md, report/taqdimot.pptx"""
import json
import pandas as pd
from common import OUT, ROOT

R = ROOT / "report"
R.mkdir(exist_ok=True)


def rd(name):
    f = OUT / name
    return pd.read_csv(f) if f.exists() else None


def tradeoff_plot(bench, acc):
    if bench is None:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = bench[(bench.encoder == "image") & (bench.device == "CPU") & (bench.batch == 1)]
    b = b[b.threads == b.threads.min()]                     # eng "zaif" (edge) konfiguratsiya
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for _, r in b.iterrows():
        a = None
        if acc is not None and (acc.variant == r.variant).any():
            a = float(acc[acc.variant == r.variant].acc.iloc[0]) * 100
        ax.scatter(r.size_MB, r.mean_ms, s=120)
        ax.annotate(f"{r.variant}" + (f"\nacc {a:.1f}%" if a is not None else ""), (r.size_MB, r.mean_ms),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Tasvir kodlovchi hajmi (MB)"); ax.set_ylabel(f"Kechikish, ms (CPU, {int(b.threads.min())} ip)")
    ax.set_title("Hajm - tezlik - aniqlik muvozanati"); ax.grid(alpha=.3)
    plt.tight_layout(); fig.savefig(R / "tradeoff.png", dpi=160); plt.close(fig)
    return R / "tradeoff.png"


def tables():
    md = ["# Natijalar jadvallari\n"]
    for title, f in [("Qidiruv algoritmlari", "algorithms.csv"), ("Semantik filtr (eng yaxshi 10)", "filter_grid.csv"),
                     ("Kvantlash hisoboti", "quantization_report.csv"), ("Benchmark", "benchmark.csv"),
                     ("Model variantlari aniqligi", "accuracy_variants.csv"), ("Barqarorlik", "robustness.csv"),
                     ("Bias: sinf x sharoit", "bias_label_condition.csv"), ("XAI (niqob ichidagi energiya)", "xai_summary.csv")]:
        d = rd(f)
        if d is None:
            md.append(f"## {title}\n_(hali hisoblanmagan: {f})_\n"); continue
        if f == "filter_grid.csv":
            d = d.sort_values("f1", ascending=False).head(10)
        if f == "benchmark.csv":
            d = d[d.batch == 1]
        md.append(f"## {title}\n{d.round(4).to_markdown(index=False)}\n")
    mf = OUT / "manual_eval_summary.json"
    if mf.exists():
        md.append("## Qo'lda baholash\n```json\n" + mf.read_text(encoding="utf-8") + "\n```\n")
    (R / "report_tables.md").write_text("\n".join(md), encoding="utf-8")


SKELETON = """# Hisobot (3-4 bet) — skelet
1. **Kirish va maqsad** (5-6 jumla): CLIP + SAM, edge optimallashtirish, XAI, barqarorlik.
2. **Metodologiya**: dataset (sinflar, sharoitlar, hajm; 1-bosqich jadvali) -> CLIP qidiruv (6 algoritm) ->
   semantik filtr -> SAM (CLIP-yo'naltirilgan niqob tanlash) -> ONNX FP32/FP16/INT8 -> benchmark -> XAI.
3. **Natijalar**: `report_tables.md` dagi jadvallar; `tradeoff.png`; XAI rasmlari (>=5 juftlik).
4. **Barqarorlik va adolatlilik**: sharoitlar bo'yicha aniqlik farqi (bootstrap CI), eng zaif guruh,
   sabab (masalan, CLIP o'qitish ma'lumotlaridagi yoritilganlik/sinf nomutanosibligi) — *ilmiy izoh*.
5. **Cheklovlar**: CLIP faqat inglizcha; dataset kichik; SAM CPU da sekin; dinamik INT8 patch-embedding Conv ni kvantlamaydi;
   attention rollout sababiylikni kafolatlamaydi.
6. **Kelgusi ishlar**: statik INT8 (kalibratsiya), SAM encoder ONNX/TensorRT, MobileSAM, ko'p tilli CLIP, FAISS indeks.
"""


def pptx():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)

    def slide(title, img=None, text=None):
        s = prs.slides.add_slide(prs.slide_layouts[5]); s.shapes.title.text = title
        s.shapes.title.text_frame.paragraphs[0].font.size = Pt(30)
        if img and img.exists():
            s.shapes.add_picture(str(img), Inches(0.7), Inches(1.5), height=Inches(5.6))
        if text:
            tb = s.shapes.add_textbox(Inches(8.2) if img else Inches(0.7), Inches(1.6), Inches(4.6) if img else Inches(12), Inches(5))
            tb.text_frame.word_wrap = True
            tb.text_frame.text = text
            for p in tb.text_frame.paragraphs:
                p.font.size = Pt(18)

    t = prs.slides.add_slide(prs.slide_layouts[0])
    t.shapes.title.text = "Explainable va resurstejamkor vizual qidiruv"
    t.placeholders[1].text = "CLIP + SAM + ONNX + XAI | Intellektual ko'rish tizimlari, 3-amaliy topshiriq"
    slide("Algoritmlar taqqosi", OUT / "algorithms.png", "6 ta qidiruv algoritmi: P@k, mAP, MRR.")
    slide("Semantik filtr", OUT / "filter_heatmap.png", "tau, p_min, delta bo'yicha F1.")
    slide("Hajm - tezlik - aniqlik", R / "tradeoff.png", "FP32 -> FP16/INT8 muvozanati.")
    slide("XAI: attention rollout", OUT / "xai" / "xai_all.png")
    slide("Barqarorlik va bias", OUT / "robustness.png", "Sharoit va sinf bo'yicha aniqlik farqi.")
    slide("Cheklovlar va kelgusi ishlar", text="• CLIP inglizcha\n• Dataset hajmi\n• SAM tezligi\n• Statik INT8, MobileSAM, ko'p tilli CLIP")
    prs.save(R / "taqdimot.pptx")


if __name__ == "__main__":
    tradeoff_plot(rd("benchmark.csv"), rd("accuracy_variants.csv"))
    tables()
    (R / "hisobot_skeleton.md").write_text(SKELETON, encoding="utf-8")
    pptx()
    print("Tayyor:", list(R.iterdir()))
