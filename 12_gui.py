"""12-bosqich: yakuniy grafik interfeys (Gradio).
Ishga tushirish: python 12_gui.py   ->  http://127.0.0.1:7860
Imkoniyatlar: so'rov (o'zbekcha/inglizcha) -> zero-shot qidiruv (6 algoritm, 4 model varianti, semantik filtr);
galereyadagi rasmni bosing -> SAM niqobi + Attention Rollout / gradient xaritasi."""
import time
import gradio as gr
import numpy as np
from common import get_engine, image_embeddings, load_manifest, uz2en
from search_algos import ALGOS, Ctx, NEGATIVES, a2_prompt_ensemble, a3_neg_softmax, apply_filter, load_filter_params
from sam_segment import segment, overlay_mask
from xai import relevance_map, overlay_heat

MF = load_manifest()


def do_search(query, algo, variant, k, use_filter):
    if not query.strip():
        return [], [], "So'rov kiriting."
    q = uz2en(query.strip())
    try:
        eng = get_engine(variant)
        ctx = Ctx(eng, variant, image_embeddings(variant))
    except Exception as e:
        return [], [], f"'{variant}' modelini yuklab bo'lmadi: {e}"
    t0 = time.perf_counter()
    s = ALGOS[algo](ctx, q)
    keep = np.ones(len(s), bool)
    if use_filter:
        p = load_filter_params()
        keep = apply_filter(a2_prompt_ensemble(ctx, q), a3_neg_softmax(ctx, q), p["tau"], p["p_min"], p["delta"])
    order = [i for i in np.argsort(-s) if keep[i]][:int(k)]
    ms = (time.perf_counter() - t0) * 1000
    gallery = [(MF["abs"][i], f"#{r} {s[i]:.3f} | {MF.label[i]} | {MF.condition[i]}") for r, i in enumerate(order, 1)]
    info = (f"So'rov (inglizcha): '{q}' | model: {variant} | topildi: {len(order)} ta | qidiruv: {ms:.1f} ms"
            + ("" if order else " | filtr barcha tasvirni rad etdi — tau/delta ni yumshating"))
    return gallery, [MF["abs"][i] for i in order], info


def on_select(evt: gr.SelectData, paths, query):
    if not paths:
        return None, None, None, ""
    q, p = uz2en(query.strip()), paths[evt.index]
    eng = get_engine("pytorch")
    t0 = time.perf_counter()
    img, mask, sc = segment(p, q, eng)
    t_sam = time.perf_counter() - t0
    seg = overlay_mask(img, mask)
    im224, h_roll = relevance_map(eng, p, mode="rollout")
    _, h_grad = relevance_map(eng, p, text=q, mode="grad")
    return seg, overlay_heat(im224, h_roll), overlay_heat(im224, h_grad), \
        f"SAM: {t_sam:.1f} s | niqob maydoni {mask.mean() * 100:.1f}% | CLIP bali {sc:.3f}"


with gr.Blocks(title="Explainable vizual qidiruv (CLIP + SAM)") as demo:
    gr.Markdown("## Tushuntiriladigan va resurstejamkor vizual qidiruv  \nCLIP zero-shot qidiruv · SAM segmentatsiya · "
                "Attention Rollout XAI · ONNX FP32/FP16/INT8")
    with gr.Row():
        query = gr.Textbox(label="So'rov (masalan: qizil avtomobil / a yellow taxi)", scale=3)
        btn = gr.Button("Qidirish", variant="primary", scale=1)
    with gr.Row():
        algo = gr.Dropdown(list(ALGOS), value="2_prompt_ensemble", label="Qidiruv algoritmi")
        variant = gr.Dropdown(["pytorch", "fp32", "fp16", "int8"], value="pytorch", label="Model varianti")
        k = gr.Slider(1, 20, value=8, step=1, label="Natijalar soni (top-k)")
        use_filter = gr.Checkbox(label="Semantik filtr (5-bosqich parametrlari)")
    info = gr.Markdown()
    gallery = gr.Gallery(label="Natijalar (tasvirni bosing — segmentatsiya va XAI)", columns=4, height=360)
    paths = gr.State([])
    with gr.Row():
        o1 = gr.Image(label="SAM niqobi")
        o2 = gr.Image(label="Attention rollout (so'rovdan mustaqil)")
        o3 = gr.Image(label="Gradient-og'irlikli (so'rovga bog'liq)")
    sam_info = gr.Markdown()
    btn.click(do_search, [query, algo, variant, k, use_filter], [gallery, paths, info])
    query.submit(do_search, [query, algo, variant, k, use_filter], [gallery, paths, info])
    gallery.select(on_select, [paths, query], [o1, o2, o3, sam_info])

if __name__ == "__main__":
    demo.launch()