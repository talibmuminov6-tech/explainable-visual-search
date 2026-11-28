"""8-bosqich: CLIP (tasvir va matn kodlovchilari) ni ONNX FP32 formatiga eksport qilish va tekshirish.
Chiqish: outputs/onnx/image_fp32.onnx, text_fp32.onnx"""
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import ONNX_DIR, TorchCLIP, _as_tensor, load_manifest, load_queries, open_rgb


class ImgEnc(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, pixel_values):
        return F.normalize(_as_tensor(self.m.get_image_features(pixel_values=pixel_values)), dim=-1)


class TxtEnc(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, input_ids, attention_mask):
        f = _as_tensor(self.m.get_text_features(input_ids=input_ids, attention_mask=attention_mask))
        return F.normalize(f, dim=-1)


def export(module, args, path, in_names, dyn):
    kw = dict(input_names=in_names, output_names=["embeds"], dynamic_axes=dyn,
              opset_version=17, do_constant_folding=True)
    try:
        torch.onnx.export(module, args, str(path), dynamo=False, **kw)   # yangi torch: eski (TorchScript) eksportyor
    except TypeError:
        torch.onnx.export(module, args, str(path), **kw)
    onnx.checker.check_model(str(path))
    print(f"eksport: {path.name}  {path.stat().st_size / 1e6:.1f} MB")


def main():
    eng = TorchCLIP(device="cpu")
    m = eng.model.eval()
    px = torch.randn(1, 3, 224, 224)
    tok = eng.proc.tokenizer(["a photo of a cat"], padding="max_length", max_length=77, return_tensors="pt")
    with torch.no_grad():
        export(ImgEnc(m), (px,), ONNX_DIR / "image_fp32.onnx", ["pixel_values"],
               {"pixel_values": {0: "batch"}, "embeds": {0: "batch"}})
        export(TxtEnc(m), (tok["input_ids"], tok["attention_mask"]), ONNX_DIR / "text_fp32.onnx",
               ["input_ids", "attention_mask"],
               {"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}, "embeds": {0: "batch"}})

    # ---- verifikatsiya: PyTorch va ONNX chiqishlari mosligi
    mf = load_manifest().head(8)
    texts = [q["text"] for q in load_queries()][:8]
    ref_i, ref_t = eng.encode_images(list(mf["abs"])), eng.encode_texts(texts)
    from common import OnnxCLIP
    ox = OnnxCLIP("fp32")
    oi, ot = ox.encode_images(list(mf["abs"])), ox.encode_texts(texts)
    ci, ct = (ref_i * oi).sum(1), (ref_t * ot).sum(1)
    print(f"Kosinus moslik (PyTorch vs ONNX): tasvir min={ci.min():.5f}, matn min={ct.min():.5f}")
    assert ci.min() > 0.999 and ct.min() > 0.999, "ONNX eksport natijasi PyTorch dan farq qilmoqda!"


if __name__ == "__main__":
    main()
