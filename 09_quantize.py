"""9-bosqich: FP16 va INT8 (dinamik) kvantlash + sifat/hajm hisoboti.
FP16  : onnxconverter-common (keep_io_types=True -> kirish/chiqish FP32 qoladi)
INT8  : onnxruntime dynamic quantization (MatMul/Gemm vaznlari INT8; Conv — FP32)"""
import numpy as np
import onnx
import pandas as pd
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from common import ONNX_DIR, OUT, OnnxCLIP, load_manifest, load_queries


def mb(p):
    return p.stat().st_size / 1e6


def make_variants():
    for enc in ("image", "text"):
        src = ONNX_DIR / f"{enc}_fp32.onnx"
        # FP16
        m16 = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
        onnx.save(m16, str(ONNX_DIR / f"{enc}_fp16.onnx"))
        # INT8 (dinamik)
        quantize_dynamic(str(src), str(ONNX_DIR / f"{enc}_int8.onnx"), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"])


def main():
    make_variants()
    mf = load_manifest().head(32)
    texts = [q["text"] for q in load_queries()]
    ref = OnnxCLIP("fp32")
    ri, rt = ref.encode_images(list(mf["abs"])), ref.encode_texts(texts)
    rows = []
    for v in ("fp32", "fp16", "int8"):
        sz = {e: mb(ONNX_DIR / f"{e}_{v}.onnx") for e in ("image", "text")}
        row = dict(variant=v, image_MB=round(sz["image"], 1), text_MB=round(sz["text"], 1),
                   total_MB=round(sum(sz.values()), 1))
        try:
            ox = OnnxCLIP(v)
            row["cos_image_vs_fp32"] = round(float((ox.encode_images(list(mf["abs"])) * ri).sum(1).mean()), 5)
            row["cos_text_vs_fp32"] = round(float((ox.encode_texts(texts) * rt).sum(1).mean()), 5)
        except Exception as e:                      # masalan, CPU da ayrim FP16 operatorlari yo'q
            row["xato"] = str(e)[:80]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["hajm_qisqarishi_%"] = (100 * (1 - df.total_MB / df.total_MB.iloc[0])).round(1)
    df.to_csv(OUT / "quantization_report.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
