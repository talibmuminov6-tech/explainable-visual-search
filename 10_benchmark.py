"""10-bosqich: CPU / GPU va edge sharoitidagi benchmark (hajm, kechikish ms, xotira).
Edge emulyatsiyasi: ip (thread) sonini 1-4 ga cheklash. Raspberry Pi / Jetson da shu skriptni o'sha qurilmada ishga tushiring."""
import argparse
import os
import platform
import time
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
from common import ONNX_DIR, OUT


def feeds_for(enc, batch):
    if enc == "image":
        return {"pixel_values": np.random.randn(batch, 3, 224, 224).astype(np.float32)}
    ids = np.full((batch, 77), 49407, dtype=np.int64); ids[:, 0] = 49406; ids[:, 1:6] = 320
    return {"input_ids": ids, "attention_mask": np.ones((batch, 77), dtype=np.int64)}


def bench(path, feeds, providers, threads, warm, runs):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    sess = ort.InferenceSession(str(path), so, providers=providers)
    for _ in range(warm):
        sess.run(None, feeds)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); sess.run(None, feeds); ts.append((time.perf_counter() - t) * 1000)
    rss = (proc.memory_info().rss - rss0) / 1e6
    return dict(mean_ms=np.mean(ts), p50_ms=np.percentile(ts, 50), p95_ms=np.percentile(ts, 95),
                std_ms=np.std(ts), ram_MB=rss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    a = ap.parse_args()

    ncpu = os.cpu_count() or 1
    print(f"Tizim: {platform.platform()} | {platform.machine()} | CPU yadrolar: {ncpu} | ORT {ort.__version__}")
    configs = [("CPU", ["CPUExecutionProvider"], t) for t in sorted({1, 2, 4, 0}) if t <= ncpu]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        configs.append(("GPU(CUDA)", ["CUDAExecutionProvider", "CPUExecutionProvider"], 0))

    rows = []
    for enc in ("image", "text"):
        for v in ("fp32", "fp16", "int8"):
            path = ONNX_DIR / f"{enc}_{v}.onnx"
            if not path.exists():
                continue
            for dev, prov, th in configs:
                for b in a.batches:
                    try:
                        r = bench(path, feeds_for(enc, b), prov, th, a.warmup, a.runs)
                    except Exception as e:
                        print("o'tkazib yuborildi:", enc, v, dev, th, str(e)[:70]); continue
                    rows.append(dict(encoder=enc, variant=v, device=dev, threads=th or ncpu, batch=b,
                                     size_MB=round(path.stat().st_size / 1e6, 1), **{k: round(x, 2) for k, x in r.items()}))
                    print(rows[-1])
    df = pd.DataFrame(rows)
    df["speedup_vs_fp32"] = df.apply(lambda r: round(
        df[(df.encoder == r.encoder) & (df.variant == "fp32") & (df.device == r.device) &
           (df.threads == r.threads) & (df.batch == r.batch)].mean_ms.iloc[0] / r.mean_ms, 2), axis=1)
    df.to_csv(OUT / "benchmark.csv", index=False)
    print(df[df.batch == 1].pivot_table(index=["encoder", "device", "threads"], columns="variant",
                                        values="mean_ms").round(1).to_string())


if __name__ == "__main__":
    main()
