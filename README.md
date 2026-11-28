# Explainable va resurstejamkor vizual qidiruv (CLIP + SAM + ONNX + XAI)

## O'rnatish
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Dataset tuzilmasi
    dataset/images/<condition>/<label>/*.jpg      # condition: day, night | label: car_red, taxi_yellow, dog ...
Kamida 5 sinf, 2 sharoit, har (sinf, sharoit) uchun 20+ rasm tavsiya etiladi.
`dataset/queries.json` (01 yaratadi, tahrirlang): `[{"id":"q1","text":"a red car","label":"car_red"}, ...]`

## Ishga tushirish tartibi
| # | Buyruq | Natija |
|---|--------|--------|
| 0 | `python 00_download_coco.py` (ixtiyoriy: datasetni avtomatik yig'adi) | dataset/images/... |
| 1 | `python 01_dataset.py` | manifest.csv, queries.json, statistika |
| 2 | `python 02_clip_search.py --query "a red car"` | top-k + kontakt varaq |
| 3 | `python 03_sam_segment.py --query "a red car"` | niqob, kontur, cutout |
| 4 | `python 04_compare_algorithms.py` | algorithms.csv/png |
| 5 | `python 05_semantic_filter.py` | filter_params.json, heatmap |
| 6 | `python 06_manual_eval.py template` -> CSV to'ldirish -> `... score` | qo'lda baho |
| 7 | `python 07_xai_rollout.py --with_sam` | xai/xai_all.png |
| 8 | `python 08_onnx_export.py` | onnx/*_fp32.onnx |
| 9 | `python 09_quantize.py` | *_fp16, *_int8, quantization_report.csv |
| 10 | `python 10_benchmark.py` | benchmark.csv |
| 11 | `python 11_accuracy_robustness.py` | accuracy_variants.csv, robustness.* |
| 12 | `python 12_gui.py` | Gradio interfeys |
| 13 | `python 13_report.py` | report/ (jadvallar, grafik, PPTX) |

Eslatma: CLIP inglizcha o'qitilgan — so'rovlarni inglizcha yozing (GUI da kichik uz->en lug'at bor).
SAM bu loyihada PyTorch da qoladi (ONNX/kvantlash faqat CLIP uchun).
