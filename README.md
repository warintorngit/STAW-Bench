# STAW-Bench

**S**ynthetic **T**hai **A**cademic **W**orkload Benchmark: code and data generator for the manuscript
*"Hybrid Language Model Framework for Thai Academic Workload Document Classification"* by W. Ariyawutthikorn and N. Chaikaew (submitted to IJIMAI).

STAW-Bench contains 350 fictitious Thai academic workload memoranda (471 pages) rendered as degraded 300-DPI scans. It comes with gold multi-label workload categories, metadata, page transcriptions, and 2,940 annotated fictitious personal-data entities. **No real personal data are included**: every name, ID number, phone number and e-mail address is generated.

## Contents

| File | Purpose |
|---|---|
| `generate_corpus.py` | Generates the corpus (seed 2026 reproduces the paper's version) |
| `twb_core.py` | Preprocessing, PII redactor (baseline and v2), metrics, fuzzy router |
| `twb_pipeline.py` | OCR runs, retrieval, LLM classification via Ollama, result tables |
| `paddle_ocr.py`, `tjs/` | PaddleOCR and Tesseract.js runners |
| `build_notebook.py`, `run_all.ipynb` | End-to-end Google Colab notebook (GPU runtime) |
| `fonts/` | Sarabun fonts (SIL Open Font License 1.1, see `fonts/OFL.txt`) |

## Quick start

```bash
pip install -r requirements.txt
python generate_corpus.py --out corpus --seed 2026
```

To reproduce every table, open `run_all.ipynb` in Google Colab with a GPU runtime, upload this folder, and run all cells. Results are written to `all_results.txt`. A Thai-language guide is in `README_TH.md`.

## STAW-Bench-Shift (robustness study)

Three shifted test sets for the follow-up study *"Robustness of Retrieval-Augmented Language Models and Confidence Routing for Thai Administrative Document Classification under Template Shift"*:

| Set | Seed | Documents | Content |
|---|---|---|---|
| ID | 7101 | 120 | STAW-Bench templates, new random draws |
| OOT | 7102 | 150 | New wording for every category, new joint activities, unseen layouts (university order, external letter) |
| AMB | 7103 | 90 | Hard negatives, implicit cues, three-label activities |

| File | Purpose |
|---|---|
| `generate_shift.py` | Generates the three sets (`--set ID|OOT|AMB --n N --seed S --out DIR`) |
| `run_shift.py` | Runs OCR, redaction, retrieval and the LLM conditions (ZS, RAG, RAG+SC5) for each model on Colab; checkpoints every call |
| `analyze_shift.py` | Accuracy, McNemar tests, metadata, risk-coverage (AURC), router thresholds |
| `export_compact.py` | Writes the compact result file used for the paper's tables |
| `setup_and_run.sh`, `chain_nofmt.sh` | Colab setup, and the free-decoding re-run (Typhoon 2.1 and Gemma 3) |

Models were served with Ollama 0.40.24 on one A100: `gpt-oss:20b`, `qwen3:14b`, `gemma3:12b`, `scb10x/typhoon2.1-gemma3-12b`. Typhoon could not use schema-constrained decoding in this Ollama version, so it was run with `SHIFT_NOFORMAT=1` (free decoding), and Gemma 3 was run both ways.

## License

Code: MIT License. Fonts: SIL Open Font License 1.1.

## Citation

Please cite the accompanying article if you use STAW-Bench (full citation will be added upon publication).
