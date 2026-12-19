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

## License

Code: MIT License. Fonts: SIL Open Font License 1.1.

## Citation

Please cite the accompanying article if you use STAW-Bench (full citation will be added upon publication).
