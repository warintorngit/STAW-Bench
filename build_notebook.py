import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# STAW-Bench: รันการทดลองทั้งหมดบน Colab Pro

**ก่อนเริ่ม**
1. อัปโหลดไฟล์ `thai_workload_bench.zip` ไปไว้ที่ **My Drive** (โฟลเดอร์หลัก) ไม่ต้องแตกไฟล์
2. เมนู **Runtime → Change runtime type → GPU: A100** (หรือ L4) และเปิด **High-RAM**
3. กด **Runtime → Run all** แล้วกดอนุญาตให้เข้าถึง Google Drive

ถ้าการเชื่อมต่อหลุด ให้กด Run all อีกครั้ง ระบบจะทำต่อจากจุดเดิม (ผลบันทึกใน `My Drive/thai_workload_bench/results`)

เมื่อเสร็จ จะได้ไฟล์ `results.zip` ใน My Drive/thai_workload_bench ให้ส่งไฟล์นั้นกลับมาในแชท

> ข้อมูลทั้งหมดเป็นเอกสารสังเคราะห์ (ชื่อ เลขบัตร เบอร์โทรเป็นของปลอม) จึงไม่มีข้อมูลส่วนบุคคลจริง
""")

code("""# 1) Get the code bundle (upload thai_workload_bench.zip when asked), check GPU
import os, zipfile, subprocess, sys, shutil
BASE = '/content/thai_workload_bench'
if not os.path.exists(f'{BASE}/twb_core.py'):
    from google.colab import files
    up = files.upload()
    name = [k for k in up if k.endswith('.zip')][0]
    zipfile.ZipFile(name).extractall('/content/')
OUT = f'{BASE}/results'; os.makedirs(OUT, exist_ok=True)
CODE = '/content/code'
shutil.copytree(BASE, CODE, dirs_exist_ok=True, ignore=shutil.ignore_patterns('results', 'results.zip'))
sys.path.insert(0, CODE)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
""")

code("""# 2) Install OCR engines, Thai NLP and Ollama (about 10 minutes)
!add-apt-repository -y ppa:alex-p/tesseract-ocr5 || true
!apt-get -qq update
!apt-get -qq install -y tesseract-ocr tesseract-ocr-tha poppler-utils libfribidi0 libraqm0 zstd
!pip -q install pythainlp pytesseract pdf2image easyocr sentence-transformers
!cd /content/code/tjs && npm install --silent tesseract.js@6
!python -m venv /content/penv && /content/penv/bin/pip -q install paddlepaddle paddleocr
!curl -fsSL https://ollama.com/install.sh | sh
""")

code("""# 3) Start Ollama and download gpt-oss-20b (about 13 GB)
import os, time, subprocess, requests, glob
os.environ['OLLAMA_NUM_PARALLEL'] = '5'
os.environ['OLLAMA_KEEP_ALIVE'] = '24h'
subprocess.Popen(['ollama', 'serve'], stdout=open('/content/ollama.log', 'w'), stderr=subprocess.STDOUT, env=os.environ.copy())
time.sleep(8)
subprocess.run(['ollama', 'pull', 'gpt-oss:20b'], check=True)
r = requests.post('http://localhost:11434/api/chat', json={'model': 'gpt-oss:20b', 'stream': False, 'think': 'low',
      'messages': [{'role': 'user', 'content': 'ตอบคำว่า สวัสดี เท่านั้น'}]}).json()
print('Ollama OK:', r.get('message', {}).get('content', r))
print(subprocess.run(['tesseract', '--version'], capture_output=True, text=True).stdout.splitlines()[0])
TESSDATA = sorted(glob.glob('/usr/share/tesseract-ocr/*/tessdata'))[-1]; print('tessdata:', TESSDATA)
""")

code("""# 4) Generate the synthetic corpus (350 documents, deterministic seed)
from PIL import features
assert features.check('raqm'), 'Pillow has no RAQM text shaping; Thai would render incorrectly'
CORPUS = '/content/corpus'
if not os.path.exists(f'{CORPUS}/labels.csv'):
    subprocess.run([sys.executable, f'{CODE}/generate_corpus.py', '--n', '350', '--seed', '2026', '--out', CORPUS,
                    '--fonts', f'{CODE}/fonts'], check=True)
import shutil
for f in ['labels.csv', 'pii_gold.jsonl']:
    shutil.copy(f'{CORPUS}/{f}', f'{OUT}/{f}')
print(len(os.listdir(f'{CORPUS}/pdfs')), 'PDFs')
""")

code("""# 5) Split 50/20/30 and build OCR engines
import json
from twb_pipeline import *
from pythainlp.tokenize import word_tokenize
tok = lambda s: word_tokenize(s, engine='newmm')
labels = load_labels(CORPUS)
split = make_split(labels, OUT, seed=2026)
pii_gold = {json.loads(l)['doc_id']: json.loads(l) for l in open(f'{CORPUS}/pii_gold.jsonl', encoding='utf-8')}
ids = sorted(labels)
train = [d for d in ids if split[d] == 'train']; val = [d for d in ids if split[d] == 'val']; test = [d for d in ids if split[d] == 'test']
print('train/val/test =', len(train), len(val), len(test))
WORK = '/content/work'; OCR_CK = f'{OUT}/ocr.jsonl'; LLM_CK = f'{OUT}/llm.jsonl'
tver = subprocess.run(['tesseract', '--version'], capture_output=True, text=True).stdout.split()[1].split('.')[0]
TESS = f'Tesseract {tver} (tha+eng)'
engines = {TESS: TesseractEngine()}
try:
    engines['EasyOCR'] = EasyOCREngine(gpu=True)
except Exception as e: print('EasyOCR unavailable:', e)
os.environ['TESSDATA_DIR'] = TESSDATA   # tesseract.js reads the same Thai model files locally
engines['Tesseract.js'] = BatchEngine('Tesseract.js', ['node', f'{CODE}/tjs/ocr.js'], f'{CODE}/tjs', 25)
if os.path.exists('/content/penv/bin/python'):
    engines['PaddleOCR'] = BatchEngine('PaddleOCR', ['/content/penv/bin/python', f'{CODE}/paddle_ocr.py'], '/content/paddle_work', 200)
# Optional: Google Cloud Vision (needs a billing-enabled API key stored in Colab Secrets as GCV_API_KEY)
try:
    from google.colab import userdata
    key = userdata.get('GCV_API_KEY')
    if key: engines['Google Cloud Vision'] = CloudVisionEngine(key)
except Exception: pass
print('engines:', list(engines))
""")

code("""# 6) OCR phase A: validation pages, every engine x both preprocessing paths
run_ocr(engines, val, {e: ['sauvola', 'clahe'] for e in engines}, CORPUS, WORK, OCR_CK)
vt = ocr_table(OCR_CK, CORPUS, set(val), tok)
for k, m in sorted(vt.items()): print(k, {a: round(b, 4) for a, b in m.items()})
chosen = {e: min(['sauvola', 'clahe'], key=lambda v: vt.get((e, v), {'cer': 9})['cer']) for e in engines}
local = [e for e in engines if e != 'Google Cloud Vision']
PIPE = min(local, key=lambda e: vt.get((e, chosen[e]), {'cer': 9})['cer']); PIPE_V = chosen[PIPE]
json.dump({'chosen_variant': chosen, 'pipeline_engine': PIPE, 'pipeline_variant': PIPE_V}, open(f'{OUT}/ocr_choice.json', 'w'), ensure_ascii=False)
print('chosen:', chosen, '| pipeline engine:', PIPE, PIPE_V)
""")

code("""# 7) OCR phase B (test pages, all engines, chosen path) and phase C (training pages, pipeline engine only)
run_ocr(engines, test, {e: [chosen[e]] for e in engines}, CORPUS, WORK, OCR_CK)
run_ocr({PIPE: engines[PIPE]}, train, {PIPE: [PIPE_V]}, CORPUS, WORK, OCR_CK)
print('OCR done')
""")

code("""# 8) Local PII redaction, retrieval index, and LLM runs (ZS, RAG, RAG+SC5) on validation + test
texts, ocs, _ = doc_text(OCR_CK, PIPE, PIPE_V)
red = {d: redact_v2(texts[d])[0] for d in texts}
json.dump({d: red[d] for d in sorted(red)}, open(f'{OUT}/redacted_texts.json', 'w'), ensure_ascii=False)
retr = Retriever({d: red[d] for d in train})
print('retriever:', retr.kind)
train_ans = {d: {'labels': [l for l in LABELS if labels[d][l] == '1'], **{f: labels[d][f] for f in ['doc_number', 'doc_date', 'sender', 'subject']}} for d in train}
chat = lambda msgs, t, s: ollama_chat(msgs, t, s, model='gpt-oss:20b')
run_llm(val + test, red, labels, retr, train_ans, LLM_CK, chat, K=5, T=0.5, k=4, workers=5)
print('LLM done')
""")

code("""# 9) Build every results table and zip them
PRICES = {'openai/gpt-oss-20b': (0.17, 0.36, 0.09), 'openai/gpt-oss-120b': (0.33, 0.71, 0.17), 'qwen/qwen3.8-27b': (0.80, 4.00, None)}
make_tables(CORPUS, OUT, labels, split, OCR_CK, LLM_CK, PIPE, PIPE_V, chosen, pii_gold, tok, None, PRICES)
import pandas as pd
for f in sorted(glob.glob(f'{OUT}/*.csv')):
    if 'split' in f or 'router_features' in f: continue
    print('\\n==', os.path.basename(f)); print(pd.read_csv(f).to_string(index=False))
z = f'{BASE}/results.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f'{OUT}/*'):
        if f.endswith(('.csv', '.json')): zf.write(f, os.path.basename(f))
print('\\nresults zip:', z)
from google.colab import files
files.download(z)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    src = c["source"]; c["source"] = [l + "\n" for l in src.split("\n")][:-1] + [src.split("\n")[-1]]
json.dump(nb, open("run_all.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("notebook written")
