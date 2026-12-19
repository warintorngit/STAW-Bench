# -*- coding: utf-8 -*-
"""Robustness experiment driver (STAW-Bench-Shift). Run detached on Colab:
    nohup python run_shift.py > /content/shift.log 2>&1 &
Every step checkpoints to /content/shift_out, so re-running resumes where it stopped.
"""
import os, sys, re, json, csv, glob, shutil, subprocess, time, requests
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
from twb_pipeline import *

OUT = "/content/shift_out"; os.makedirs(OUT, exist_ok=True)
ALL = "/content/allc"; WORK = "/content/work_shift"
MODELS = [m for m in os.environ.get("SHIFT_MODELS", "gpt-oss:20b,scb10x/typhoon2.1-gemma3-12b,gemma3:12b,qwen3:14b").split(",") if m]
K, T, KNN = 5, 0.7, 4
NOFMT = os.environ.get("SHIFT_NOFORMAT") == "1"   # no schema-constrained decoding (Typhoon GGUF fails to build a grammar sampler)
SUFFIX = "_nofmt" if NOFMT else ""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gen(cmd, out):
    if not os.path.exists(f"{out}/labels.csv"):
        subprocess.run([sys.executable] + cmd + ["--out", out, "--fonts", f"{CODE}/fonts"], check=True, cwd=CODE)


# ---------------------------------------------------------------- 1) corpora
gen(["generate_corpus.py", "--n", "350", "--seed", "2026"], "/content/c_base")
gen(["generate_shift.py", "--set", "ID", "--n", "120", "--seed", "7101"], "/content/c_id")
gen(["generate_shift.py", "--set", "OOT", "--n", "150", "--seed", "7102"], "/content/c_oot")
gen(["generate_shift.py", "--set", "AMB", "--n", "90", "--seed", "7103"], "/content/c_amb")
os.makedirs(f"{ALL}/pdfs", exist_ok=True); os.makedirs(f"{ALL}/gt", exist_ok=True)
rows, gold = [], {}
for c in ["c_base", "c_id", "c_oot", "c_amb"]:
    for f in glob.glob(f"/content/{c}/pdfs/*.pdf") + glob.glob(f"/content/{c}/gt/*.txt"):
        dst = f"{ALL}/{'pdfs' if f.endswith('.pdf') else 'gt'}/{os.path.basename(f)}"
        if not os.path.exists(dst):
            shutil.copy(f, dst)
    for r in csv.DictReader(open(f"/content/{c}/labels.csv", encoding="utf-8-sig")):
        r.setdefault("subset", "BASE"); r.setdefault("phenomenon", "in_template"); r.setdefault("layout", "memo")
        rows.append(r)
    for l in open(f"/content/{c}/pii_gold.jsonl", encoding="utf-8"):
        g = json.loads(l); gold[g["doc_id"]] = g
keys = list(rows[-1].keys())
with open(f"{ALL}/labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
labels = load_labels(ALL)
base = {d: r for d, r in labels.items() if r["subset"] == "BASE"}
split = make_split(base, OUT, seed=2026)          # identical to the STAW-Bench split
train = sorted(d for d, s in split.items() if s == "train"); val = sorted(d for d, s in split.items() if s == "val")
shift = {s: sorted(d for d, r in labels.items() if r["subset"] == s) for s in ["ID", "OOT", "AMB"]}
json.dump({"train": train, "val": val, **shift}, open(f"{OUT}/sets.json", "w"))
log("sets:", len(train), len(val), {k: len(v) for k, v in shift.items()})

# ---------------------------------------------------------------- 2) OCR (pipeline engine of STAW-Bench: Tesseract.js + Sauvola)
MOCK = os.environ.get("SHIFT_MOCK") == "1"   # local smoke test only: OCR = ground truth, LLM = noisy oracle
ENG, VAR = "Tesseract.js", "sauvola"
if MOCK:
    class _GT:
        def __call__(self, path):
            d, p = re.search(r"/([A-Z]\d+)_p(\d+)\.png$", path).groups()
            return open(f"{ALL}/gt/{d}_p{p}.txt", encoding="utf-8").read(), 0.85
    eng = {ENG: _GT()}
else:
    TESSDATA = sorted(glob.glob('/usr/share/tesseract-ocr/*/tessdata'))[-1]
    os.environ['TESSDATA_DIR'] = TESSDATA
    eng = {ENG: BatchEngine(ENG, ['node', f'{CODE}/tjs/ocr.js'], f'{CODE}/tjs', 25)}
OCR_CK = f"{OUT}/ocr.jsonl"
docs = train + val + shift["ID"] + shift["OOT"] + shift["AMB"]
run_ocr(eng, docs, {ENG: [VAR]}, ALL, WORK, OCR_CK, log=log)
texts, ocs, secs = doc_text(OCR_CK, ENG, VAR)
red = {d: redact_v2(texts[d])[0] for d in texts}
json.dump({"ocs": ocs, "secs": secs}, open(f"{OUT}/ocr_doc.json", "w"))
json.dump(red, open(f"{OUT}/redacted.json", "w"), ensure_ascii=False)
log("OCR done", len(texts))

# ---------------------------------------------------------------- 3) LLM runs, one model at a time
retr = Retriever({d: red[d] for d in train})
train_ans = {d: {'labels': [l for l in LABELS if labels[d][l] == '1'],
                 **{f: labels[d][f] for f in ['doc_number', 'doc_date', 'sender', 'subject']}} for d in train}
evald = val + shift["ID"] + shift["OOT"] + shift["AMB"]


def mock_chat(model):
    import random as _r
    def chat(messages, temperature, seed):
        txt = messages[-1]["content"]
        d = [k for k, v in red.items() if v[:2500] == txt[len("เอกสาร:\n"):]][0]
        g = [l for l in LABELS if labels[d][l] == "1"]
        rr = _r.Random(hash((model, d, seed, temperature)) % 10**9)
        if rr.random() < (0.15 if d[0] in "DI" else 0.35) + 0.2 * temperature:
            g = [rr.choice(LABELS)]
        a = {"labels": g, **{f: labels[d][f] for f in ["doc_number", "doc_date", "sender", "subject"]}}
        return json.dumps(a, ensure_ascii=False), 0.01, 700, 100
    return chat


def make_chat(model):
    think = "low" if model.startswith("gpt-oss") else (False if model.startswith("qwen3") else None)
    def chat(messages, temperature, seed):
        body = {"model": model, "messages": messages, "stream": False, **({} if NOFMT else {"format": SCHEMA}),
                "options": {"temperature": temperature, "seed": seed, "num_ctx": 8192, "num_predict": 1024}}
        if think is not None:
            body["think"] = think
        t = time.time()
        r = requests.post("http://localhost:11434/api/chat", json=body, timeout=600)
        if r.status_code != 200:
            body.pop("think", None); r = requests.post("http://localhost:11434/api/chat", json=body, timeout=600)
        j = r.json()
        return j.get("message", {}).get("content", ""), time.time() - t, j.get("prompt_eval_count", 0), j.get("eval_count", 0)
    return chat


for m in MODELS:
    slug = m.replace("/", "_").replace(":", "_") + SUFFIX
    ck = f"{OUT}/llm_{slug}.jsonl"
    if os.path.exists(f"{OUT}/done_{slug}"):
        continue
    log("pull", m)
    if not MOCK and subprocess.run(["ollama", "pull", m]).returncode != 0:
        log("pull failed, skipping", m); continue
    t0 = time.time()
    run_llm(evald, red, labels, retr, train_ans, ck, (mock_chat(m) if MOCK else make_chat(m)), K=K, T=T, k=KNN, workers=5, log=log)
    open(f"{OUT}/done_{slug}", "w").write(str(time.time() - t0))
    subprocess.run([sys.executable, f"{CODE}/analyze_shift.py"])   # refresh results after each model
    if not MOCK: subprocess.run(["ollama", "stop", m])
    log("model done", m, round((time.time() - t0) / 60, 1), "min")

subprocess.run([sys.executable, f"{CODE}/analyze_shift.py"])
log("ALL DONE" + SUFFIX)
