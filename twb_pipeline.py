# -*- coding: utf-8 -*-
"""End-to-end experiment pipeline for STAW-Bench (run from the Colab notebook).

Every expensive step appends to a JSONL checkpoint in OUT, so a disconnected Colab
session can be resumed by re-running the same cell.
"""
import csv, json, math, os, random, re, time, glob, subprocess
from collections import Counter, defaultdict
import numpy as np
from twb_core import *

# ------------------------------------------------------------------ IO helpers
def jl_append(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def jl_read(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # torn last line after a disconnect
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def load_labels(corpus):
    rows = list(csv.DictReader(open(f"{corpus}/labels.csv", encoding="utf-8-sig")))
    for r in rows:
        r["doc_id"] = r["file_name"][:-4]
        r["y"] = [int(r[l]) for l in LABELS]
    return {r["doc_id"]: r for r in rows}


# ------------------------------------------------------------------ split 50/20/30 stratified on label combination
def make_split(labels, out, seed=2026):
    path = f"{out}/split.csv"
    if os.path.exists(path):
        return {r["doc_id"]: r["split"] for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
    rng = random.Random(seed)
    groups = defaultdict(list)
    for d, r in labels.items():
        groups[tuple(r["y"])].append(d)
    split = {}
    carry = 0.0
    for key in sorted(groups):
        ids = sorted(groups[key]); rng.shuffle(ids)
        n = len(ids)
        n_te = int(round(n * 0.30)); n_va = int(round(n * 0.20))
        if n >= 3:
            n_te = max(1, n_te); n_va = max(1, n_va)
        for i, d in enumerate(ids):
            split[d] = "test" if i < n_te else "val" if i < n_te + n_va else "train"
    write_csv(path, [{"doc_id": d, "split": s} for d, s in sorted(split.items())])
    return split


# ------------------------------------------------------------------ page images
def page_images(corpus, work, doc_id, variant):
    """Rasterise at 300 DPI, preprocess, cache PNGs. Returns list of (page_no, path, est_skew)."""
    import cv2
    from pdf2image import convert_from_path
    out = []
    raw_dir = f"{work}/raw"; os.makedirs(raw_dir, exist_ok=True)
    raws = sorted(glob.glob(f"{raw_dir}/{doc_id}_p*.png"))
    if not raws:
        for i, im in enumerate(convert_from_path(f"{corpus}/pdfs/{doc_id}.pdf", dpi=300, grayscale=True), 1):
            im.save(f"{raw_dir}/{doc_id}_p{i}.png")
        raws = sorted(glob.glob(f"{raw_dir}/{doc_id}_p*.png"))
    for rp in raws:
        p = int(re.search(r"_p(\d+)\.png$", rp).group(1))
        pp = f"{work}/{variant}/{doc_id}_p{p}.png"
        meta = pp + ".json"
        if not os.path.exists(pp):
            os.makedirs(os.path.dirname(pp), exist_ok=True)
            g = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
            t = time.time(); img, ang = preprocess(g, variant); dt = time.time() - t
            cv2.imwrite(pp, img); json.dump({"skew": ang, "secs": dt}, open(meta, "w"))
        m = json.load(open(meta))
        out.append((p, pp, m["skew"], m["secs"]))
    return out


# ------------------------------------------------------------------ OCR engines (each returns text, mean confidence in [0,1])
class TesseractEngine:
    name = "Tesseract 5 (tha+eng)"
    def __init__(self):
        import pytesseract; self.pt = pytesseract
    def __call__(self, path):
        d = self.pt.image_to_data(path, lang="tha+eng", config="--psm 4", output_type=self.pt.Output.DICT)
        lines = defaultdict(list); confs = []
        for i, w in enumerate(d["text"]):
            c = float(d["conf"][i])
            if c >= 0 and w.strip():
                lines[(d["block_num"][i], d["par_num"][i], d["line_num"][i])].append(w); confs.append(c / 100)
        text = "\n".join(" ".join(v) for _, v in sorted(lines.items()))
        return text, float(np.mean(confs)) if confs else 0.0


class EasyOCREngine:
    name = "EasyOCR"
    def __init__(self, gpu=True):
        import easyocr; self.r = easyocr.Reader(["th", "en"], gpu=gpu, verbose=False)
    def __call__(self, path):
        res = self.r.readtext(path, detail=1, paragraph=False)
        res = sorted(res, key=lambda x: (round(min(p[1] for p in x[0]) / 40), min(p[0] for p in x[0])))
        lines, cur, last = [], [], None
        for box, txt, conf in res:
            y = round(min(p[1] for p in box) / 40)
            if last is not None and y != last:
                lines.append(" ".join(cur)); cur = []
            cur.append(txt); last = y
        if cur: lines.append(" ".join(cur))
        return "\n".join(lines), float(np.mean([c for _, _, c in res])) if res else 0.0


class PaddleEngine:
    name = "PaddleOCR"
    def __init__(self):
        from paddleocr import PaddleOCR
        try:  # PaddleOCR 3.x
            self.o = PaddleOCR(lang="th", use_doc_orientation_classify=False, use_doc_unwarping=False,
                               use_textline_orientation=False); self.v3 = True
        except TypeError:  # 2.x
            self.o = PaddleOCR(lang="th", use_angle_cls=False, show_log=False); self.v3 = False
    def __call__(self, path):
        if self.v3:
            texts, scores = [], []
            for r in self.o.predict(path):
                texts += list(r["rec_texts"]); scores += list(r["rec_scores"])
        else:
            res = self.o.ocr(path, cls=False)[0] or []
            texts = [x[1][0] for x in res]; scores = [x[1][1] for x in res]
        return "\n".join(texts), float(np.mean(scores)) if scores else 0.0


class BatchEngine:
    """Runs an external OCR worker over a batch of images: cmd + [list.json, out.json].
    Used for tesseract.js (Node.js) and PaddleOCR (separate Python venv, avoids dependency clashes)."""
    def __init__(self, name, cmd, workdir, batch_size=25):
        self.name, self.cmd, self.dir, self.batch_size = name, cmd, workdir, batch_size
        os.makedirs(workdir, exist_ok=True)
    def batch(self, paths):
        lst = f"{self.dir}/list.json"; outp = f"{self.dir}/out.json"
        json.dump(paths, open(lst, "w"))
        subprocess.run(self.cmd + [lst, outp], check=True, cwd=self.dir)
        return json.load(open(outp, encoding="utf-8"))  # {path: [text, conf, secs]}


class CloudVisionEngine:
    name = "Google Cloud Vision"
    def __init__(self, api_key):
        self.key = api_key
    def __call__(self, path):
        import base64, requests
        body = {"requests": [{"image": {"content": base64.b64encode(open(path, "rb").read()).decode()},
                              "features": [{"type": "DOCUMENT_TEXT_DETECTION"}], "imageContext": {"languageHints": ["th", "en"]}}]}
        r = requests.post(f"https://vision.googleapis.com/v1/images:annotate?key={self.key}", json=body, timeout=120).json()
        a = r["responses"][0].get("fullTextAnnotation", {})
        confs = [b.get("confidence", 0) for p in a.get("pages", []) for b in p.get("blocks", [])]
        return a.get("text", ""), float(np.mean(confs)) if confs else 0.0


def run_ocr(engines, doc_ids, variants, corpus, work, ckpt, log=print):
    """engines: dict name->engine. variants: dict name->list of variants. Appends rows to ckpt."""
    done = {(r["doc"], r["page"], r["engine"], r["variant"]) for r in jl_read(ckpt)}
    for name, eng in engines.items():
        for v in variants[name]:
            todo = []
            for d in doc_ids:
                for p, path, skew, psecs in page_images(corpus, work, d, v):
                    if (d, p, name, v) not in done:
                        todo.append((d, p, path, skew, psecs))
            if not todo:
                continue
            log(f"OCR {name} / {v}: {len(todo)} pages")
            if hasattr(eng, "batch"):
                bs = getattr(eng, "batch_size", 25)
                for i in range(0, len(todo), bs):
                    chunk = todo[i:i + bs]
                    res = eng.batch([t[2] for t in chunk])
                    for d, p, path, skew, psecs in chunk:
                        txt, conf, secs = res[path]
                        jl_append(ckpt, {"doc": d, "page": p, "engine": name, "variant": v, "text": txt, "conf": conf,
                                         "secs": secs + psecs, "skew": skew})
            else:
                for k, (d, p, path, skew, psecs) in enumerate(todo):
                    t = time.time()
                    try:
                        txt, conf = eng(path)
                    except Exception as e:  # keep going; record the failure
                        txt, conf = "", 0.0; log(f"  {name} failed on {d} p{p}: {e}")
                    jl_append(ckpt, {"doc": d, "page": p, "engine": name, "variant": v, "text": txt, "conf": conf,
                                     "secs": time.time() - t + psecs, "skew": skew})
                    if k % 50 == 0:
                        log(f"  {k}/{len(todo)}")


def ocr_table(ckpt, corpus, doc_ids, tokenize):
    """Mean CER/WER/secs per (engine, variant) over the given docs."""
    rows = defaultdict(lambda: {"cer": [], "wer": [], "secs": [], "conf": []})
    for r in jl_read(ckpt):
        if r["doc"] not in doc_ids:
            continue
        ref = open(f"{corpus}/gt/{r['doc']}_p{r['page']}.txt", encoding="utf-8").read()
        k = (r["engine"], r["variant"])
        rows[k]["cer"].append(cer(ref, r["text"])); rows[k]["wer"].append(wer(ref, r["text"], tokenize))
        rows[k]["secs"].append(r["secs"]); rows[k]["conf"].append(r["conf"])
    return {k: {m: float(np.mean(v)) for m, v in d.items()} | {"n_pages": len(d["cer"])} for k, d in rows.items()}


def doc_text(ckpt, engine, variant):
    pages = defaultdict(dict); conf = defaultdict(list); secs = defaultdict(float)
    for r in jl_read(ckpt):
        if r["engine"] == engine and r["variant"] == variant:
            pages[r["doc"]][r["page"]] = r["text"]; conf[r["doc"]].append(r["conf"]); secs[r["doc"]] += r["secs"]
    return ({d: "\n".join(p[k] for k in sorted(p)) for d, p in pages.items()},
            {d: float(np.mean(c)) for d, c in conf.items()}, dict(secs))


# ------------------------------------------------------------------ retrieval
class Retriever:
    def __init__(self, texts, model="intfloat/multilingual-e5-small"):
        self.ids = list(texts)
        try:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(model)
            self.E = self.m.encode(["passage: " + texts[i][:2000] for i in self.ids], normalize_embeddings=True)
            self.kind = model
        except Exception as e:  # offline fallback
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.m = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            self.E = self.m.fit_transform([texts[i] for i in self.ids]); self.kind = "tfidf-char"
            print("embedding fallback:", e)
    def topk(self, text, k=4):
        if self.kind == "tfidf-char":
            q = self.m.transform([text]); s = (self.E @ q.T).toarray().ravel()
        else:
            q = self.m.encode(["query: " + text[:2000]], normalize_embeddings=True)[0]; s = self.E @ q
        idx = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in idx]


# ------------------------------------------------------------------ LLM
LABEL_TH = {
    "academic_services": "บริการวิชาการ: ให้ความรู้/คำปรึกษา/เป็นวิทยากรหรือกรรมการแก่หน่วยงานหรือชุมชนภายนอก",
    "arts_culture": "ทำนุบำรุงศิลปวัฒนธรรม: ประเพณี ศาสนา ศิลปะ ภูมิปัญญาท้องถิ่น",
    "scholarly_work": "งานวิชาการ/วิจัย: วิจัย ตีพิมพ์ พิจารณาบทความ กรรมการสอบวิทยานิพนธ์ พัฒนาหลักสูตร",
    "student_development": "พัฒนานักศึกษา: กิจกรรม ค่าย การแข่งขัน ที่ปรึกษาชมรม นิเทศสหกิจศึกษา ทุนนักศึกษา",
    "miscellaneous": "งานอื่น ๆ: งานบริหาร/ธุรการ เช่น ตรวจรับพัสดุ คุมสอบ ประชุม เวร การเลือกตั้ง",
}
SYSTEM = ("You classify Thai university official memoranda by the workload category of the lecturer named in them. "
          "A memo can belong to more than one category; choose every category that the described activity genuinely "
          "involves, and no others. Categories:\n" + "\n".join(f"- {k}: {v}" for k, v in LABEL_TH.items()) +
          "\nAlso extract doc_number (after 'ที่'), doc_date (Gregorian ISO yyyy-mm-dd; Thai year minus 543), "
          "sender (the issuing unit after 'ส่วนราชการ' or the letterhead), and subject (after 'เรื่อง'). "
          "Personal data has been replaced by tags such as [NAME_1]; keep tags as they are. "
          "Answer with JSON only: {\"labels\": [...], \"doc_number\": \"\", \"doc_date\": \"\", \"sender\": \"\", \"subject\": \"\"}.")
SCHEMA = {"type": "object", "properties": {"labels": {"type": "array", "items": {"type": "string", "enum": LABELS}},
          "doc_number": {"type": "string"}, "doc_date": {"type": "string"}, "sender": {"type": "string"},
          "subject": {"type": "string"}}, "required": ["labels", "doc_number", "doc_date", "sender", "subject"]}


def build_messages(text, demos=None):
    msgs = [{"role": "system", "content": SYSTEM}]
    for dtext, dans in (demos or []):
        msgs.append({"role": "user", "content": "เอกสาร:\n" + dtext[:1200]})
        msgs.append({"role": "assistant", "content": json.dumps(dans, ensure_ascii=False)})
    msgs.append({"role": "user", "content": "เอกสาร:\n" + text[:2500]})
    return msgs


def parse_answer(s):
    m = re.search(r"\{.*\}", s or "", re.S)
    if not m:
        return None
    try:
        a = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    labs = [l for l in a.get("labels", []) if l in LABELS]
    if not labs:
        return None
    a["labels"] = sorted(set(labs))
    return a


def ollama_chat(messages, temperature, seed, model="gpt-oss:20b", host="http://localhost:11434", think="low"):
    import requests
    body = {"model": model, "messages": messages, "stream": False, "format": SCHEMA, "think": think,
            "options": {"temperature": temperature, "seed": seed, "num_ctx": 8192, "num_predict": 1024}}
    t = time.time()
    r = requests.post(f"{host}/api/chat", json=body, timeout=600)
    if r.status_code != 200:  # older servers: retry without schema/think
        body.pop("think", None); body["format"] = "json"
        r = requests.post(f"{host}/api/chat", json=body, timeout=600)
    j = r.json()
    return j.get("message", {}).get("content", ""), time.time() - t, j.get("prompt_eval_count", 0), j.get("eval_count", 0)


def ask(messages, temperature, seed, chat):
    for attempt in range(2):
        content, secs, ti, to = chat(messages, temperature, seed + 1000 * attempt)
        a = parse_answer(content)
        if a:
            return a, secs, ti, to, attempt
    return {"labels": [], "doc_number": "", "doc_date": "", "sender": "", "subject": ""}, secs, ti, to, 2


def run_llm(doc_ids, red_text, labels, retriever, train_answers, ckpt, chat, K=5, T=0.5, k=4, workers=5, log=print):
    from concurrent.futures import ThreadPoolExecutor
    done = {(r["doc"], r["cond"], r["sample"]) for r in jl_read(ckpt)}
    for n, d in enumerate(doc_ids):
        demos_ids = retriever.topk(red_text[d], k)
        demos = [(red_text[i], train_answers[i]) for i, _ in demos_ids]
        jobs = [("ZS", 0, build_messages(red_text[d]), 0.0), ("RAG", 0, build_messages(red_text[d], demos), 0.0)]
        jobs += [("SC", s, build_messages(red_text[d], demos), T) for s in range(K)]
        jobs = [j for j in jobs if (d, j[0], j[1]) not in done]
        if not jobs:
            continue
        def go(j):
            cond, s, msgs, temp = j
            a, secs, ti, to, retries = ask(msgs, temp, 2026 + s, chat)
            return {"doc": d, "cond": cond, "sample": s, "answer": a, "secs": secs, "tok_in": ti, "tok_out": to,
                    "retries": retries, "demos": [i for i, _ in demos_ids]}
        with ThreadPoolExecutor(workers) as ex:
            for row in ex.map(go, jobs):
                jl_append(ckpt, row)
        if n % 10 == 0:
            log(f"LLM {n + 1}/{len(doc_ids)}")


# ------------------------------------------------------------------ evaluation tables
def vec(labs):
    return [int(l in labs) for l in LABELS]


def collect_llm(ckpt):
    R = defaultdict(dict)
    for r in jl_read(ckpt):
        R[r["doc"]][(r["cond"], r["sample"])] = r
    return R


def predictions(R, d, K=5):
    zs = frozenset(R[d][("ZS", 0)]["answer"]["labels"])
    rag = frozenset(R[d][("RAG", 0)]["answer"]["labels"])
    samples = [frozenset(R[d][("SC", s)]["answer"]["labels"]) for s in range(K)]
    maj, sc = self_consistency(samples, K)
    sc5_fixed = maj if maj is not None else frozenset()   # SC = 0 rule: no label is asserted
    sc5_pass0 = maj if maj is not None else samples[0]    # legacy fallback
    return {"ZS": zs, "RAG": rag, "RAG+SC5": sc5_fixed, "RAG+SC5 (pass[0] fallback)": sc5_pass0}, sc, maj


def norm_field(f, s):
    s = norm(str(s or ""))
    s = re.sub(r"\s+", "", s)
    if f == "doc_number":
        s = s.replace("ที่", "", 1) if s.startswith("ที่") else s
    return s


def las_score(pred_set, demo_ids, labels):
    if not pred_set or not demo_ids:
        return 0.0
    return float(np.mean([bool(set(l for l in LABELS if labels[i][l] == "1") & set(pred_set)) for i in demo_ids]))


def make_tables(corpus, out, labels, split, ocr_ckpt, llm_ckpt, pipeline_engine, pipeline_variant, chosen_variant,
                pii_gold, tokenize, red_text_demos, prices, t_rev_list=(30, 60, 120), K=5, log=print):
    test = sorted(d for d, s in split.items() if s == "test")
    val = sorted(d for d, s in split.items() if s == "val")
    # ---- Table VII: OCR on test pages (chosen preprocessing variant per engine)
    ot = ocr_table(ocr_ckpt, corpus, set(test), tokenize)
    t7 = []
    for (eng, var), m in sorted(ot.items()):
        if chosen_variant.get(eng) == var:
            t7.append({"engine": eng, "preprocessing": var, "CER": round(m["cer"], 4), "WER": round(m["wer"], 4),
                       "s_per_page": round(m["secs"], 2), "mean_conf": round(m["conf"], 3), "pages": m["n_pages"]})
    write_csv(f"{out}/table_VII_ocr.csv", t7)
    # ---- deskew residuals (page 1, pipeline variant, all docs that were preprocessed)
    res = []
    for r in jl_read(ocr_ckpt):
        if r["engine"] == pipeline_engine and r["variant"] == pipeline_variant and r["page"] == 1:
            true = float(labels[r["doc"]]["skew_deg"]); res.append(abs(true + r["skew"]))
    if res:
        write_csv(f"{out}/deskew.csv", [{"pages": len(res), "mean_residual_deg": round(float(np.mean(res)), 3),
                  "p95_residual_deg": round(float(np.percentile(res, 95)), 3), "max_residual_deg": round(float(np.max(res)), 3)}])
    # ---- PII on OCR text of test docs
    texts, conf, ocr_secs = doc_text(ocr_ckpt, pipeline_engine, pipeline_variant)
    prow = []
    for name, fn in [("Baseline (\\b regex)", redact_baseline), ("v2 (lookaround + checksum + bounded names)", redact_v2)]:
        P = L = K_ = D_ = 0; by = Counter()
        for d in test:
            r = pii_eval(texts[d], pii_gold[d], fn)
            P += r["present"]; L += r["leaked"]; K_ += r["keep_docno"]; D_ += r["decoy_kept"]
            for (t, leaked), v in r["by_type"].items():
                by[(t, "present")] += v; by[(t, "leaked")] += v if leaked else 0
        prow.append({"version": name, "entities_legible": P, "leaked": L, "recall": round(1 - L / max(1, P), 4),
                     "leak_free_docs": None, "keep_docno": f"{K_}/{len(test)}", "decoy_13digit_kept": f"{D_}/{len(test)}",
                     **{f"recall_{t}": round(1 - by[(t, 'leaked')] / max(1, by[(t, 'present')]), 4) for t in ["NAME", "CID", "PHONE", "EMAIL"]}})
        prow[-1]["leak_free_docs"] = f"{sum(pii_eval(texts[d], pii_gold[d], fn)['leaked'] == 0 for d in test)}/{len(test)}"
    write_csv(f"{out}/table_IV_pii_on_ocr.csv", prow)
    # ---- Table VIII: classification
    R = collect_llm(llm_ckpt)
    conds = ["ZS", "RAG", "RAG+SC5", "RAG+SC5 (pass[0] fallback)"]
    Y = [labels[d]["y"] for d in test]
    preds = {d: predictions(R, d, K) for d in test + val if d in R and len(R[d]) >= K + 2}
    missing = [d for d in test if d not in preds]
    if missing:
        log(f"WARNING: {len(missing)} test docs lack complete LLM results; rerun the LLM cell")
    t8 = []
    correct = {}
    for c in conds:
        P_ = [vec(preds[d][0][c]) for d in test]
        m = ml_metrics(Y, P_)
        correct[c] = [preds[d][0][c] == frozenset(l for l in LABELS if labels[d][l] == "1") for d in test]
        p, lo, hi = wilson(sum(correct[c]), len(test))
        t8.append({"condition": c, **{k: round(v, 4) for k, v in m.items()}, "subset_acc_CI95": f"[{lo:.4f}, {hi:.4f}]"})
    write_csv(f"{out}/table_VIII_classification.csv", t8)
    mc = []
    for a, b in [("ZS", "RAG"), ("RAG", "RAG+SC5"), ("ZS", "RAG+SC5")]:
        bb = sum(x and not y for x, y in zip(correct[a], correct[b])); cc = sum(y and not x for x, y in zip(correct[a], correct[b]))
        mc.append({"A": a, "B": b, "n": len(test), "A_only_correct": bb, "B_only_correct": cc, "exact_mcnemar_p": round(mcnemar_exact(bb, cc), 4)})
    write_csv(f"{out}/mcnemar.csv", mc)
    # ---- Table IX: metadata (RAG condition, temperature 0)
    t9 = []
    for f in ["doc_number", "doc_date", "sender", "subject"]:
        ok = [norm_field(f, R[d][("RAG", 0)]["answer"].get(f, "")) == norm_field(f, labels[d][f]) for d in test if d in preds]
        t9.append({"field": f, "metric": "exact match (whitespace-insensitive)", "score": round(float(np.mean(ok)), 4), "n": len(ok)})
    write_csv(f"{out}/table_IX_metadata.csv", t9)
    # ---- router
    def feats(d):
        (pd_, sc, maj) = preds[d]
        demo_ids = R[d][("SC", 0)]["demos"]
        las = las_score(maj or frozenset(), demo_ids, labels)
        return conf.get(d, 0.0), las, sc, fcs(conf.get(d, 0.0), las, sc), pd_["RAG+SC5"] == frozenset(l for l in LABELS if labels[d][l] == "1")
    V = [feats(d) for d in val if d in preds]; Tt = [feats(d) for d in test if d in preds]
    t1, t2 = calibrate_thresholds([v[3] for v in V], [v[4] for v in V], target_acc=0.95)
    json.dump({"T1": t1, "T2": t2, "target_auto_subset_acc": 0.95, "n_val": len(V)}, open(f"{out}/router_calibration.json", "w"))
    llm_secs = {d: sum(R[d][("SC", s)]["secs"] for s in range(K)) / 1.0 for d in test if d in preds}
    t_auto = float(np.mean([ocr_secs.get(d, 0) + llm_secs[d] for d in llm_secs]))
    t10 = []
    acc_all = float(np.mean([correct["RAG+SC5 (pass[0] fallback)"][i] for i in range(len(test))]))
    t10.append({"setting": "No router (accept all, pass[0] fallback)", "T1": "-", "T2": "-", "coverage": 1.0, "auto_acc": round(acc_all, 4),
                "review": 0.0, "manual": 0.0, **{f"time_cut_Trev{t}": round(time_reduction(1.0, t_auto, t), 4) for t in t_rev_list}})
    for name, (a, b) in [("Fixed T1 = 45, T2 = 75", (45, 75)), ("Calibrated on validation", (t1, t2))]:
        routes = [route(x[3], a, b) for x in Tt]
        auto = [x[4] for x, r in zip(Tt, routes) if r == "auto"]
        cov = routes.count("auto") / len(Tt)
        t10.append({"setting": name, "T1": a, "T2": b, "coverage": round(cov, 4), "auto_acc": round(float(np.mean(auto)), 4) if auto else None,
                    "review": round(routes.count("review") / len(Tt), 4), "manual": round(routes.count("manual") / len(Tt), 4),
                    **{f"time_cut_Trev{t}": round(time_reduction(cov, t_auto, t), 4) for t in t_rev_list}})
    write_csv(f"{out}/table_X_routing.csv", t10)
    write_csv(f"{out}/router_features_test.csv", [{"doc": d, "OCS": round(x[0], 4), "LAS": round(x[1], 4), "SC": x[2], "FCS": round(x[3], 2),
              "correct": int(x[4])} for d, x in zip([d for d in test if d in preds], Tt)])
    # ---- Table V Monte Carlo and Table VI cost
    write_csv(f"{out}/table_V_montecarlo.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in simulate_router(p).items()}
                                                 for p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]])
    toks = [R[d][(c, s)] for d in test if d in preds for (c, s) in R[d]]
    tin = {c: float(np.mean([r["tok_in"] for r in toks if r["cond"] == c])) for c in ["ZS", "RAG", "SC"]}
    tout = {c: float(np.mean([r["tok_out"] for r in toks if r["cond"] == c])) for c in ["ZS", "RAG", "SC"]}
    t6 = []
    for model, (pi, po, pc) in prices.items():
        t6.append({"model": model, "ZS": round(cost_per_1000(pi, po, tin["ZS"], tout["ZS"]), 2),
                   "RAG": round(cost_per_1000(pi, po, tin["RAG"], tout["RAG"]), 2),
                   "RAG+SC5": round(cost_per_1000(pi, po, tin["SC"], tout["SC"], K=K), 2),
                   "RAG+SC5_cache": round(cost_per_1000(pi, po, tin["SC"], tout["SC"], K=K, p_cached=pc), 2) if pc else None,
                   "RAG+SC5_batch": round(cost_per_1000(pi, po, tin["SC"], tout["SC"], K=K, batch=True), 2),
                   "corpus_300_RAG+SC5": round(0.3 * cost_per_1000(pi, po, tin["SC"], tout["SC"], K=K), 2)})
    write_csv(f"{out}/table_VI_cost_measured_tokens.csv", t6)
    write_csv(f"{out}/run_summary.csv", [{"n_docs": len(labels), "n_test": len(test), "n_val": len(val), "pipeline_engine": pipeline_engine,
              "pipeline_variant": pipeline_variant, "T_auto_s": round(t_auto, 2), "mean_tok_in_ZS": round(tin["ZS"]), "mean_tok_in_RAG": round(tin["RAG"]),
              "mean_tok_out": round(tout["SC"]), "llm_parse_failures": sum(r["retries"] == 2 for r in toks)}])
    log("tables written to " + out)
