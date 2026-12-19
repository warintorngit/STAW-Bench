# Batch PaddleOCR worker, run inside its own venv: python paddle_ocr.py list.json out.json
import sys, json, time
from paddleocr import PaddleOCR
lst = json.load(open(sys.argv[1])); out = {}
try:
    o = PaddleOCR(lang="th", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False); v3 = True
except TypeError:
    o = PaddleOCR(lang="th", use_angle_cls=False, show_log=False); v3 = False
for p in lst:
    t = time.time()
    try:
        if v3:
            tx, sc = [], []
            for r in o.predict(p):
                tx += list(r["rec_texts"]); sc += [float(x) for x in r["rec_scores"]]
        else:
            res = o.ocr(p, cls=False)[0] or []
            tx = [x[1][0] for x in res]; sc = [float(x[1][1]) for x in res]
        out[p] = ["\n".join(tx), sum(sc) / len(sc) if sc else 0.0, time.time() - t]
    except Exception as e:
        out[p] = ["", 0.0, time.time() - t]; print("ERR", p, e, flush=True)
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
