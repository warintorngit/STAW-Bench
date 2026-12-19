# -*- coding: utf-8 -*-
"""Analysis for STAW-Bench-Shift. Reads checkpoints in /content/shift_out and writes
results_shift.json and results_shift.txt (human-readable)."""
import os, sys, json, glob, re
from collections import defaultdict, Counter
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
from twb_pipeline import *

OUT = "/content/shift_out"; ALL = "/content/allc"
labels = load_labels(ALL)
S = json.load(open(f"{OUT}/sets.json"))
od = json.load(open(f"{OUT}/ocr_doc.json")); ocs = od["ocs"]; osecs = od["secs"]
gold_pii = {}
for c in ["c_id", "c_oot", "c_amb"]:
    for l in open(f"/content/{c}/pii_gold.jsonl", encoding="utf-8"):
        g = json.loads(l); gold_pii[g["doc_id"]] = g
SUBSETS = ["val", "ID", "OOT", "AMB"]
res = {"n": {s: len(S[s]) for s in SUBSETS}, "models": {}}
lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))

# ---------------------------------------------------------------- OCR and PII per subset
texts = {}
for r in jl_read(f"{OUT}/ocr.jsonl"):
    texts.setdefault(r["doc"], {})[r["page"]] = r
from pythainlp.tokenize import word_tokenize
tok = lambda s: word_tokenize(s, engine="newmm")
P("== OCR (Tesseract.js + Sauvola) and PII redaction per subset")
res["ocr"] = {}; res["pii"] = {}
for s in ["ID", "OOT", "AMB"]:
    c_, w_, n_ = [], [], 0
    for d in S[s]:
        for p, r in texts.get(d, {}).items():
            ref = open(f"{ALL}/gt/{d}_p{p}.txt", encoding="utf-8").read()
            c_.append(cer(ref, r["text"])); w_.append(wer(ref, r["text"], tok)); n_ += 1
    res["ocr"][s] = {"pages": n_, "CER": float(np.mean(c_)), "WER": float(np.mean(w_)),
                     "OCS_mean": float(np.mean([ocs[d] for d in S[s]]))}
    for name, fn in [("baseline", redact_baseline), ("v2", redact_v2)]:
        pres = leak = lf = 0; keep = dec = decn = 0; bt = Counter()
        for d in S[s]:
            txt = "\n".join(texts[d][p]["text"] for p in sorted(texts[d]))
            e = pii_eval(txt, gold_pii[d], fn)
            pres += e["present"]; leak += e["leaked"]; lf += e["leaked"] == 0; keep += e["keep_docno"]
            if gold_pii[d].get("decoy_13digit"):
                decn += 1; dec += e["decoy_kept"]
            bt.update(e["by_type"])
        types = sorted({t for t, _ in bt})
        res["pii"].setdefault(s, {})[name] = {
            "present": pres, "leaked": leak, "recall": 1 - leak / max(1, pres), "leak_free_docs": lf, "docs": len(S[s]),
            "docno_kept": keep, "decoys_kept": dec, "decoys": decn,
            "recall_by_type": {t: 1 - bt[(t, True)] / max(1, bt[(t, True)] + bt[(t, False)]) for t in types}}
    P(s, res["ocr"][s], "| PII v2", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["pii"][s]["v2"].items() if k != "recall_by_type"},
      {t: round(v, 3) for t, v in res["pii"][s]["v2"]["recall_by_type"].items()}, "| baseline recall", round(res["pii"][s]["baseline"]["recall"], 4))


# ---------------------------------------------------------------- per-model analysis
def gold_vec(d):
    return [int(labels[d][l] == "1") for l in LABELS]


def sc_major(samples, k):
    maj, sc = self_consistency(samples[:k], k)
    return (maj if maj is not None else frozenset()), sc, maj is not None


def aurc(scores, correct):
    o = np.argsort(-np.asarray(scores), kind="stable"); c = np.asarray(correct, float)[o]
    risks = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return float(risks.mean())


def sel_acc(scores, correct, cov):
    o = np.argsort(-np.asarray(scores), kind="stable"); c = np.asarray(correct, float)[o]
    n = max(1, int(round(cov * len(c))))
    return float(c[:n].mean())


for ck in sorted(glob.glob(f"{OUT}/llm_*.jsonl")):
    slug = os.path.basename(ck)[4:-6]
    R = collect_llm(ck)
    have = [d for d in R if ("ZS", 0) in R[d] and ("RAG", 0) in R[d] and all(("SC", s) in R[d] for s in range(5))]
    if not have:
        continue
    M = {"complete_docs": len(have), "subsets": {}}
    P(f"\n== MODEL {slug}  (complete docs {len(have)})")
    toks = defaultdict(list); secs = defaultdict(list); retries = 0; ncalls = 0
    per = {}
    for d in have:
        zs = frozenset(R[d][("ZS", 0)]["answer"]["labels"]); rag = frozenset(R[d][("RAG", 0)]["answer"]["labels"])
        samples = [frozenset(R[d][("SC", s)]["answer"]["labels"]) for s in range(5)]
        sc3, scv3, m3 = sc_major(samples, 3); sc5, scv5, m5 = sc_major(samples, 5)
        demos = R[d][("RAG", 0)]["demos"]
        las = las_score(sc5 if m5 else rag, demos, labels)
        g = frozenset(l for l in LABELS if labels[d][l] == "1")
        f = fcs(ocs[d], las, scv5)
        per[d] = {"ZS": zs, "RAG": rag, "SC3": sc3, "SC5": sc5, "maj5": m5, "sc": scv5, "las": las, "ocs": ocs[d], "fcs": f,
                  "gold": g, "n_distinct": len(set(samples)), "rag_meta": R[d][("RAG", 0)]["answer"]}
        for (cond, s_), r in R[d].items():
            toks[cond + "_in"].append(r["tok_in"]); toks[cond + "_out"].append(r["tok_out"]); secs[cond].append(r["secs"])
            retries += r["retries"] > 0; ncalls += 1
    M["tokens"] = {k: float(np.mean(v)) for k, v in toks.items()}; M["secs_per_call"] = {k: float(np.mean(v)) for k, v in secs.items()}
    M["parse_retry_rate"] = retries / max(1, ncalls)
    for s in SUBSETS:
        ids = [d for d in S[s] if d in per]
        if not ids:
            continue
        Y = [gold_vec(d) for d in ids]; sm = {"n": len(ids)}
        for cond in ["ZS", "RAG", "SC3", "SC5"]:
            Pm = [vec(per[d][cond]) for d in ids]
            m = ml_metrics(Y, Pm); x = sum(per[d][cond] == per[d]["gold"] for d in ids)
            p, lo, hi = wilson(x, len(ids)); m["ci"] = [lo, hi]; sm[cond] = m
        corr = {c: [per[d][c] == per[d]["gold"] for d in ids] for c in ["ZS", "RAG", "SC5"]}
        def mc(a, b):
            bb = sum(x and not y for x, y in zip(corr[a], corr[b])); cc = sum(y and not x for x, y in zip(corr[a], corr[b]))
            return {"a_only": bb, "b_only": cc, "p": mcnemar_exact(bb, cc)}
        sm["mcnemar"] = {"ZS_vs_RAG": mc("ZS", "RAG"), "RAG_vs_SC5": mc("RAG", "SC5")}
        sm["no_majority_rate"] = float(np.mean([not per[d]["maj5"] for d in ids]))
        sm["unanimous_rate"] = float(np.mean([per[d]["sc"] == 1.0 for d in ids]))
        # metadata (RAG answer)
        meta = {}
        for fld in ["doc_number", "doc_date", "sender", "subject"]:
            meta[fld] = float(np.mean([norm_field(fld, per[d]["rag_meta"].get(fld, "")) == norm_field(fld, labels[d][fld]) for d in ids]))
        sm["metadata"] = meta
        # breakdowns
        for key in ["layout", "phenomenon"]:
            grp = defaultdict(list)
            for d in ids:
                grp[labels[d][key]].append(d)
            sm["by_" + key] = {k: {"n": len(v), **{c: float(np.mean([per[d][c] == per[d]["gold"] for d in v])) for c in ["ZS", "RAG", "SC5"]},
                                   "doc_number": float(np.mean([norm_field("doc_number", per[d]["rag_meta"].get("doc_number", "")) == norm_field("doc_number", labels[d]["doc_number"]) for d in v])),
                                   "sender": float(np.mean([norm_field("sender", per[d]["rag_meta"].get("sender", "")) == norm_field("sender", labels[d]["sender"]) for d in v]))}
                               for k, v in sorted(grp.items())}
        # selective prediction on SC5 predictions
        c5 = [per[d]["SC5"] == per[d]["gold"] for d in ids]
        scores = {"FCS": [per[d]["fcs"] for d in ids], "SC": [per[d]["sc"] for d in ids],
                  "OCS": [per[d]["ocs"] for d in ids], "LAS": [per[d]["las"] for d in ids]}
        sel = {k: {"AURC": aurc(v, c5), "acc@80": sel_acc(v, c5, .8), "acc@50": sel_acc(v, c5, .5)} for k, v in scores.items()}
        orc = sorted(c5, reverse=True); sel["oracle"] = {"AURC": aurc(list(range(len(orc), 0, -1)), orc)}
        sel["full_coverage_acc"] = float(np.mean(c5))
        sm["selective"] = sel
        M["subsets"][s] = sm
    # router thresholds calibrated on val, applied to every subset
    vids = [d for d in S["val"] if d in per]
    if vids:
        T1, T2 = calibrate_thresholds([per[d]["fcs"] for d in vids], [per[d]["SC5"] == per[d]["gold"] for d in vids])
        M["router"] = {"thresholds": [T1, T2]}
        for name, (t1, t2) in [("fixed_45_75", (45, 75)), ("calibrated", (T1, T2))]:
            for s in ["val", "ID", "OOT", "AMB"]:
                ids = [d for d in S[s] if d in per]
                if not ids: continue
                rt = [route(per[d]["fcs"], t1, t2) for d in ids]
                auto = [d for d, r in zip(ids, rt) if r == "auto"]
                M["router"].setdefault(name, {})[s] = {
                    "coverage": len(auto) / len(ids), "auto_acc": float(np.mean([per[d]["SC5"] == per[d]["gold"] for d in auto])) if auto else None,
                    "review": sum(r == "review" for r in rt) / len(ids), "manual": sum(r == "manual" for r in rt) / len(ids),
                    "auto_errors": int(sum(per[d]["SC5"] != per[d]["gold"] for d in auto))}
    json.dump({d: {k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in x.items() if k != "rag_meta"} for d, x in per.items()},
              open(f"{OUT}/perdoc_{slug}.json", "w"), ensure_ascii=False)
    res["models"][slug] = M
    for s, sm in M["subsets"].items():
        P(f"[{s}] n={sm['n']}", " | ".join(f"{c} acc {sm[c]['subset_acc']:.3f} [{sm[c]['ci'][0]:.3f},{sm[c]['ci'][1]:.3f}] mF1 {sm[c]['macro_f1']:.3f}" for c in ["ZS", "RAG", "SC3", "SC5"]))
        P("   mcnemar", sm["mcnemar"], "| no-maj", round(sm["no_majority_rate"], 3), "| unanimous", round(sm["unanimous_rate"], 3))
        P("   meta", {k: round(v, 3) for k, v in sm["metadata"].items()})
        P("   selective", {k: {a: round(b, 4) for a, b in v.items()} if isinstance(v, dict) else round(v, 4) for k, v in sm["selective"].items()})
        for key in ["by_layout", "by_phenomenon"]:
            if len(sm[key]) > 1:
                P("   " + key, {k: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()} for k, v in sm[key].items()})
        P("   per-label F1 RAG", {l[:5]: round(sm["RAG"][f"f1_{l}"], 3) for l in LABELS}, "SC5", {l[:5]: round(sm["SC5"][f"f1_{l}"], 3) for l in LABELS})
    if "router" in M:
        P("   router", json.dumps(M["router"], ensure_ascii=False))
    P("   tokens", {k: round(v) for k, v in M["tokens"].items()}, "secs/call", {k: round(v, 2) for k, v in M["secs_per_call"].items()}, "retry", round(M["parse_retry_rate"], 4))

# ---------------------------------------------------------------- cross-model paired tests (RAG and SC5)
pd_ = {}
for f in glob.glob(f"{OUT}/perdoc_*.json"):
    pd_[os.path.basename(f)[7:-5]] = json.load(open(f))
ms = sorted(pd_)
res["cross"] = {}
P("\n== Cross-model McNemar (SC5)")
for i in range(len(ms)):
    for j in range(i + 1, len(ms)):
        a, b = ms[i], ms[j]
        for s in ["ID", "OOT", "AMB"]:
            ids = [d for d in S[s] if d in pd_[a] and d in pd_[b]]
            if not ids: continue
            ca = [pd_[a][d]["SC5"] == pd_[a][d]["gold"] for d in ids]; cb = [pd_[b][d]["SC5"] == pd_[b][d]["gold"] for d in ids]
            x = sum(p and not q for p, q in zip(ca, cb)); y = sum(q and not p for p, q in zip(ca, cb))
            res["cross"][f"{a}|{b}|{s}"] = {"a_only": x, "b_only": y, "p": mcnemar_exact(x, y)}
            P(a, "vs", b, s, x, y, round(mcnemar_exact(x, y), 4))
# majority vote across models (ensemble of SC5)
if len(ms) >= 3:
    P("\n== Cross-model majority ensemble (SC5 of each model)")
    res["ensemble"] = {}
    for s in ["ID", "OOT", "AMB"]:
        ids = [d for d in S[s] if all(d in pd_[m] for m in ms)]
        corr = []
        for d in ids:
            c = Counter(tuple(pd_[m][d]["SC5"]) for m in ms).most_common(1)[0]
            pred = c[0] if c[1] > len(ms) / 2 else ()
            corr.append(tuple(sorted(pred)) == tuple(sorted(pd_[ms[0]][d]["gold"])))
        res["ensemble"][s] = {"n": len(ids), "acc": float(np.mean(corr)) if corr else None}
        P(s, res["ensemble"][s])

json.dump(res, open(f"{OUT}/results_shift.json", "w"), ensure_ascii=False, indent=1, default=float)
open(f"{OUT}/results_shift.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
