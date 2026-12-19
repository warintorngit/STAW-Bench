import json
J = json.load(open('/content/shift_out/results_shift.json'))
r = lambda x: round(x, 3) if isinstance(x, float) else x
out = {"ocr": J["ocr"], "pii": {s: {k: {kk: r(vv) for kk, vv in v.items() if kk != "recall_by_type"} | {"by_type": {t: r(z) for t, z in v["recall_by_type"].items()}} for k, v in d.items()} for s, d in J["pii"].items()}}
for m, M in J["models"].items():
    o = {"docs": M["complete_docs"], "retry": r(M["parse_retry_rate"]), "tok": {k: round(v) for k, v in M["tokens"].items()}, "spc": {k: r(v) for k, v in M["secs_per_call"].items()}}
    for s, S in M["subsets"].items():
        q = {c: [r(S[c]["subset_acc"]), r(S[c]["ci"][0]), r(S[c]["ci"][1]), r(S[c]["macro_f1"])] for c in ["ZS", "RAG", "SC3", "SC5"]}
        q["f1RAG"] = [r(S["RAG"]["f1_" + l]) for l in ["academic_services", "arts_culture", "scholarly_work", "student_development", "miscellaneous"]]
        q["f1SC5"] = [r(S["SC5"]["f1_" + l]) for l in ["academic_services", "arts_culture", "scholarly_work", "student_development", "miscellaneous"]]
        q["mc"] = {k: [v["a_only"], v["b_only"], r(v["p"])] for k, v in S["mcnemar"].items()}
        q["nomaj"] = r(S["no_majority_rate"]); q["unan"] = r(S["unanimous_rate"])
        q["meta"] = {k: r(v) for k, v in S["metadata"].items()}
        q["sel"] = {k: ([r(v["AURC"]), r(v.get("acc@80", 0)), r(v.get("acc@50", 0))] if isinstance(v, dict) else r(v)) for k, v in S["selective"].items()}
        for key in ["by_layout", "by_phenomenon"]:
            if key in S:
                q[key] = {k: [v["n"], r(v["ZS"]), r(v["RAG"]), r(v["SC5"]), r(v["doc_number"]), r(v["sender"])] for k, v in S[key].items()}
        o[s] = q
    if "router" in M:
        o["router"] = {"thr": M["router"]["thresholds"]} | {n: {s: [r(v["coverage"]), r(v["auto_acc"]) if v["auto_acc"] is not None else None, r(v["review"]), r(v["manual"]), v["auto_errors"]] for s, v in M["router"][n].items()} for n in ["fixed_45_75", "calibrated"]}
    out[m] = o
out["cross"] = {k: [v["a_only"], v["b_only"], r(v["p"])] for k, v in J.get("cross", {}).items()}
out["ensemble"] = J.get("ensemble")
s = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
open('/content/shift_out/compact.json', 'w').write(s)
print("EXPSTART", len(s)); print(s); print("EXPEND")
# extra paired tests (RAG and SC5) between selected model pairs, from per-document files
import glob, os, math
def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
P = {os.path.basename(f)[7:-5]: json.load(open(f)) for f in glob.glob('/content/shift_out/perdoc_*.json')}
S = json.load(open('/content/shift_out/sets.json'))
pairs = [("scb10x_typhoon2.1-gemma3-12b_nofmt", "gemma3_12b_nofmt"), ("gemma3_12b", "gemma3_12b_nofmt"), ("qwen3_14b", "gpt-oss_20b"), ("qwen3_14b", "gemma3_12b")]
ex = {}
for a, b in pairs:
    if a in P and b in P:
        for s in ["ID", "OOT", "AMB"]:
            for c in ["RAG", "SC5"]:
                ids = [d for d in S[s] if d in P[a] and d in P[b]]
                ca = [sorted(P[a][d][c]) == sorted(P[a][d]["gold"]) for d in ids]; cb = [sorted(P[b][d][c]) == sorted(P[b][d]["gold"]) for d in ids]
                x = sum(p and not q for p, q in zip(ca, cb)); y = sum(q and not p for p, q in zip(ca, cb))
                ex[f"{a}|{b}|{s}|{c}"] = [x, y, round(mcn(x, y), 4)]
print("EXTRA", json.dumps(ex)); print("EXTRAEND")
