# -*- coding: utf-8 -*-
"""Core, dependency-light components of the hybrid Thai workload classification framework.

Contents: text normalisation, CER/WER, image preprocessing, Thai PII redaction (baseline
and v2), self-consistency, 27-rule Mamdani router, multi-label metrics, exact McNemar,
Wilson interval, threshold calibration, Monte Carlo router simulation and cost model.
"""
import math, re, random, unicodedata
from collections import Counter
import numpy as np

LABELS = ["academic_services", "arts_culture", "scholarly_work", "student_development", "miscellaneous"]

# ------------------------------------------------------------------ text metrics
def norm(s):
    """NFC plus Thai-specific folding: nikhahit + sara aa -> sara am (common OCR output)."""
    s = unicodedata.normalize("NFC", s or "")
    return s.replace("\u0E4D\u0E32", "\u0E33").replace("\u0E4D \u0E32", "\u0E33")


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    r = re.sub(r"\s+", "", norm(ref)); h = re.sub(r"\s+", "", norm(hyp))
    return levenshtein(r, h) / max(1, len(r))


def wer(ref, hyp, tokenize):
    r = [t for t in tokenize(re.sub(r"\s+", "", norm(ref))) if t.strip()]
    h = [t for t in tokenize(re.sub(r"\s+", "", norm(hyp))) if t.strip()]
    return levenshtein(r, h) / max(1, len(r))


# ------------------------------------------------------------------ preprocessing
def estimate_skew(gray, max_angle=5.0):
    """Skew in degrees by projection-profile search (coarse 0.5 deg, fine 0.05 deg) on a 1/4-scale
    Otsu-binarised page: the angle whose row-sum profile has maximum variance aligns the text lines."""
    import cv2
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    th = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = th.shape
    def score(a):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(th, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return float(np.var(r.sum(1, dtype=np.float64)))
    coarse = np.arange(-max_angle, max_angle + 1e-9, 0.5)
    a0 = max(coarse, key=score)
    fine = np.arange(a0 - 0.5, a0 + 0.5 + 1e-9, 0.05)
    return float(max(fine, key=score))


def deskew(gray):
    import cv2
    ang = estimate_skew(gray)
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255), ang


def sauvola(gray, window=25, k=0.2, R=128):
    import cv2
    g = gray.astype(np.float64)
    m = cv2.boxFilter(g, -1, (window, window))
    s = np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (window, window)) - m * m, 0))
    t = m * (1 + k * (s / R - 1))
    return np.where(g > t, 255, 0).astype(np.uint8)


def preprocess(gray, variant="sauvola"):
    """variant in {'sauvola','clahe'}; returns (image, estimated_skew_deg)."""
    import cv2
    img, ang = deskew(gray)
    img = cv2.medianBlur(img, 3)
    if variant == "sauvola":
        img = sauvola(img)
    else:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return img, ang


# ------------------------------------------------------------------ PII redaction
TH = "\u0E01-\u0E4E"
TITLES = ["ผศ.ดร.", "รศ.ดร.", "ศ.ดร.", "นางสาว", "อาจารย์", "นาย", "นาง", "ดร.", "ผศ.", "รศ.", "ศ."]
# words that commonly follow a title but are not names
NOT_NAME_AFTER = {"นาย": r"ก(?:เทศมนตรี|องค์การ|สมาคม|รัฐมนตรี)|ทะเบียน|ช่าง|แพทย์|อำเภอ|ตรวจ|จ้าง|หน้า|ทุน|ประกัน",
                  "อาจารย์": r"ที่ปรึกษา|ผู้|นิเทศ|ประจำ|พิเศษ|ควบคุม|ใน|และ|จาก|ทุก|ภาย",
                  "นาง": r"สาว"}
STOP = r"(?=\s|$|[,.;:()\[\]\"'/]|เป็น|และ|ร่วม|ปฏิบัติ|ตำแหน่ง|ประธาน|กรรมการ|ผู้|ซึ่ง|ที่|ให้|เลข|จะ|ได้|ออก|เข้า|สังกัด|ณ)"


def _name_regex():
    parts = []
    for t in TITLES:
        neg = NOT_NAME_AFTER.get(t)
        guard = f"(?!{neg})" if neg else ""
        parts.append(re.escape(t) + r"\s?" + guard)
    return re.compile(r"(?:" + "|".join(parts) + r")" + f"[{TH}]{{2,15}}?" + r"\s+" + f"[{TH}]{{2,20}}?" + STOP)


NAME_V2 = _name_regex()
SEP = r"[-\s]{0,2}"
CID_V2 = re.compile(r"(?<![0-9])(\d" + SEP + r"\d{4}" + SEP + r"\d{5}" + SEP + r"\d{2}" + SEP + r"\d)(?![0-9])")
PHONE_V2 = re.compile(r"(?<![0-9])(0\d{1,2}" + SEP + r"\d{3}" + SEP + r"\d{3,4})(?![0-9])")
EMAIL_V2 = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
DOCNO = re.compile(r"(?:ที่\s*)?[" + TH + r"]{1,3}\.?\s?\d{2,4}(?:\.\d{1,3})?/\s?(?:ว\s?)?\d{1,4}")


def cid_valid(digits):
    d = [int(c) for c in digits]
    if len(d) != 13:
        return False
    return (11 - sum((13 - i) * d[i] for i in range(12)) % 11) % 10 == d[12]


def redact_v2(text):
    """Returns (redacted_text, mapping). Document numbers are protected first."""
    text = norm(text)
    protected = {}
    def _protect(m):
        k = f"\uE000{len(protected)}\uE001"; protected[k] = m.group(0); return k
    t = DOCNO.sub(_protect, text)
    mapping, cnt = {}, Counter()
    def _sub(kind):
        def f(m):
            s = m.group(0)
            if kind == "CID" and not cid_valid(re.sub(r"\D", "", s)):
                return s
            cnt[kind] += 1; tag = f"[{kind}_{cnt[kind]}]"; mapping[tag] = s; return tag
        return f
    t = EMAIL_V2.sub(_sub("EMAIL"), t)
    t = CID_V2.sub(_sub("CID"), t)
    t = PHONE_V2.sub(_sub("PHONE"), t)
    t = NAME_V2.sub(_sub("NAME"), t)
    for k, v in protected.items():
        t = t.replace(k, v)
    return t, mapping


def redact_baseline(text):
    """Word-boundary baseline (the original implementation)."""
    t = norm(text)
    t = re.sub(r"\b\d{13}\b", "[CID]", t)
    t = re.sub(r"\b0\d{8,9}\b", "[PHONE]", t)
    t = re.sub(r"\b[\w.]+@[\w.]+\b", "[EMAIL]", t)
    t = re.sub(r"\b(?:นาย|นางสาว|นาง|ดร\.|ผศ\.|รศ\.|ศ\.|อาจารย์)\s*\w+\s+\w+\b", "[NAME]", t)
    return t


def _entity_present(ent_type, ent_text, text):
    if ent_type in ("CID", "PHONE"):
        dig = re.sub(r"\D", "", ent_text)
        return dig in re.sub(r"\D", "", text) if len(dig) >= 9 else False
    if ent_type == "NAME":
        core = re.sub("^(?:" + "|".join(map(re.escape, TITLES)) + ")+", "", ent_text)
        first, *rest = core.split()
        last = rest[-1] if rest else ""
        return re.search(re.escape(first) + r"\s*" + re.escape(last), re.sub(r"\[[A-Z]+_?\d*\]", " ", text)) is not None
    return ent_text in text


def pii_eval(ocr_text, gold, redact_fn):
    """Leak-based evaluation on OCR text: only entities legible in the OCR text count."""
    red = redact_fn(ocr_text)
    red = red[0] if isinstance(red, tuple) else red
    present = [e for e in gold["entities"] if _entity_present(e["type"], e["text"], ocr_text)]
    leaked = [e for e in present if _entity_present(e["type"], e["text"], red)]
    keep_ok = all(re.sub(r"\s", "", k) in re.sub(r"\s", "", red) for k in gold["keep"]
                  if re.sub(r"\s", "", k) in re.sub(r"\s", "", ocr_text))
    decoy = gold.get("decoy_13digit")
    decoy_ok = (decoy is None) or (decoy not in re.sub(r"\D", "", ocr_text)) or (decoy in re.sub(r"\D", "", red))
    return {"present": len(present), "leaked": len(leaked), "keep_docno": keep_ok, "decoy_kept": decoy_ok,
            "by_type": Counter((e["type"], e in leaked) for e in present)}


# ------------------------------------------------------------------ self-consistency
def self_consistency(label_sets, K=None):
    """label_sets: list of K frozensets. Returns (majority_set or None, SC)."""
    K = K or len(label_sets)
    c = Counter(label_sets)
    best, m = c.most_common(1)[0]
    if m >= math.ceil((K + 1) / 2):
        return best, m / K
    return None, 0.0


# ------------------------------------------------------------------ Mamdani router
U = np.linspace(0, 100, 1001)
def trap(x, a, b, c, d):
    x = np.asarray(x, float)
    y = np.minimum((x - a) / (b - a) if b > a else np.where(x >= a, 1.0, 0.0),
                   (d - x) / (d - c) if d > c else np.where(x <= d, 1.0, 0.0))
    return np.clip(np.minimum(y, 1.0), 0.0, 1.0)
def tri(x, a, b, c):
    return trap(x, a, b, b, c)

MF_IN = {
    "OCS": {"L": (0, 0, .50, .70), "M": (.50, .75, .75, .90), "H": (.75, .90, 1, 1)},
    "LAS": {"L": (0, 0, .25, .50), "M": (.25, .50, .50, .75), "H": (.50, .75, 1, 1)},
    "SC":  {"L": (0, 0, .40, .60), "M": (.40, .70, .70, .90), "H": (.70, .90, 1, 1)},
}
MF_OUT = {"VL": (0, 0, 10, 25), "L": (15, 30, 30, 45), "M": (35, 50, 50, 65), "H": (55, 70, 70, 85), "VH": (75, 90, 100, 100)}
OUT_SETS = {k: trap(U, *v) for k, v in MF_OUT.items()}
PTS = {"L": 0, "M": 1, "H": 2}


def rule_consequent(o, l, s):
    if s == "L":
        return "VL"
    score = PTS[o] + PTS[l] + (1 if s == "M" else 2)
    return "VH" if score >= 6 else "H" if score == 5 else "M" if score >= 3 else "L"


RULES = [(o, l, s, rule_consequent(o, l, s)) for o in "LMH" for l in "LMH" for s in "LMH"]  # 27 rules


def fuzzify(name, x):
    return {k: float(trap(x, *v)) for k, v in MF_IN[name].items()}


def fcs(ocs, las, sc):
    fo, fl, fs = fuzzify("OCS", ocs), fuzzify("LAS", las), fuzzify("SC", sc)
    agg = np.zeros_like(U)
    for o, l, s, out in RULES:
        w = min(fo[o], fl[l], fs[s])
        if w > 0:
            agg = np.maximum(agg, np.minimum(w, OUT_SETS[out]))
    if agg.sum() == 0:
        return 0.0
    return float((U * agg).sum() / agg.sum())


def route(f, t1, t2):
    return "auto" if f >= t2 else "review" if f >= t1 else "manual"


def calibrate_thresholds(fcs_vals, correct, target_acc=0.95, min_auto=5):
    """T2: smallest threshold whose auto band reaches target subset accuracy (max coverage).
    T1: largest threshold <= T2 below which accuracy is <= 50 % (proposal not worth reviewing)."""
    f = np.asarray(fcs_vals); c = np.asarray(correct, bool)
    T2 = 100.0
    for t in np.arange(0, 100.5, 0.5):
        sel = f >= t
        if sel.sum() >= min_auto and c[sel].mean() >= target_acc:
            T2 = float(t); break
    T1 = 0.0
    for t in np.arange(0, T2 + 0.5, 0.5):
        sel = f < t
        if sel.sum() >= 1 and c[sel].mean() <= 0.5:
            T1 = float(t)
    return T1, T2


# ------------------------------------------------------------------ metrics and statistics
def ml_metrics(Y, P):
    Y, P = np.asarray(Y, int), np.asarray(P, int)
    subset = float((Y == P).all(1).mean())
    hamming = float((Y != P).mean())
    tp = (Y & P).sum(0); fp = ((1 - Y) & P).sum(0); fn = (Y & (1 - P)).sum(0)
    f1_l = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(1, 2 * tp + fp + fn), 1.0)
    micro = float(2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum()))
    s_tp = (Y & P).sum(1); s_den = Y.sum(1) + P.sum(1)
    sample = float(np.where(s_den > 0, 2 * s_tp / np.maximum(1, s_den), 1.0).mean())
    return {"subset_acc": subset, "sample_f1": sample, "macro_f1": float(f1_l.mean()), "micro_f1": micro,
            "hamming_loss": hamming, **{f"f1_{l}": float(v) for l, v in zip(LABELS, f1_l)}}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def wilson(x, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = x / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


# ------------------------------------------------------------------ Monte Carlo router simulation
def simulate_router(p_flip, runs=5000, K=5, ocs=0.90, las=0.80, n_alt=3, t1=45, t2=75, seed=2026):
    """Each of K samples returns the true label set with prob 1-p_flip, else one of n_alt plausible wrong sets."""
    rng = random.Random(seed)
    res = {"no_major": 0, "wrong_major": 0, "sc": [], "fcs": [], "auto": 0, "auto_wrong": 0, "lt_t2": 0, "lt_t1": 0}
    for _ in range(runs):
        samples = ["T" if rng.random() >= p_flip else f"W{rng.randrange(n_alt)}" for _ in range(K)]
        maj, sc = self_consistency(samples, K)
        f = fcs(ocs, las, sc)
        res["sc"].append(sc); res["fcs"].append(f)
        res["no_major"] += maj is None
        res["wrong_major"] += (maj is not None and maj != "T")
        res["lt_t2"] += f < t2; res["lt_t1"] += f < t1
        if f >= t2:
            res["auto"] += 1; res["auto_wrong"] += (maj != "T")
    n = runs
    return {"p_flip": p_flip, "no_majority": res["no_major"] / n, "wrong_majority": res["wrong_major"] / n,
            "mean_sc": float(np.mean(res["sc"])), "fcs_mean": float(np.mean(res["fcs"])), "fcs_sd": float(np.std(res["fcs"])),
            "fcs_lt_t2": res["lt_t2"] / n, "fcs_lt_t1": res["lt_t1"] / n, "coverage": res["auto"] / n,
            "auto_error": (res["auto_wrong"] / res["auto"]) if res["auto"] else float("nan")}


# ------------------------------------------------------------------ cost and time models
def cost_per_1000(p_in, p_out, I, O, K=1, p_cached=None, batch=False):
    if p_cached is None:
        c = K * (I * p_in + O * p_out)
    else:
        c = (I * p_in + O * p_out) + (K - 1) * (I * p_cached + O * p_out)
    c = 1000 * c / 1e6
    return c / 2 if batch else c


def time_reduction(coverage, t_auto, t_rev, t_manual=270.0):
    return 1 - (t_auto + (1 - coverage) * t_rev) / t_manual
