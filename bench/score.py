import argparse, collections, glob, json, os, random, re, statistics

from core.common import (BUILD, DATA, MODELS, RESULTS, TYPE_HINT, doc_number, norm, normalize_answer, read_csv,
                         read_jsonl, w4a16_dir, write_csv)
from bench.judge import JUDGE_DIR, answer_text, prompt_set

GEN = f"{RESULTS}/gen"
EXT = f"{DATA}/extraction"
TEXT_FORMATS = {"word", "pdf_digital", "csv", "xlsx", "pptx"}
IMAGE_FORMATS = {"image", "pdf_scan"}
BOOT = 1000
DRAFT_VOCAB = 32000


def ci(values):
    # per-item scores -> mean, 2.5% and 97.5% bootstrap percentiles; "" when empty
    if not values:
        return "", "", ""
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(BOOT))
    return round(statistics.mean(values), 4), round(means[int(0.025 * BOOT)], 4), round(means[int(0.975 * BOOT) - 1], 4)


def avg(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else ""


def first_line(text):
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def refused(text):
    return "không đủ căn cứ" in norm(text)


def short_answer(row, text):
    # row, answer -> "đúng"/"sai" or a choice letter read from the first line, None if absent or free text
    line = norm(first_line(text))
    if row["type"] == "Đúng/Sai":
        m = re.search(r"không đúng|đúng|sai", line)
        return m and ("sai" if m[0] == "không đúng" else m[0])
    if row["type"] == "Trắc nghiệm":
        m = re.search(r"(?<!\w)([a-e])(?!\w)", line)
        return m and m[1]
    return None


def exact(row, text):
    # row, answer -> 1/0 for yes/no and multiple choice, None for free text
    if row["type"] not in TYPE_HINT:
        return None
    gold = short_answer(row, row["answer"])
    return int(gold is not None and short_answer(row, text) == gold)


def law_match(rest, law):
    # citation text after "Điều N", passage law -> True if it names that law by number or name
    num = doc_number(law)
    if num and doc_number(rest) == num:
        return True
    name = re.split(r",| số | của ", norm(law))[0].strip()
    return bool(name) and name in rest


def citation_scores(row, text):
    # row, answer -> share of citations found in the passages, share of gold articles cited; None if undefined
    cites = re.findall(r"điều\s+(\d+[a-zđ]?)([^;\n]*)", norm(text))

    def cites_passage(p):
        return any(a == str(p["article"]).lower() and law_match(rest, p["law"]) for a, rest in cites)

    in_ctx = sum(any(a == str(p["article"]).lower() and law_match(rest, p["law"]) for p in row["passages"])
                 for a, rest in cites)
    gold = [p for p in row["passages"] if p["id"] in row["gold"]]
    return (in_ctx / len(cites) if cites else None,
            sum(map(cites_passage, gold)) / len(gold) if gold else None)


def vietnamese_only(text):
    # answer -> 1 if every sentence with 20+ letters is detected as Vietnamese
    from fast_langdetect import detect
    for s in re.split(r"[.!?\n]+", text):
        if len(re.findall(r"\w", s)) >= 20:
            r = detect(s.strip())
            if (r[0] if isinstance(r, list) else r)["lang"] != "vi":
                return 0
    return 1


def gen_name(f):
    # results/gen file -> model, name without .jsonl
    name = os.path.basename(f)[:-6]
    return name.split("_")[0], name


def rag():
    out = []
    for f in sorted(glob.glob(f"{GEN}/*.jsonl")):
        key, name = gen_name(f)
        pset = prompt_set(f)
        if not pset or "_spec-" in name or "_decoder" in name:
            continue
        rows = {r["id"]: r for r in read_jsonl(f"{DATA}/prompts/{pset}.jsonl")}
        scores = {r["id"]: r for r in read_jsonl(f"{JUDGE_DIR}/{name}.jsonl")}
        items = []
        for g in read_jsonl(f):
            r, text, j = rows[g["id"]], answer_text(g["output"]), scores.get(g["id"], {})
            ex = exact(r, text)
            judged = j.get("correct") / 2 if j.get("correct") is not None and ex is None else None
            prec, rec = citation_scores(r, text)
            items.append({"correct": ex if ex is not None else judged, "exact": ex, "judged": judged,
                          "faithful": None if refused(text) else j.get("faithful"), "precision": prec,
                          "recall": rec, "refused": int(refused(text)), "vi": vietnamese_only(text),
                          "fail": int(g["finish"] == "length" or not text
                                      or (ex is not None and not refused(text) and short_answer(r, text) is None))})
        corr = [i["correct"] for i in items if i["correct"] is not None]
        mean, lo, hi = ci(corr)
        row = {"model": key, "set": pset, "variant": name.split(pset, 1)[1].lstrip("_"),
               "n": len(items), "scored": len(corr), "correctness": mean, "lo": lo, "hi": hi,
               "exact_acc": avg(i["exact"] for i in items), "judge_correct": avg(i["judged"] for i in items),
               "faithful": avg(i["faithful"] for i in items), "cite_precision": avg(i["precision"] for i in items),
               "cite_recall": avg(i["recall"] for i in items), "refusal_rate": avg(i["refused"] for i in items),
               "vietnamese_only": avg(i["vi"] for i in items), "parse_fail": avg(i["fail"] for i in items)}
        print(row)
        out.append(row)
    write_csv(f"{RESULTS}/rag_scores.csv", out)


def closed():
    gold = {r["id"]: r for r in read_jsonl(f"{DATA}/vlegal.jsonl")}
    out = []
    for f in sorted(glob.glob(f"{GEN}/*_vlegal.jsonl")):
        key, _ = gen_name(f)
        hits = collections.defaultdict(list)
        for g in read_jsonl(f):
            m = re.search(r"(?<![A-Za-z])([A-E])(?![a-z])", answer_text(g["output"]))
            ok = int(bool(m) and m[1] == gold[g["id"]]["gold"])
            hits[gold[g["id"]]["task"]].append(ok)
            hits["all"].append(ok)
        for task, v in sorted(hits.items()):
            mean, lo, hi = ci(v)
            out.append({"model": key, "task": task, "n": len(v), "accuracy": mean, "lo": lo, "hi": hi})
        print(f"{key}: closed-book VLegal accuracy {avg(hits['all'])}")
    write_csv(f"{RESULTS}/closed_scores.csv", out)


def parse_answer(text):
    # model output -> answer string or None for "not found"; 1 if the JSON could not be read, else 0
    for m in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            a = json.loads(m)["answer"]
            return (None if a is None else str(a)), 0
        except (ValueError, KeyError, TypeError):
            continue
    return "", 1


def token_f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    hit = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 2 * hit / (len(p) + len(g)) if p or g else 1.0


def extract():
    items = {it["id"]: it for it in read_jsonl(f"{EXT}/items.jsonl")}
    covered = {r["id"]: r["covered"] for r in read_jsonl(f"{EXT}/coverage.jsonl")}
    out = []
    for f in sorted(glob.glob(f"{GEN}/*_extract.jsonl")):
        key, _ = gen_name(f)
        scored = []
        for g in read_jsonl(f):
            it = items[g["id"]]
            pred, fail = parse_answer(g["output"])
            none = it["answer"] is None or it.get("answer_type") == "none"
            ok = int(pred is None) if none else int(pred is not None and normalize_answer(pred) == normalize_answer(it["answer"]))
            scored.append({**it, "ok": ok, "fail": fail, "none": none, "pred_none": pred is None,
                           "f1": token_f1(pred or "", it["answer"]) if it.get("answer_type") == "text" and not none else None,
                           "group": "images" if it["format"] in IMAGE_FORMATS else "text"})
        groups = {"all": scored}
        for s in scored:
            for g in (s["group"], s["format"], f"{s['format']}/{s['category']}"):
                groups.setdefault(g, []).append(s)
        groups["text, covered only"] = [s for s in scored if s["group"] == "text" and covered.get(s["id"], True)]
        for g, v in groups.items():
            mean, lo, hi = ci([s["ok"] for s in v])
            out.append({"model": key, "group": g, "n": len(v), "exact": mean, "lo": lo, "hi": hi,
                        "token_f1": avg(s["f1"] for s in v),
                        "not_found_correct": avg(s["pred_none"] for s in v if s["none"]),
                        "not_found_false": avg(s["pred_none"] for s in v if not s["none"]),
                        "json_fail": avg(s["fail"] for s in v)})
    write_csv(f"{RESULTS}/extract_scores.csv", out)
    print(f"wrote {RESULTS}/extract_scores.csv ({len(out)} rows)")


def same(a, b):
    # two results/gen names -> share of identical outputs on their shared ids
    A = {r["id"]: r["output"] for r in read_jsonl(f"{GEN}/{a}.jsonl")}
    B = {r["id"]: r["output"] for r in read_jsonl(f"{GEN}/{b}.jsonl")}
    ids = [i for i in A if i in B]
    row = {"a": a, "b": b, "compared": len(ids), "identical": avg(int(A[i] == B[i]) for i in ids)}
    path = f"{RESULTS}/same.csv"
    write_csv(path, [r for r in read_csv(path) if (r["a"], r["b"]) != (a, b)] + [row])
    print(row)


def coverage(key):
    # share of the final model's test output tokens inside the 32K draft vocabulary
    import torch
    from transformers import AutoTokenizer
    freq = torch.load(f"{BUILD}/drafter/{key}/data/token_freq.pt")
    if isinstance(freq, dict):
        draft = set(sorted(freq, key=lambda t: -freq[t])[:DRAFT_VOCAB])
    else:
        draft = set(torch.as_tensor(freq).topk(DRAFT_VOCAB).indices.tolist())
    tok = AutoTokenizer.from_pretrained(w4a16_dir(key, key == "step3"))
    ids = [t for g in read_jsonl(f"{GEN}/{key}_test_c1.jsonl")
           for t in tok(g["output"], add_special_tokens=False)["input_ids"]]
    print(f"{key}: {avg(int(int(t) in draft) for t in ids)} of {len(ids)} test output tokens are in the draft vocab")


def fmt(row, mean="correctness"):
    # score row -> "71.2 [68.0, 74.1]" in percent
    if not row or row[mean] == "":
        return ""
    return f"{100 * float(row[mean]):.1f} [{100 * float(row['lo']):.1f}, {100 * float(row['hi']):.1f}]"


def tok_s(key):
    # speed rows -> "no drafter -> main drafter at its best k" output tok/s, one request at a time
    rows = read_csv(f"{RESULTS}/speed/{key}.csv")
    base = [float(r["tok_s"]) for r in rows if r["drafter"] == "none"]
    spec = [float(r["tok_s"]) for r in rows if r["drafter"] == MODELS[key]["main_drafter"]]
    return f"{max(base):.0f} → {max(spec):.0f}" if base and spec else ""


def table():
    rag_rows = read_csv(f"{RESULTS}/rag_scores.csv")
    ext_rows = read_csv(f"{RESULTS}/extract_scores.csv")

    def find(rows, **kw):
        return next((r for r in rows if all(r.get(k) == v for k, v in kw.items())), None)

    lines = ["| Model | Correctness (%) | Extraction, text files (%) | Extraction, images & scans (%) | "
             "Tok/s: no drafter → drafter |",
             "|---|---|---|---|---|"]
    for key, m in MODELS.items():
        cells = [fmt(find(rag_rows, model=key, set="test_c1", variant=""))]
        cells += [fmt(find(ext_rows, model=key, group=g), "exact") for g in ("text", "images")]
        cells.append(tok_s(key))
        lines.append(f"| {m['hf'].split('/')[-1]} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + ("\n\nFinal model only: QLoRA merged, W4A16. 95% bootstrap CI in brackets. "
                               "Speed: one RTX 3090, one request at a time, best k.\n")
    open(f"{RESULTS}/final_table.md", "w", encoding="utf-8").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description="metrics, bootstrap CIs, checks and the final table")
    ap.add_argument("cmd", choices=["rag", "closed", "extract", "same", "coverage", "table"])
    ap.add_argument("names", nargs="*", help="same: two results/gen names (without .jsonl)")
    ap.add_argument("--model", choices=list(MODELS))
    args = ap.parse_args()
    if args.cmd == "same":
        same(*args.names)
    elif args.cmd == "coverage":
        coverage(args.model)
    else:
        {"rag": rag, "closed": closed, "extract": extract, "table": table}[args.cmd]()


if __name__ == "__main__":
    main()
