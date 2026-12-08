import argparse, ast, collections, json, os, random, re

from core.common import DATA, doc_key, hub_file, norm, read_jsonl, write_jsonl

ALQAC = "nguyenlab/ALQAC"
YEARS = ["ALQAC_2023", "ALQAC_2024", "ALQAC_2025"]
ALQAC_FILES = {"train": ["train.json"], "test": ["public_test_GOLD.json", "private_test_GOLD.json"]}
THANGVIP = "thangvip/vietnamese-legal-qa"
VLEGAL = "CMC-OPENAI/VLegal-Bench"
VLEGAL_TASKS = ["1.3/1_3", "1.4/1_4", "1.5/1_5", "3.1/3_1"]  # closed-book, single-letter answers
VLEGAL_PER_TASK = 300
VAL_LAW_SHARE = 0.05
VAL_MAX = 300
TRAIN_MAX = 12000
SAME_LAW = 3  # a thangvip law sharing this many articles with a test law is the same document
FRESH = f"{DATA}/fresh_law.jsonl"


def read_any(path):
    # .json or .jsonl file -> list of rows
    text = open(path, encoding="utf-8").read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def fingerprint(text):
    # article text -> first 150 letters/digits of its body, without the "Điều N." heading
    text = re.sub(r"^\s*điều\s+\d+[a-zđ]?\s*[.:]?", "", norm(text))
    return re.sub(r"\W+", "", text)[:150]


def alqac_question(r, year):
    # ALQAC row -> question dict
    return {"id": f"{year}/{r['question_id']}", "source": "alqac", "question": r.get("text") or r["question"],
            "type": r.get("question_type", "Tự luận"), "choices": r.get("choices") or {},
            "answer": str(r.get("answer", "")),
            "gold": [f"{a['law_id']}#{a['article_id']}" for a in r["relevant_articles"]]}


def alqac():
    # -> ALQAC articles, {"train": questions, "test": questions}
    from huggingface_hub import list_repo_files
    files = set(list_repo_files(ALQAC, repo_type="dataset"))
    articles, questions = [], {"train": [], "test": []}
    for year in YEARS:
        for law in read_any(hub_file(ALQAC, f"{year}/law.json")):
            for a in law["articles"]:
                articles.append({"id": f"{law['id']}#{a['id']}", "law": law["id"], "article": str(a["id"]),
                                 "text": a["text"]})
        for split, names in ALQAC_FILES.items():
            for name in names:
                if f"{year}/{name}" not in files:
                    continue
                rows = read_any(hub_file(ALQAC, f"{year}/{name}"))
                print(f"{year}/{name}: {len(rows)} rows, first: {json.dumps(rows[0], ensure_ascii=False)[:300]}")
                questions[split] += [alqac_question(r, year) for r in rows]
    return articles, questions


def thangvip():
    # -> thangvip articles, questions: one per generated QA pair
    from datasets import load_dataset
    articles, questions = [], []
    for i, r in enumerate(load_dataset(THANGVIP, split="train")):
        m = re.match(r"\s*Điều\s+(\d+[a-zđ]?)", r["article_content"])
        article = m.group(1) if m else str(i)
        aid = f"{r['doc_name']}#{article}"
        articles.append({"id": aid, "law": r["doc_name"], "article": article, "text": r["article_content"]})
        pairs = r["generated_qa_pairs"]
        pairs = ast.literal_eval(pairs) if isinstance(pairs, str) else pairs
        for j, p in enumerate(pairs):
            questions.append({"id": f"tv/{i}/{j}", "source": "thangvip", "question": p["question"],
                              "type": "Tự luận", "choices": {}, "answer": p["answer"], "gold": [aid]})
    return articles, questions


def merge_corpus(articles):
    # articles, ALQAC first -> {id: article} without duplicates, {any article id: id kept in the corpus}
    corpus, by_print, same = {}, {}, {}
    for a in articles:
        fp = fingerprint(a["text"]) or a["id"]
        kept = by_print.get(fp) or (a["id"] if a["id"] in corpus else None)
        if kept is None:
            corpus[a["id"]], by_print[fp], kept = a, a["id"], a["id"]
        same[a["id"]] = kept
    return corpus, same


def fresh_law(corpus):
    # lawyer's fresh-law file -> its questions; its gold articles are added to the corpus
    out = []
    for r in read_jsonl(FRESH):
        gold = []
        for g in r["gold"]:
            gid = f"{g['law']}#{g['article']}"
            corpus.setdefault(gid, {"id": gid, "law": g["law"], "article": str(g["article"]), "text": g["text"]})
            gold.append(gid)
        out.append({"id": f"fresh/{r['id']}", "source": "fresh", "question": r["question"],
                    "type": r.get("type", "Tự luận"), "choices": r.get("choices") or {}, "answer": r["answer"],
                    "gold": gold, "effective_date": r.get("effective_date")})
    return out


def vlegal():
    # -> VLegal-Bench closed-book subset rows
    rows = []
    for task in VLEGAL_TASKS:
        items = read_any(hub_file(VLEGAL, f"{task}.jsonl"))
        items = [r for r in items if r.get("question") and r.get("answers")
                 and re.fullmatch(r"[A-E]", str(r.get("ground_truth", "")).strip())]
        random.Random(0).shuffle(items)
        for k, r in enumerate(items[:VLEGAL_PER_TASK]):
            rows.append({"id": f"{task.split('/')[0]}/{k}", "task": task.split("/")[0],
                         "instruction": r["instruction"], "question": r["question"], "answers": r["answers"],
                         "gold": r["ground_truth"].strip()})
    write_jsonl(f"{DATA}/vlegal.jsonl", rows)
    print(f"vlegal: {len(rows)} rows from tasks {VLEGAL_TASKS}")


def build():
    al_articles, al_q = alqac()
    tv_articles, tv_q = thangvip()
    print(f"ALQAC: {len(al_articles)} articles, {len(al_q['train'])} train, {len(al_q['test'])} test questions")
    print(f"thangvip: {len(tv_articles)} articles, {len(tv_q)} QA pairs "
          "(generator model not documented: flag this in the report)")
    corpus, same = merge_corpus(al_articles + tv_articles)
    print(f"corpus: {len(corpus)} articles ({len(al_articles) + len(tv_articles) - len(corpus)} duplicates merged)")
    for q in tv_q:
        q["gold"] = [same[g] for g in q["gold"]]

    test = [q for q in al_q["test"] if q["gold"] and all(g in corpus for g in q["gold"])]
    print(f"test: {len(test)}/{len(al_q['test'])} questions with all gold articles in the corpus")
    fresh = fresh_law(corpus)

    law_of = {i: a["law"] for i, a in corpus.items()}
    test_laws = {law_of[g] for q in test + fresh for g in q["gold"]}
    test_keys = {doc_key(law) for law in test_laws}
    shared = collections.Counter(a["law"] for a in tv_articles
                                 if same[a["id"]] != a["id"] and law_of[same[a["id"]]] in test_laws)

    def test_side(law):
        return law in test_laws or doc_key(law) in test_keys or shared[law] >= SAME_LAW

    pool = [q for q in al_q["train"] + tv_q
            if q["gold"] and all(g in corpus and not test_side(law_of[g]) for g in q["gold"])]
    print(f"training pool: {len(pool)}/{len(al_q['train']) + len(tv_q)} questions "
          f"(the rest cite a test document or a missing article)")

    rng = random.Random(0)
    laws = sorted({law_of[q["gold"][0]] for q in pool})
    rng.shuffle(laws)
    val_laws = set(laws[:max(1, int(len(laws) * VAL_LAW_SHARE))])
    val = [q for q in pool if law_of[q["gold"][0]] in val_laws]
    train = [q for q in pool if law_of[q["gold"][0]] not in val_laws]
    rng.shuffle(val)
    rng.shuffle(train)
    alqac_train = [q for q in train if q["source"] == "alqac"]
    train = alqac_train + [q for q in train if q["source"] != "alqac"][:TRAIN_MAX - len(alqac_train)]
    print(f"train: {len(train)} ({len(alqac_train)} ALQAC), val: {min(len(val), VAL_MAX)} "
          f"from {len(val_laws)} held-out laws")

    write_jsonl(f"{DATA}/corpus.jsonl", list(corpus.values()))
    write_jsonl(f"{DATA}/questions/train.jsonl", train)
    write_jsonl(f"{DATA}/questions/val.jsonl", val[:VAL_MAX])
    write_jsonl(f"{DATA}/questions/test.jsonl", test)
    if fresh:
        write_jsonl(f"{DATA}/questions/fresh.jsonl", fresh)
        print(f"fresh-law set: {len(fresh)} questions")
    else:
        print(f"no {FRESH}: fresh-law set skipped")
    print("test question types:", collections.Counter(q["type"] for q in test))
    vlegal()


def main():
    argparse.ArgumentParser(description="download datasets -> corpus, train/val/test questions, VLegal subset").parse_args()
    os.makedirs(DATA, exist_ok=True)
    build()


if __name__ == "__main__":
    main()
