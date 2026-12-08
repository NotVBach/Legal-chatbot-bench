import argparse, json, math, os, random

from core.common import DATA, MAX_NEW, MODELS, PASSAGE_CHARS, REFUSAL, rag_messages, read_jsonl, render, write_jsonl

TOP = 5
WIDE = 10
REFUSE_SHARE = 0.15
OUT = f"{DATA}/prompts"


def cut(text):
    # article text -> at most PASSAGE_CHARS characters, cut at a space
    return text if len(text) <= PASSAGE_CHARS else text[:PASSAGE_CHARS].rsplit(" ", 1)[0] + " …"


def passages(ids, corpus):
    # article ids -> passages shown to the model
    return [{"id": i, "law": corpus[i]["law"], "article": corpus[i]["article"], "text": cut(corpus[i]["text"])}
            for i in ids]


def target(q, corpus):
    # question -> training answer: answer, then the citation line
    cite = "; ".join(f"Điều {corpus[g]['article']} {corpus[g]['law']}" for g in q["gold"])
    return f"{q['answer'].strip()}\n\nCăn cứ: {cite}."


def with_gold(ranked, gold, n):
    # ranked ids, gold ids, size -> first n ids with every gold id inside; missing gold replaces the lowest ranks
    missing = [g for g in gold[:n] if g not in ranked[:n]]
    return ranked[:n - len(missing)] + missing


def raft(q, ranked, corpus, rng):
    # question, retrieved ids -> training row: gold + hard negatives, or, for a REFUSE_SHARE of rows, negatives only + refusal
    neg = [i for i in ranked if i not in q["gold"]]
    refuse = rng.random() < REFUSE_SHARE
    gold = q["gold"][:TOP]
    ids = neg[:TOP] if refuse else gold + neg[:TOP - len(gold)]
    rng.shuffle(ids)
    return {**q, "passages": passages(ids, corpus), "target": REFUSAL if refuse else target(q, corpus),
            "refusal": refuse}


def conditions(q, ranked, corpus):
    # test question -> {c1: gold in top 5, c2: gold removed, c3: gold in top 10}
    no_gold = [i for i in ranked if i not in q["gold"]]
    return {"c1": {**q, "passages": passages(with_gold(ranked, q["gold"], TOP), corpus), "refusal": False},
            "c2": {**q, "passages": passages(no_gold[:TOP], corpus), "refusal": True},
            "c3": {**q, "passages": passages(with_gold(ranked, q["gold"], WIDE), corpus), "refusal": False}}


def page_image(text, width=1240, height=1754, size=24):
    # text -> white A4 page at 150 DPI with the text in DejaVu Sans, stopped when the page is full
    import textwrap
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    y = 80
    for para in text.split("\n"):
        for line in textwrap.wrap(para, 75) or [""]:
            if y > height - 80:
                return img
            draw.text((80, y), line, fill="black", font=font)
            y += int(size * 1.4)
    return img


def build():
    corpus = {a["id"]: a for a in read_jsonl(f"{DATA}/corpus.jsonl")}
    rng = random.Random(0)
    for split in ["train", "val", "test", "fresh"]:
        qs = read_jsonl(f"{DATA}/questions/{split}.jsonl")
        ranked = {r["id"]: r["ranked"] for r in read_jsonl(f"{DATA}/retrieved/{split}.jsonl")}
        if not qs:
            continue
        if split in ("train", "val"):
            rows = [raft(q, ranked[q["id"]], corpus, rng) for q in qs]
            write_jsonl(f"{OUT}/{split}.jsonl", rows)
            print(f"{split}: {len(rows)} rows, {sum(r['refusal'] for r in rows)} refusals")
            continue
        sets = {"c1": [], "c2": [], "c3": []}
        for q in qs:
            for c, row in conditions(q, ranked[q["id"]], corpus).items():
                sets[c].append(row)
        for c, rows in sets.items():
            write_jsonl(f"{OUT}/{split}_{c}.jsonl", rows)
        print(f"{split}: {len(qs)} questions x 3 conditions")


def lengths():
    from transformers import AutoTokenizer
    rows = read_jsonl(f"{OUT}/train.jsonl") + read_jsonl(f"{OUT}/test_c3.jsonl") + read_jsonl(f"{OUT}/fresh_c3.jsonl")
    out = {}
    for key, m in MODELS.items():
        tok = AutoTokenizer.from_pretrained(m["hf"], trust_remote_code=key == "step3")
        n = sorted(len(tok(render(tok, key, rag_messages(r)) + r.get("target", ""),
                           add_special_tokens=False)["input_ids"]) for r in rows)
        out[key] = {"max": n[-1], "p99": n[int(0.99 * (len(n) - 1))], "mean": round(sum(n) / len(n))}
        print(key, out[key])
    need = max(v["max"] for v in out.values()) + MAX_NEW
    out["max_model_len"] = 1024 * math.ceil(need / 1024)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/lengths.json", "w"), indent=1)
    print(f"--max-model-len {out['max_model_len']} -> {OUT}/lengths.json")


def main():
    ap = argparse.ArgumentParser(description="RAFT training rows, test conditions 1-3, prompt lengths")
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "lengths"])
    {"build": build, "lengths": lengths}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
