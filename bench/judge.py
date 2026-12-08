import argparse, glob, json, os, random, re

from core.common import DATA, RESULTS, read_jsonl, write_csv, write_jsonl

JUDGE = "openai/gpt-oss-20b"
JUDGE_DIR = f"{RESULTS}/judge"
GEN = f"{RESULTS}/gen"
LAWYER_SAMPLE = f"{DATA}/lawyer_sample.jsonl"
LAWYER_SCORES = f"{DATA}/lawyer_scores.jsonl"
SAMPLE_SIZE = 100
INSTRUCTION = """You grade answers of a Vietnamese legal assistant that must answer only from the given legal passages.

Question:
{question}

Reference answer:
{reference}

Legal passages given to the assistant:
{passages}

Assistant answer:
{answer}

Grade two things:
- correct: 2 = same legal conclusion as the reference and nothing wrong, 1 = partly correct or incomplete, 0 = wrong, missing or a refusal.
- faithful: 1 = every legal statement in the assistant answer is supported by the passages, 0 = otherwise.
Reply with only JSON: {{"correct": 0, "faithful": 0}}"""


def answer_text(output):
    # generated text -> answer without a reasoning block or a copied <answer> wrapper
    return output.split("</think>")[-1].replace("<answer>", "").replace("</answer>", "").strip()


def prompt_set(rows_file):
    # results/gen file -> its prompt set name, e.g. qwen_test_c1_n100 -> test_c1; None for closed-book and extraction
    m = re.match(r"[a-z0-9]+_(.+?_c\d)", os.path.basename(rows_file))
    return m.group(1) if m else None


def judged_files():
    # -> RAG generation files the judge scores; drafter and decoder runs only check that outputs match
    return sorted(f for f in glob.glob(f"{GEN}/*.jsonl")
                  if prompt_set(f) and "_spec-" not in f and "_decoder" not in f)


def judge_messages(row, gen):
    passages = "\n\n".join(f"[{i + 1}] {p['law']} – Điều {p['article']}\n{p['text']}"
                           for i, p in enumerate(row["passages"]))
    text = INSTRUCTION.format(question=row["question"], reference=row["answer"], passages=passages,
                              answer=answer_text(gen["output"]))
    return [{"role": "user", "content": text}]


def parse(text):
    # judge output -> {"correct", "faithful"} or None
    for m in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            d = json.loads(m)
            return {"correct": int(d["correct"]), "faithful": int(d["faithful"])}
        except (ValueError, KeyError, TypeError):
            continue
    return None


def run():
    from vllm import LLM, SamplingParams
    todo = []
    for f in judged_files():
        rows = {r["id"]: r for r in read_jsonl(f"{DATA}/prompts/{prompt_set(f)}.jsonl")}
        done = {r["id"] for r in read_jsonl(f"{JUDGE_DIR}/{os.path.basename(f)}")}
        todo += [(f, rows[g["id"]], g) for g in read_jsonl(f) if g["id"] not in done]
    if not todo:
        print("nothing to judge")
        return
    print(f"judging {len(todo)} answers with {JUDGE}")
    llm = LLM(model=JUDGE, max_model_len=32768, seed=0)
    outs = llm.chat([judge_messages(r, g) for _, r, g in todo], SamplingParams(temperature=0, max_tokens=2048),
                    chat_template_kwargs={"reasoning_effort": "low"})
    by_file = {}
    for (f, r, _), o in zip(todo, outs):
        by_file.setdefault(f, []).append({"id": r["id"], **(parse(o.outputs[0].text) or {"error": "unparsed"})})
    for f, rows in by_file.items():
        path = f"{JUDGE_DIR}/{os.path.basename(f)}"
        write_jsonl(path, read_jsonl(path) + rows)
        print(f"{path}: {sum('error' in r for r in rows)} unparsed of {len(rows)}")


def sample():
    # -> SAMPLE_SIZE free-text answers from all models for the lawyer to score 0-2
    pool = []
    for f in judged_files():
        if "_c1" not in f:
            continue
        rows = {r["id"]: r for r in read_jsonl(f"{DATA}/prompts/{prompt_set(f)}.jsonl")}
        pool += [{"file": os.path.basename(f)[:-6], "id": g["id"], "question": rows[g["id"]]["question"],
                  "reference": rows[g["id"]]["answer"], "answer": answer_text(g["output"]), "score": None}
                 for g in read_jsonl(f) if rows[g["id"]]["type"] == "Tự luận"]
    random.Random(0).shuffle(pool)
    write_jsonl(LAWYER_SAMPLE, pool[:SAMPLE_SIZE])
    print(f"wrote {LAWYER_SAMPLE}: the lawyer fills 'score' (0/1/2) and saves it as {LAWYER_SCORES}")


def weighted_kappa(a, b, k=3):
    # two lists of scores 0..k-1 -> quadratic weighted Cohen's kappa
    n = len(a)
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x][y] += 1
    pa = [sum(obs[i]) / n for i in range(k)]
    pb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    w = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    o = sum(w[i][j] * obs[i][j] / n for i in range(k) for j in range(k))
    e = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    return 1 - o / e if e else 1.0


def calibrate():
    from scipy.stats import spearmanr
    lawyer = [r for r in read_jsonl(LAWYER_SCORES) if r.get("score") is not None]
    if not lawyer:
        raise SystemExit(f"no {LAWYER_SCORES}: run `python -m bench.judge sample` and have the lawyer score it")
    scores = {(f[:-6], r["id"]): r.get("correct") for f in os.listdir(JUDGE_DIR)
              for r in read_jsonl(f"{JUDGE_DIR}/{f}")}
    pairs = [(int(r["score"]), scores[(r["file"], r["id"])]) for r in lawyer
             if scores.get((r["file"], r["id"])) is not None]
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    row = {"judge": JUDGE, "items": len(pairs), "spearman": round(spearmanr(a, b).statistic, 4),
           "weighted_kappa": round(weighted_kappa(a, b), 4)}
    write_csv(f"{RESULTS}/judge_calibration.csv", [row])
    print(row)


def main():
    ap = argparse.ArgumentParser(description="LLM judge (gpt-oss-20b, one GPU); lawyer calibration")
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "sample", "calibrate"])
    {"run": run, "sample": sample, "calibrate": calibrate}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
