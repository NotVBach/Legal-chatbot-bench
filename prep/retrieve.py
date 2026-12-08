import argparse, json, os, statistics

from core.common import BUILD, DATA, RESULTS, hub_file, read_csv, read_jsonl, write_csv, write_jsonl

EMBED = "BAAI/bge-m3"
RERANK = "BAAI/bge-reranker-v2-m3"
DENSE_K = 50
KEEP = 10
MAX_TOKENS = 512
SPLITS = ["train", "val", "test", "fresh"]
ZALO = "GreenNode/zalo-ai-legal-text-retrieval-vn"
INDEX = f"{BUILD}/index"


def article_text(a):
    return f"{a['law']} - Điều {a['article']}\n{a['text']}"


def models():
    # -> bge-m3 encoder, bge reranker, fp16 on the GPU
    from sentence_transformers import CrossEncoder, SentenceTransformer
    enc = SentenceTransformer(EMBED, device="cuda").half()
    enc.max_seq_length = MAX_TOKENS
    rer = CrossEncoder(RERANK, max_length=MAX_TOKENS, device="cuda")
    rer.model.half()
    return enc, rer


def embed(enc, texts):
    # texts -> normalized fp16 numpy embeddings
    import numpy as np
    return enc.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype(np.float16)


def rank(questions, ids, texts, emb, enc, rer):
    # questions, corpus ids/texts/embeddings -> top KEEP ids per question: dense top DENSE_K, then reranker
    import torch
    from tqdm import tqdm
    E = torch.from_numpy(emb).cuda()
    Q = torch.from_numpy(embed(enc, questions)).cuda()
    out = []
    for s in tqdm(range(0, len(questions), 256), desc="rerank"):
        top = (Q[s:s + 256] @ E.T).topk(DENSE_K, dim=1).indices.cpu().tolist()
        for q, cand in zip(questions[s:s + 256], top):
            scores = rer.predict([(q, texts[c]) for c in cand], batch_size=DENSE_K, show_progress_bar=False)
            order = sorted(range(len(cand)), key=lambda j: -scores[j])[:KEEP]
            out.append([ids[cand[j]] for j in order])
    return out


def recall(golds, ranked, k):
    # gold id lists, ranked id lists -> mean share of gold ids found in the top k
    return round(statistics.mean(len(set(g) & set(r[:k])) / len(g) for g, r in zip(golds, ranked)), 4)


def mrr(golds, ranked):
    # gold id lists, ranked id lists -> mean reciprocal rank of the first gold id
    return round(statistics.mean(next((1 / (i + 1) for i, c in enumerate(r) if c in g), 0.0)
                                 for g, r in zip(golds, ranked)), 4)


def save_result(row):
    # one retriever result row -> results/retriever.csv, replacing the row of the same set
    path = f"{RESULTS}/retriever.csv"
    write_csv(path, [r for r in read_csv(path) if r["set"] != row["set"]] + [row])
    print(row)


def index():
    import numpy as np
    corpus = read_jsonl(f"{DATA}/corpus.jsonl")
    enc, _ = models()
    os.makedirs(INDEX, exist_ok=True)
    np.save(f"{INDEX}/emb.npy", embed(enc, [article_text(a) for a in corpus]))
    json.dump([a["id"] for a in corpus], open(f"{INDEX}/ids.json", "w"))
    print(f"indexed {len(corpus)} articles -> {INDEX}")


def search():
    import numpy as np
    corpus = {a["id"]: a for a in read_jsonl(f"{DATA}/corpus.jsonl")}
    ids = json.load(open(f"{INDEX}/ids.json"))
    texts = [article_text(corpus[i]) for i in ids]
    emb = np.load(f"{INDEX}/emb.npy")
    enc, rer = models()
    for split in SPLITS:
        qs = read_jsonl(f"{DATA}/questions/{split}.jsonl")
        if not qs:
            continue
        ranked = rank([q["question"] for q in qs], ids, texts, emb, enc, rer)
        write_jsonl(f"{DATA}/retrieved/{split}.jsonl", [{"id": q["id"], "ranked": r} for q, r in zip(qs, ranked)])
        golds = [q["gold"] for q in qs]
        save_result({"set": split, "questions": len(qs), "recall5": recall(golds, ranked, 5),
                     "recall10": recall(golds, ranked, 10), "mrr10": mrr(golds, ranked)})


def zalo():
    corpus = read_jsonl(hub_file(ZALO, "corpus.jsonl"))
    queries = {r["_id"]: r["text"] for r in read_jsonl(hub_file(ZALO, "queries.jsonl"))}
    gold = {}
    for r in read_jsonl(hub_file(ZALO, "qrels/test.jsonl")):
        gold.setdefault(r["query-id"], []).append(r["corpus-id"])
    ids = [c["_id"] for c in corpus]
    texts = [f"{c['title']}\n{c['text']}" for c in corpus]
    enc, rer = models()
    emb = embed(enc, texts)
    qids = [q for q in gold if q in queries]
    ranked = rank([queries[q] for q in qids], ids, texts, emb, enc, rer)
    golds = [gold[q] for q in qids]
    save_result({"set": "zalo_test", "questions": len(qids), "recall5": recall(golds, ranked, 5),
                 "recall10": recall(golds, ranked, 10), "mrr10": mrr(golds, ranked)})


def main():
    ap = argparse.ArgumentParser(description="bge-m3 + reranker retrieval, frozen top-10 per question")
    ap.add_argument("cmd", choices=["index", "search", "zalo"])
    {"index": index, "search": search, "zalo": zalo}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
