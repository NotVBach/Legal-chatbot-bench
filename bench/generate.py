import argparse, os

from core.common import (BUILD, DATA, MAX_NEW, MODELS, RESULTS, extract_messages, max_model_len, question_block,
                         rag_messages, read_jsonl, render, stem, vllm_text, w4a16_dir, write_jsonl)

GEN = f"{RESULTS}/gen"
EXT = f"{DATA}/extraction"
IMAGE_FORMATS = {"image", "pdf_scan"}
MAX_PAGES = 4
EXTRACT_LEN = 32768
CLOSED_MAX = 64
DRAFTER_N = 20000


def spec_config(key, drafter, k):
    # model key, drafter name, draft length -> vLLM speculative_config
    cfg = dict(MODELS[key]["drafters"][drafter], num_speculative_tokens=k)
    if "model" in cfg and os.path.exists(cfg["model"]):
        cfg["model"] = os.path.abspath(cfg["model"])
    return cfg


def load(key, path, max_len, spec=None):
    # model key, checkpoint -> vLLM engine, its tokenizer
    from vllm import LLM
    full_step3 = key == "step3" and "-decoder-" not in path
    kw = dict(model=path, max_model_len=max_len, enable_prefix_caching=True, seed=0, trust_remote_code=full_step3)
    if "-decoder-" not in path:
        kw["limit_mm_per_prompt"] = {"image": MAX_PAGES}
    if spec:
        kw["speculative_config"] = spec
    llm = LLM(**kw)
    return llm, llm.get_tokenizer()


def run(llm, prompts, max_tokens):
    # text or {"prompt", "multi_modal_data"} prompts -> one result dict per prompt, greedy
    from vllm import SamplingParams
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=max_tokens))
    return [{"output": o.outputs[0].text, "finish": o.outputs[0].finish_reason,
             "prompt_tokens": len(o.prompt_token_ids), "output_tokens": len(o.outputs[0].token_ids)} for o in outs]


def out_name(args, task):
    # arguments -> results/gen file name, e.g. qwen_test_c1_spec-mtp.jsonl
    name = f"{args.model}_{task}"
    if args.spec:
        name += f"_spec-{args.spec}"
    if args.decoder:
        name += "_decoder"
    if args.limit:
        name += f"_n{args.limit}"
    return f"{GEN}/{name}.jsonl"


def rag(args):
    rows = read_jsonl(f"{DATA}/prompts/{args.set}.jsonl")[:args.limit]
    if not rows:
        raise SystemExit(f"no rows in {DATA}/prompts/{args.set}.jsonl")
    spec = spec_config(args.model, args.spec, args.k) if args.spec else None
    llm, tok = load(args.model, w4a16_dir(args.model, args.decoder), max_model_len(), spec)
    prompts = [vllm_text(tok, render(tok, args.model, rag_messages(r))) for r in rows]
    res = run(llm, prompts, MAX_NEW)
    write_jsonl(out_name(args, args.set), [{"id": r["id"], **x} for r, x in zip(rows, res)])
    print(f"wrote {out_name(args, args.set)}")


def closed(args):
    rows = read_jsonl(f"{DATA}/vlegal.jsonl")[:args.limit]
    llm, tok = load(args.model, w4a16_dir(args.model), max_model_len())
    prompts = [vllm_text(tok, render(tok, args.model, [{"role": "user", "content":
               f"{r['instruction']}\n\n{r['question']}\n{r['answers']}"}])) for r in rows]
    res = run(llm, prompts, CLOSED_MAX)
    write_jsonl(out_name(args, "vlegal"), [{"id": r["id"], **x} for r, x in zip(rows, res)])
    print(f"wrote {out_name(args, 'vlegal')}")


def extract_prompt(tok, key, item):
    # extraction item -> vLLM prompt, number of page images, rendered text
    from PIL import Image
    s = stem(item["file"])
    if item["format"] in IMAGE_FORMATS:
        pages = sorted(os.listdir(f"{EXT}/pages/{s}"))[:MAX_PAGES]
        images = [Image.open(f"{EXT}/pages/{s}/{p}").convert("RGB") for p in pages]
        text = render(tok, key, extract_messages(item, n_images=len(images)))
        return {"prompt": vllm_text(tok, text), "multi_modal_data": {"image": images}}, len(images), text
    doc = open(f"{EXT}/parsed/{s}.md", encoding="utf-8").read()
    text = render(tok, key, extract_messages(item, doc=doc))
    return vllm_text(tok, text), 0, text


def extract(args):
    items = read_jsonl(f"{EXT}/items.jsonl")[:args.limit]
    if not items:
        raise SystemExit(f"no {EXT}/items.jsonl: see docs/RUN.md for the lawyer's item format")
    items.sort(key=lambda it: it["file"])  # questions of one file in a row: prefix cache reuses the document
    llm, tok = load(args.model, w4a16_dir(args.model), EXTRACT_LEN)
    built = [extract_prompt(tok, args.model, it) for it in items]
    keep = [i for i, (p, n, text) in enumerate(built)
            if n or len(tok(text, add_special_tokens=False)["input_ids"]) <= EXTRACT_LEN - MAX_NEW]
    for i in sorted(set(range(len(items))) - set(keep)):
        print(f"too long, ask the lawyer for a page/sheet range: {items[i]['id']} {items[i]['file']}")
    res = run(llm, [built[i][0] for i in keep], MAX_NEW)
    rows = []
    for i, x in zip(keep, res):
        p, n, text = built[i]
        if n:
            text_tokens = len(tok(text, add_special_tokens=False)["input_ids"])
            x["image_tokens_per_page"] = round((x["prompt_tokens"] - text_tokens + n) / n)
        rows.append({"id": items[i]["id"], **x})
    rows += [{"id": items[i]["id"], "output": "", "finish": "too_long"} for i in range(len(items)) if i not in keep]
    write_jsonl(out_name(args, "extract"), rows)
    print(f"wrote {out_name(args, 'extract')}")


def smoke(args):
    # final model -> prints its answer to one text prompt and to the same passage shown as a page image
    from prep.prompts import page_image
    row = read_jsonl(f"{DATA}/prompts/test_c1.jsonl")[0]
    llm, tok = load(args.model, w4a16_dir(args.model, args.decoder), max_model_len())
    image = page_image("\n\n".join(f"{p['law']} – Điều {p['article']}\n{p['text']}" for p in row["passages"][:2]))
    msgs = [rag_messages(row)[0], {"role": "user", "content": [{"type": "image"},
                                                               {"type": "text", "text": question_block(row)}]}]
    prompts = [vllm_text(tok, render(tok, args.model, rag_messages(row)))]
    if not args.decoder:
        prompts.append({"prompt": vllm_text(tok, render(tok, args.model, msgs)), "multi_modal_data": {"image": [image]}})
    for kind, x in zip(["text", "image"], run(llm, prompts, 256)):
        print(f"--- {kind} prompt ({x['prompt_tokens']} tokens):\n{x['output']}")


def drafter_data(args):
    # final model's own answers on training prompts -> speculators rows with input_ids, loss_mask
    from vllm import SamplingParams
    rows = read_jsonl(f"{DATA}/prompts/train.jsonl")[:args.limit or DRAFTER_N]
    llm, tok = load(args.model, w4a16_dir(args.model, args.model == "step3"), max_model_len())
    prompts = [vllm_text(tok, render(tok, args.model, rag_messages(r))) for r in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=MAX_NEW))
    data = [{"input_ids": list(o.prompt_token_ids) + list(o.outputs[0].token_ids),
             "loss_mask": [0] * len(o.prompt_token_ids) + [1] * len(o.outputs[0].token_ids)} for o in outs]
    path = f"{BUILD}/drafter/{args.model}/responses.jsonl"
    write_jsonl(path, data)
    print(f"wrote {len(data)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser(description="vLLM offline generation with the final model: QLoRA merged, W4A16 "
                                             "(one GPU: set CUDA_VISIBLE_DEVICES)")
    ap.add_argument("cmd", choices=["rag", "closed", "extract", "drafter-data", "smoke"])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--set", default="test_c1", help="prompt set in data/prompts, e.g. test_c2, fresh_c1")
    ap.add_argument("--limit", type=int, help="first N rows only")
    ap.add_argument("--spec", help="drafter name from common.MODELS (outputs should not change)")
    ap.add_argument("--k", type=int, default=3, help="draft tokens with --spec")
    ap.add_argument("--decoder", action="store_true", help="STEP3: use the plain Qwen3 W4A16 decoder")
    args = ap.parse_args()
    {"rag": rag, "closed": closed, "extract": extract, "drafter-data": drafter_data, "smoke": smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
