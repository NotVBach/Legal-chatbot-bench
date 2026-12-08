import argparse, json, random

from core.common import (BUILD, DATA, MODELS, merged_dir, question_block, rag_messages, read_jsonl, render, snapshot,
                         w4a16_dir)
from model.merge import assemble, weight_map, write_index
from prep.prompts import page_image

CALIB = 256
IMAGE_SHARE = 0.15
MAX_LEN = 4096


def source(key):
    # model key -> merged BF16 checkpoint to quantize, STEP3: its decoder
    return f"{BUILD}/merged/step3-decoder" if key == "step3" else merged_dir(key)


def calib_set(key, proc, text_only):
    # -> calibration Dataset: RAFT prompts + answers in this model's template, IMAGE_SHARE of them as page images
    from datasets import Dataset
    rows = read_jsonl(f"{DATA}/prompts/train.jsonl")
    rows = random.Random(0).sample(rows, min(CALIB, len(rows)))
    n_image = 0 if text_only else int(len(rows) * IMAGE_SHARE)
    samples = []
    for i, r in enumerate(rows):
        if i < n_image:
            image = page_image("\n\n".join(f"{p['law']} – Điều {p['article']}\n{p['text']}" for p in r["passages"]))
            msgs = [rag_messages(r)[0], {"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question_block(r)}]}]
            enc = proc(text=[render(proc, key, msgs) + r["target"]], images=[image], return_tensors="pt")
        else:
            enc = proc(text=[render(proc, key, rag_messages(r)) + r["target"]], return_tensors="pt")
        enc = {k: (v[0] if k in ("input_ids", "attention_mask") else v).tolist() for k, v in enc.items()}
        if len(enc["input_ids"]) <= MAX_LEN:
            samples.append(enc)
    print(f"calibration: {len(samples)} samples, {n_image} with a page image")
    return Dataset.from_list(samples)


def collate(batch):
    # one calibration sample -> tensors, floats as BF16
    import torch
    out = {}
    for k, v in batch[0].items():
        t = torch.tensor(v)
        out[k] = (t.to(torch.bfloat16) if t.is_floating_point() else t)
    out["input_ids"] = out["input_ids"].reshape(1, -1)
    out["attention_mask"] = out["attention_mask"].reshape(1, -1)
    return out


def decoder_layer(model):
    # model -> class name of its text decoder layers, GPTQ runs layer by layer
    for name, module in model.named_modules():
        if name.endswith("layers.0") and "visual" not in name and "vision" not in name:
            return type(module).__name__
    raise SystemExit("no decoder layer found")


def copy_mtp(out):
    # Qwen3.5 MTP weights, dropped by transformers -> out/mtp.safetensors, kept BF16
    from safetensors import safe_open
    from safetensors.torch import save_file
    snap = snapshot(MODELS["qwen"]["hf"])
    src = weight_map(snap)
    tensors = {}
    for shard in sorted({f for k, f in src.items() if k.startswith("mtp.")}):
        with safe_open(f"{snap}/{shard}", "pt") as f:
            tensors.update({k: f.get_tensor(k) for k in f.keys() if k.startswith("mtp.")})
    wmap = weight_map(out)
    if any(k.startswith("mtp.") for k in wmap):
        print("MTP weights already present")
        return
    save_file(tensors, f"{out}/mtp.safetensors", metadata={"format": "pt"})
    wmap.update({k: "mtp.safetensors" for k in tensors})
    write_index(out, wmap)
    cfg = json.load(open(f"{out}/config.json"))
    ignore = cfg["quantization_config"].setdefault("ignore", [])
    if "re:.*mtp.*" not in ignore:
        ignore.append("re:.*mtp.*")
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    print(f"copied {len(tensors)} MTP tensors into {out}")


def quantize(key, text_only):
    import torch, transformers
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoProcessor, AutoTokenizer

    src = source(key)
    decoder = key == "step3"
    out = w4a16_dir(key, decoder)
    model = getattr(transformers, MODELS[key]["auto"]).from_pretrained(src, dtype=torch.bfloat16)
    proc = AutoTokenizer.from_pretrained(src) if decoder else AutoProcessor.from_pretrained(src)
    text_only = text_only or decoder
    ds = calib_set(key, proc, text_only)
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=MODELS[key]["ignore"])
    oneshot(model=model, processor=proc, dataset=ds, recipe=recipe, max_seq_length=MAX_LEN,
            num_calibration_samples=len(ds), data_collator=collate, sequential_targets=[decoder_layer(model)])
    model.save_pretrained(out, save_compressed=True)
    proc.save_pretrained(out)
    note = {"source": src, "samples": len(ds), "calibration": "text only" if text_only else f"{IMAGE_SHARE:.0%} page images"}
    json.dump(note, open(f"{out}/calibration.json", "w"), indent=1)
    print(f"saved {out}: {note}")
    if key == "qwen":
        copy_mtp(out)
    if decoder:
        assemble(out, w4a16_dir(key))


def main():
    ap = argparse.ArgumentParser(description="merged QLoRA model -> GPTQ W4A16, Vietnamese RAG calibration (one GPU)")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--text-only", action="store_true", help="no page-image calibration prompts")
    args = ap.parse_args()
    quantize(args.model, args.text_only)


if __name__ == "__main__":
    main()
