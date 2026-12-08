import argparse, json, os, shutil

from core.common import BUILD, DATA, MODELS, lora_dir, merged_dir, read_jsonl, render, snapshot, train_base

DECODER = ("model.", "lm_head.")
CHECK_PROMPTS = 32
SKIP_FILES = {"config.json", "model.safetensors.index.json", "README.md", ".gitattributes"}


def weight_map(folder):
    # checkpoint folder -> {tensor name: shard file}
    index = f"{folder}/model.safetensors.index.json"
    if os.path.exists(index):
        return json.load(open(index))["weight_map"]
    from safetensors import safe_open
    with safe_open(f"{folder}/model.safetensors", "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def copy_tensors(src, out, keep, prefix=""):
    # tensors of src whose name passes keep -> out/<prefix><shard>; returns {name: new shard file}
    from safetensors import safe_open
    from safetensors.torch import save_file
    wmap = {}
    for shard in sorted(set(weight_map(src).values())):
        with safe_open(f"{src}/{shard}", "pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys() if keep(k)}
        if tensors:
            save_file(tensors, f"{out}/{prefix}{shard}", metadata={"format": "pt"})
            wmap.update({k: f"{prefix}{shard}" for k in tensors})
    return wmap


def write_index(out, wmap):
    json.dump({"metadata": {}, "weight_map": dict(sorted(wmap.items()))},
              open(f"{out}/model.safetensors.index.json", "w"), indent=1)


def copy_files(src, out, skip=SKIP_FILES):
    # non-weight files of src -> out: tokenizer, processor, remote code, chat template
    for f in os.listdir(src):
        path = f"{src}/{f}"
        if os.path.isfile(path) and not f.endswith(".safetensors") and f not in skip:
            shutil.copy(path, out)


def decoder(out=f"{BUILD}/base/step3-decoder"):
    # Step3-VL -> its Qwen3-8B decoder as a plain Qwen3ForCausalLM checkpoint
    snap = snapshot(MODELS["step3"]["hf"])
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(f"{snap}/config.json"))["text_config"]
    cfg.update(architectures=["Qwen3ForCausalLM"], model_type="qwen3", dtype="bfloat16")
    cfg.pop("torch_dtype", None)
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    write_index(out, copy_tensors(snap, out, lambda k: k.startswith(DECODER)))
    copy_files(snap, out, SKIP_FILES | {"processor_config.json"} | {f for f in os.listdir(snap) if f.endswith(".py")})
    print(f"saved {out}")


def assemble(dec, out):
    # BF16 or W4A16 STEP3 decoder folder -> full Step3-VL checkpoint with the original BF16 vision weights
    snap = snapshot(MODELS["step3"]["hf"])
    os.makedirs(out, exist_ok=True)
    wmap = copy_tensors(dec, out, lambda k: True, "decoder-")
    wmap.update(copy_tensors(snap, out, lambda k: not k.startswith(DECODER), "vision-"))
    write_index(out, wmap)
    copy_files(snap, out)
    cfg = json.load(open(f"{snap}/config.json"))
    qcfg = json.load(open(f"{dec}/config.json")).get("quantization_config")
    if qcfg:
        qcfg["ignore"] = list(qcfg.get("ignore", [])) + ["re:.*vision_model.*", "re:.*vit_large_projector.*",
                                                         "re:.*lm_head"]
        cfg["quantization_config"] = qcfg
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    print(f"saved {out}")


def last_logits(model, tok, key, rows):
    # model, rows -> next-token logits after each short question-only prompt
    import torch
    out = []
    with torch.no_grad():
        for r in rows:
            text = render(tok, key, [{"role": "user", "content": r["question"]}])
            ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]])
            out.append(model(input_ids=ids, logits_to_keep=1).logits[0, -1].float())
    return torch.stack(out)


def merge(key):
    # LoRA adapter + BF16 base -> merged BF16 checkpoint, checked against base + adapter
    import torch, transformers
    from peft import PeftModel
    from transformers import AutoTokenizer
    cls = getattr(transformers, MODELS[key]["auto"])
    tok = AutoTokenizer.from_pretrained(train_base(key))
    rows = read_jsonl(f"{DATA}/prompts/val.jsonl")[:CHECK_PROMPTS]
    model = PeftModel.from_pretrained(cls.from_pretrained(train_base(key), dtype=torch.bfloat16), lora_dir(key))
    before = last_logits(model, tok, key, rows)
    model = model.merge_and_unload()
    after = last_logits(model, tok, key, rows)
    agree = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
    print(f"merge check on {len(rows)} prompts: top-1 agreement {agree:.3f}, "
          f"max |logit diff| {(before - after).abs().max().item():.4f}")
    out = f"{BUILD}/merged/step3-decoder" if key == "step3" else merged_dir(key)
    model.save_pretrained(out)
    if key == "step3":
        tok.save_pretrained(out)
        assemble(out, merged_dir(key))
    else:
        copy_files(snapshot(MODELS[key]["hf"]), out, SKIP_FILES | set(os.listdir(out)))
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description="STEP3 decoder extraction, LoRA merge, STEP3 reassembly")
    ap.add_argument("cmd", choices=["decoder", "merge"])
    ap.add_argument("--model", choices=list(MODELS))
    args = ap.parse_args()
    if args.cmd == "decoder":
        decoder()
    else:
        merge(args.model)


if __name__ == "__main__":
    main()
