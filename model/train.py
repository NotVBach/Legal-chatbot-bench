import argparse, json

from core.common import DATA, FROZEN, MODELS, lora_dir, rag_messages, read_jsonl, render, train_base, turn_end

MAX_LEN = 4096
EPOCHS = 2
LR = 2e-4
RANK = 16
ACCUM = 16
EVAL_EVERY = 200
PATIENCE = 3
SKIP_4BIT = ["lm_head", "visual", "vision_embedder", "embed_vision", "embed_audio"]


def encode(tok, key, rows, end):
    # rows -> [{"input_ids": prompt + answer ids, "n_answer": answer length}], rows over MAX_LEN dropped
    out = []
    for r in rows:
        p = tok(render(tok, key, rag_messages(r)), add_special_tokens=False)["input_ids"]
        a = tok(r["target"] + end, add_special_tokens=False)["input_ids"]
        if len(p) + len(a) <= MAX_LEN:
            out.append({"input_ids": p + a, "n_answer": len(a)})
    print(f"{len(out)}/{len(rows)} rows fit in {MAX_LEN} tokens")
    return out


def collate(batch):
    # one encoded row -> model inputs, batch size 1, no padding
    import torch
    ids = torch.tensor([batch[0]["input_ids"]])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "n_answer": torch.tensor([batch[0]["n_answer"]])}


def answer_trainer():
    # -> Trainer whose loss is cross-entropy on the answer tokens only; logits are computed only there
    import torch.nn.functional as F
    from transformers import Trainer

    class AnswerTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            k = int(inputs.pop("n_answer")[0]) + 1
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=k)
            logits = out.logits[0, :-1].float()
            loss = F.cross_entropy(logits, inputs["input_ids"][0, 1 - k:])
            return (loss, out) if return_outputs else loss

    return AnswerTrainer


def load_4bit(key):
    # model key -> NF4 base model on cuda:0, vision parts and lm_head stay BF16
    import torch, transformers
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=SKIP_4BIT)
    cls = getattr(transformers, MODELS[key]["auto"])
    return cls.from_pretrained(train_base(key), quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})


def train(key):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, EarlyStoppingCallback, TrainingArguments

    tok = AutoTokenizer.from_pretrained(train_base(key))
    end = turn_end(tok, key)
    train_set = encode(tok, key, read_jsonl(f"{DATA}/prompts/train.jsonl"), end)
    val_set = encode(tok, key, read_jsonl(f"{DATA}/prompts/val.jsonl"), end)
    first = train_set[0]
    print(f"turn end {end!r}; first answer: {tok.decode(first['input_ids'][-first['n_answer']:])[:200]!r}")

    model = load_4bit(key)
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0,
                                             target_modules="all-linear", exclude_modules=FROZEN,
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    out = lora_dir(key)
    args = TrainingArguments(
        output_dir=f"{out}/ckpt", num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine",
        warmup_steps=50, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=ACCUM, optim="paged_adamw_8bit", bf16=True, logging_steps=10,
        eval_strategy="steps", eval_steps=EVAL_EVERY, save_strategy="steps", save_steps=EVAL_EVERY,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", remove_unused_columns=False, label_names=["n_answer"],
        prediction_loss_only=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = answer_trainer()(model=model, args=args, train_dataset=train_set, eval_dataset=val_set,
                               data_collator=collate, callbacks=[EarlyStoppingCallback(PATIENCE)])
    trainer.train()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    log = [h for h in trainer.state.log_history if "eval_loss" in h]
    json.dump({"best_eval_loss": trainer.state.best_metric, "steps": trainer.state.global_step, "evals": log},
              open(f"{out}/train_log.json", "w"), indent=1)
    print(f"saved {out}, best val loss {trainer.state.best_metric}")


def main():
    ap = argparse.ArgumentParser(description="QLoRA on RAFT data (one GPU: set CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    train(ap.parse_args().model)


if __name__ == "__main__":
    main()
