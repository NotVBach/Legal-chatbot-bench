import argparse, glob, json, os, statistics, subprocess, threading, time, urllib.request

from core.common import (BUILD, DATA, MAX_NEW, MODELS, RESULTS, max_model_len, rag_messages, read_csv, read_jsonl,
                         render, vllm_text, w4a16_dir, write_csv)
from bench.generate import spec_config

REQUESTS = 40
KS = range(2, 9)
PICK_K = 3
PICK_PROMPTS = 200
OUT = f"{RESULTS}/speed"


def target(key):
    # model key -> final model, STEP3: its decoder
    return w4a16_dir(key, key == "step3")


def serve(path, gpu, port, spec, log):
    # checkpoint, GPU, port, speculative config -> running `vllm serve` process, returned once /health answers
    cmd = ["vllm", "serve", path, "--port", str(port), "--max-model-len", str(max_model_len()),
           "--enable-prefix-caching", "--seed", "0"]
    if spec:
        cmd += ["--speculative-config", json.dumps(spec)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "VLLM_SERVER_DEV_MODE": "1"}
    proc = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(240):
        if proc.poll() is not None:
            raise SystemExit(f"vllm serve exited, see {log}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5)
            return proc
        except OSError:
            time.sleep(5)
    proc.kill()
    raise SystemExit(f"vllm serve did not start, see {log}")


def metric(port, name):
    # server /metrics -> summed value of one counter
    text = urllib.request.urlopen(f"http://localhost:{port}/metrics").read().decode()
    return sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith(name))


def peak_vram(gpu, stop, box):
    # polls nvidia-smi until stop is set; box[0] = peak MiB used on that GPU
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu)],
                             capture_output=True, text=True).stdout.strip()
        box[0] = max(box[0], int(out or 0))
        time.sleep(0.5)


def one(client, model, prompt):
    # one streaming request -> ttft s, e2e s, output tokens
    t0 = time.perf_counter()
    ttft, tokens = None, 0
    stream = client.completions.create(model=model, prompt=prompt, max_tokens=MAX_NEW, temperature=0,
                                       stream=True, stream_options={"include_usage": True})
    for chunk in stream:
        if ttft is None and chunk.choices and chunk.choices[0].text:
            ttft = time.perf_counter() - t0
        if chunk.usage:
            tokens = chunk.usage.completion_tokens
    return ttft or 0.0, time.perf_counter() - t0, tokens


def measure(key, path, gpu, port, drafter, spec, prompts, label):
    # one server config, prompts sent one at a time as one local user -> result row
    from openai import OpenAI
    os.makedirs(OUT, exist_ok=True)
    proc = serve(path, gpu, port, spec, f"{OUT}/{label}.log")
    try:
        client = OpenAI(base_url=f"http://localhost:{port}/v1", api_key="none", timeout=3600)
        for p in prompts[:4]:  # warm-up
            one(client, path, p)
        urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/reset_prefix_cache", method="POST"))
        drafts = metric(port, "vllm:spec_decode_num_drafts_total")
        accepted = metric(port, "vllm:spec_decode_num_accepted_tokens_total")
        stop, box = threading.Event(), [0]
        threading.Thread(target=peak_vram, args=(gpu, stop, box), daemon=True).start()
        stats = [one(client, path, p) for p in prompts]
        stop.set()
        drafts = metric(port, "vllm:spec_decode_num_drafts_total") - drafts
        accepted = metric(port, "vllm:spec_decode_num_accepted_tokens_total") - accepted
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(15)  # let the engine processes release the GPU before the next server
    tpot = [(e - t) / (n - 1) for t, e, n in stats if n > 1]
    row = {"model": key, "target": path, "drafter": drafter, "k": spec["num_speculative_tokens"] if spec else 0,
           "requests": len(stats), "tok_s": round(sum(n for _, _, n in stats) / sum(e for _, e, _ in stats), 1),
           "ttft_ms": round(1000 * statistics.median(t for t, _, _ in stats), 1),
           "tpot_ms": round(1000 * statistics.median(tpot), 2) if tpot else "",
           "e2e_s": round(statistics.median(e for _, e, _ in stats), 2),
           "accept_len": round(1 + accepted / drafts, 3) if drafts else "", "peak_vram_mib": box[0]}
    print(row)
    return row


def prompts_for(key, path, split):
    # model key, checkpoint, prompt set -> rendered prompt texts
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    return [vllm_text(tok, render(tok, key, rag_messages(r))) for r in read_jsonl(f"{DATA}/prompts/{split}.jsonl")]


def save(key, row):
    # new row -> results/speed/<key>.csv, replacing the row of the same drafter and k
    path = f"{OUT}/{key}.csv"
    old = [r for r in read_csv(path) if (r["drafter"], r["k"]) != (row["drafter"], str(row["k"]))]
    write_csv(path, old + [row])


def sweep(key, drafter, gpu, port):
    path = target(key)
    prompts = prompts_for(key, path, "test_c1")[:REQUESTS]
    if drafter == "none":
        save(key, measure(key, path, gpu, port, "none", None, prompts, f"{key}_none"))
        return
    for k in KS:
        save(key, measure(key, path, gpu, port, drafter, spec_config(key, drafter, k), prompts,
                          f"{key}_{drafter}_k{k}"))


def pick(key, gpu, port):
    # EAGLE-3 checkpoints -> build/drafter/<key>/best links to the one with the longest acceptance
    path = target(key)
    prompts = prompts_for(key, path, "val")[:PICK_PROMPTS]
    out = []
    for ckpt in sorted(os.path.dirname(c) for c in glob.glob(f"{BUILD}/drafter/{key}/ckpt/**/config.json", recursive=True)):
        spec = {"method": "eagle3", "model": os.path.abspath(ckpt), "num_speculative_tokens": PICK_K}
        name = os.path.relpath(ckpt, f"{BUILD}/drafter/{key}/ckpt").replace("/", "-")
        row = measure(key, path, gpu, port, "eagle3", spec, prompts, f"{key}_pick_{name}")
        out.append({"checkpoint": ckpt, "accept_len": row["accept_len"], "tok_s": row["tok_s"]})
    if not out:
        raise SystemExit(f"no checkpoints under {BUILD}/drafter/{key}/ckpt")
    write_csv(f"{OUT}/{key}_pick.csv", out)
    best = max(out, key=lambda r: r["accept_len"] or 0)["checkpoint"]
    link = f"{BUILD}/drafter/{key}/best"
    if os.path.islink(link):
        os.remove(link)
    os.symlink(os.path.abspath(best), link)
    print(f"best checkpoint {best} -> {link}")


def main():
    ap = argparse.ArgumentParser(description="speed track: vLLM server, one request at a time, k sweep, checkpoint pick")
    ap.add_argument("cmd", choices=["sweep", "pick"])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--drafter", default="none", help="'none' or a drafter name from common.MODELS")
    ap.add_argument("--gpu", type=int, default=2, help="physical GPU index (only 2 and 3 are ours)")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()
    if args.cmd == "sweep":
        sweep(args.model, args.drafter, args.gpu, args.port)
    else:
        pick(args.model, args.gpu, args.port)


if __name__ == "__main__":
    main()
