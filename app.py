import argparse, gc, json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")  # never GPUs 0 and 1
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

from core.common import (DATA, MAX_NEW, MODELS, extract_messages, max_model_len, rag_messages, read_jsonl, render,
                         vllm_text, w4a16_dir)

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PLAIN = {".txt", ".md"}
NOT_FOUND = "Không tìm thấy thông tin này trong tài liệu."


def retrieve(question):
    # question -> top passages from the law corpus: bge-m3 dense top-50, then reranker
    import numpy as np
    from prep.prompts import TOP, passages
    from prep.retrieve import INDEX, article_text, models, rank
    if not os.path.exists(f"{INDEX}/emb.npy"):
        raise SystemExit(f"no {INDEX}: run `python -m prep.retrieve index` first (docs/RUN.md, section 2)")
    corpus = {a["id"]: a for a in read_jsonl(f"{DATA}/corpus.jsonl")}
    ids = json.load(open(f"{INDEX}/ids.json"))
    texts = [article_text(corpus[i]) for i in ids]
    enc, rer = models()
    ranked = rank([question], ids, texts, np.load(f"{INDEX}/emb.npy"), enc, rer)[0]
    return passages(ranked[:TOP], corpus)


def read_file(path):
    # uploaded file -> (Markdown, None) or (None, page images); photos and scanned PDFs become images
    from PIL import Image
    from bench.generate import MAX_PAGES
    from prep.parse import DPI, convert_legacy, converter, to_markdown
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGES:
        return None, [Image.open(path).convert("RGB")]
    if ext in PLAIN:
        return open(path, encoding="utf-8").read(), None
    if ext == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(path)
        pages = [pdf[i] for i in range(min(len(pdf), MAX_PAGES))]
        if not any(p.get_textpage().get_text_range().strip() for p in pages):
            return None, [p.render(scale=DPI / 72).to_pil().convert("RGB") for p in pages]
    return to_markdown(converter(), convert_legacy(path), None), None


def answer(key, question, file):
    # model key, question, optional file -> answer text; no file: RAG over the corpus, file: answer from the file
    import torch
    from bench.generate import EXTRACT_LEN, load, run
    from bench.judge import answer_text
    from bench.score import parse_answer
    path = w4a16_dir(key)
    if not os.path.isdir(path):
        raise SystemExit(f"no final model {path}: build it first (docs/RUN.md, sections 4-6)")
    images = None
    if file:
        doc, images = read_file(file)
        msgs = extract_messages({"question": question}, n_images=len(images or []), doc=doc)
    else:
        msgs = rag_messages({"question": question, "passages": retrieve(question)})
    gc.collect()
    torch.cuda.empty_cache()  # frees retriever / Docling memory for vLLM
    llm, tok = load(key, path, EXTRACT_LEN if file else max_model_len())
    prompt = vllm_text(tok, render(tok, key, msgs))
    if images:
        prompt = {"prompt": prompt, "multi_modal_data": {"image": images}}
    output = run(llm, [prompt], MAX_NEW)[0]["output"]
    if not file:
        return answer_text(output)
    a, fail = parse_answer(output)
    return output.strip() if fail else a or NOT_FOUND


def main():
    ap = argparse.ArgumentParser(description="Answer one question with a final model (QLoRA merged, W4A16). "
                                             "Without --input_file: RAG over the law corpus. With it: answer from "
                                             "that file.")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--prompt", required=True, help="question, in Vietnamese")
    ap.add_argument("--input_file", help="Word, PDF, image, CSV, XLSX, PowerPoint, .txt or .md file")
    args = ap.parse_args()
    if not args.prompt.strip():
        ap.error("--prompt is empty")
    file = os.path.abspath(args.input_file) if args.input_file else None
    if file and not os.path.isfile(file):
        ap.error(f"no file {args.input_file}")
    os.chdir(ROOT)  # data/ and build/ are relative to the project folder
    print(answer(args.model, args.prompt.strip(), file))


if __name__ == "__main__":
    main()
