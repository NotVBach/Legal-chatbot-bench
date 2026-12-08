import argparse, collections, os, shutil, subprocess

from core.common import DATA, RESULTS, normalize_answer, read_jsonl, stem, write_csv, write_jsonl

EXT = f"{DATA}/extraction"
IMAGE_FORMATS = {"image", "pdf_scan"}
LEGACY = {".doc": "docx", ".ppt": "pptx"}
MAX_PAGES = 4
DPI = 200


def pages(spec, n):
    # 1-based "1-3,5" or None, page count -> 0-based page indexes
    if not spec:
        return list(range(n))
    out = []
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out += range(int(a) - 1, int(b or a))
    return [p for p in out if p < n]


def convert_legacy(path):
    # .doc/.ppt file -> .docx/.pptx path converted by headless LibreOffice
    ext = os.path.splitext(path)[1].lower()
    if ext not in LEGACY:
        return path
    out = f"{EXT}/converted"
    os.makedirs(out, exist_ok=True)
    subprocess.run(["soffice", "--headless", "--convert-to", LEGACY[ext], "--outdir", out, path], check=True)
    return f"{out}/{os.path.splitext(os.path.basename(path))[0]}.{LEGACY[ext]}"


def converter():
    # -> Docling converter with OCR switched off
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def to_markdown(conv, path, spec):
    # text-format file, page range -> Markdown, tables kept as Markdown tables
    kw = {}
    if path.lower().endswith(".pdf") and spec:
        idx = pages(spec, 10 ** 6)
        kw["page_range"] = (min(idx) + 1, max(idx) + 1)
    return conv.convert(path, **kw).document.export_to_markdown()


def to_images(path, fmt, spec, out):
    # scanned PDF rendered at DPI, or photo copied -> out/p001.png ...
    os.makedirs(out, exist_ok=True)
    if fmt == "image":
        shutil.copy(path, f"{out}/p001{os.path.splitext(path)[1].lower()}")
        return
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    for i, p in enumerate(pages(spec, len(pdf))[:MAX_PAGES]):
        pdf[p].render(scale=DPI / 72).to_pil().save(f"{out}/p{i + 1:03d}.png")


def parse():
    items = read_jsonl(f"{EXT}/items.jsonl")
    if not items:
        raise SystemExit(f"no {EXT}/items.jsonl: see docs/RUN.md for the lawyer's item format")
    files = {}
    for it in items:
        files.setdefault(it["file"], it)  # the first item of a file carries its page/sheet range
    conv = converter()
    for file, it in files.items():
        path, s = f"{EXT}/files/{file}", stem(file)
        if it["format"] in IMAGE_FORMATS:
            to_images(path, it["format"], it.get("pages"), f"{EXT}/pages/{s}")
        else:
            os.makedirs(f"{EXT}/parsed", exist_ok=True)
            md = to_markdown(conv, convert_legacy(path), it.get("pages"))
            open(f"{EXT}/parsed/{s}.md", "w", encoding="utf-8").write(md)
        print(f"parsed {file}")

    cov, per_format = [], collections.defaultdict(list)
    for it in items:
        if it["format"] in IMAGE_FORMATS or it["answer"] is None:
            continue
        md = normalize_answer(open(f"{EXT}/parsed/{stem(it['file'])}.md", encoding="utf-8").read())
        covered = int(normalize_answer(it["answer"]) in md)
        cov.append({"id": it["id"], "covered": covered})
        per_format[it["format"]].append(covered)
    write_jsonl(f"{EXT}/coverage.jsonl", cov)
    rows = [{"format": f, "items": len(v), "coverage": round(sum(v) / len(v), 4)} for f, v in sorted(per_format.items())]
    write_csv(f"{RESULTS}/parser_coverage.csv", rows)
    for r in rows:
        print(r)


def main():
    argparse.ArgumentParser(description="uploaded files -> Docling Markdown (OCR off) or page images").parse_args()
    parse()


if __name__ == "__main__":
    main()
