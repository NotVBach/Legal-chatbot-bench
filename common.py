import csv, json, os, re, unicodedata

DATA = "data"
BUILD = "build"
RESULTS = "results"
MAX_NEW = 1024
PASSAGE_CHARS = 1500
# modules that are never fine-tuned or quantized: vision, audio, projectors, Qwen3.5 MTP
FROZEN = r".*(visual|vision|embed_audio|projector|mtp).*"

MODELS = {
    "qwen": {
        "hf": "Qwen/Qwen3.5-9B",
        "auto": "AutoModelForMultimodalLM",
        "chat": {"enable_thinking": False},
        "suffix": "",
        "ignore": ["re:.*lm_head", "re:.*embed_tokens", "re:.*visual.*", "re:.*linear_attn.in_proj_a",
                   "re:.*linear_attn.in_proj_b", "re:.*mtp.*"],
        "drafters": {"mtp": {"method": "mtp"}},
        "main_drafter": "mtp",
    },
    "gemma": {
        "hf": "google/gemma-4-12B-it",
        "auto": "AutoModelForMultimodalLM",
        "chat": {"enable_thinking": False},
        "suffix": "",
        "ignore": ["re:.*lm_head", "re:.*embed_tokens", "re:.*vision_embedder.*", "re:.*embed_vision.*",
                   "re:.*embed_audio.*"],
        "drafters": {"eagle3": {"method": "eagle3", "model": f"{BUILD}/drafter/gemma/best"},
                     "assistant": {"method": "mtp", "model": "google/gemma-4-12B-it-assistant"},
                     "bccard": {"method": "eagle3", "model": "BCCard/MoAI-gemma-4-12B-it-speculator.eagle3"}},
        "main_drafter": "eagle3",
    },
    "step3": {
        "hf": "stepfun-ai/Step3-VL-10B",
        "auto": "AutoModelForCausalLM",  # the extracted Qwen3 decoder
        "chat": {},
        "suffix": "\n</think>\n",  # template ends with "<think>\n": close an empty think block
        "ignore": ["re:.*lm_head", "re:.*embed_tokens"],
        "drafters": {"eagle3": {"method": "eagle3", "model": f"{BUILD}/drafter/step3/best"},
                     "redhat": {"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3"},
                     "tengyunw": {"method": "eagle3", "model": "Tengyunw/qwen3_8b_eagle3"}},
        "main_drafter": "eagle3",
    },
}

REFUSAL = "Không đủ căn cứ trong các văn bản được cung cấp để trả lời câu hỏi này."
SYSTEM_RAG = f"""Bạn là trợ lý pháp lý trả lời câu hỏi pháp luật của người dân Việt Nam. Người hỏi thường không phải luật sư: họ cần một câu trả lời đúng, ngắn gọn, kèm điều luật làm căn cứ để tự kiểm tra lại.

Tin nhắn của người dùng có hai phần:
- <documents>: các đoạn văn bản pháp luật do hệ thống tìm kiếm trả về. Mỗi đoạn nằm trong một thẻ <document> ghi tên văn bản (law) và số điều (article). Thường chỉ một vài đoạn liên quan đến câu hỏi, các đoạn còn lại không liên quan.
- <question>: câu hỏi, ở cuối tin nhắn. Thuộc tính type cho biết loại câu hỏi: Đúng/Sai, Trắc nghiệm hoặc Tự luận.

Cách trả lời:
1. Đọc câu hỏi, rồi tìm đoạn văn bản quy định trực tiếp vấn đề được hỏi.
2. Chỉ dựa vào nội dung các đoạn văn bản được cung cấp. Khi điều bạn nhớ khác với văn bản, làm theo văn bản.
3. Viết câu trả lời theo định dạng sau:
   - Dòng đầu tiên là câu trả lời. Đúng/Sai: chỉ ghi "Đúng" hoặc "Sai". Trắc nghiệm: chỉ ghi chữ cái của phương án đúng. Tự luận: trả lời thẳng vào câu hỏi trong 1 đến 3 câu, dùng thuật ngữ của văn bản.
   - Tiếp theo là một dòng trống.
   - Dòng cuối cùng ghi căn cứ theo mẫu "Căn cứ: Điều <số> <tên văn bản>." Khi dùng nhiều điều, ngăn cách các điều bằng dấu chấm phẩy.
4. Nếu không đoạn nào quy định vấn đề được hỏi, chỉ viết đúng câu: "{REFUSAL}" Khi đó, câu này là câu trả lời đúng và tốt hơn một câu trả lời đoán.
5. Viết hoàn toàn bằng tiếng Việt. Câu trả lời của bạn chỉ gồm phần nằm bên trong thẻ <answer> như trong các ví dụ.

Các ví dụ dưới đây dùng một văn bản giả định, chỉ để minh họa định dạng.

<example_documents>
<document index="1" law="Luật Ví dụ số 01/2000/QH10" article="4">
Điều 4. Cấp giấy phép nuôi ong
Cá nhân từ đủ 18 tuổi trở lên được cấp giấy phép nuôi ong trong khu dân cư. Giấy phép có thời hạn 05 năm.
</document>
<document index="2" law="Luật Ví dụ số 01/2000/QH10" article="9">
Điều 9. Phí cấp giấy phép
Phí cấp giấy phép nuôi ong là 200.000 đồng. Người khuyết tật được miễn phí.
</document>
</example_documents>

<example>
<question type="Đúng/Sai">Người 16 tuổi được cấp giấy phép nuôi ong trong khu dân cư.</question>
<answer>
Sai

Căn cứ: Điều 4 Luật Ví dụ số 01/2000/QH10.
</answer>
</example>

<example>
<question type="Trắc nghiệm">Giấy phép nuôi ong có thời hạn bao lâu?
A. 01 năm
B. 03 năm
C. 05 năm
D. 10 năm</question>
<answer>
C

Căn cứ: Điều 4 Luật Ví dụ số 01/2000/QH10.
</answer>
</example>

<example>
<question type="Tự luận">Người khuyết tật xin giấy phép nuôi ong có phải nộp phí không?</question>
<answer>
Không. Người khuyết tật được miễn phí cấp giấy phép nuôi ong.

Căn cứ: Điều 9 Luật Ví dụ số 01/2000/QH10.
</answer>
</example>

<example>
<question type="Tự luận">Nơi nuôi ong phải cách trường học tối thiểu bao nhiêu mét?</question>
<answer>
{REFUSAL}
</answer>
</example>
"""
SYSTEM_EXTRACT = """Bạn hỗ trợ luật sư kiểm tra thông tin trong tài liệu do người dùng tải lên: văn bản pháp luật, công văn, bảng biểu, trang trình chiếu hoặc ảnh chụp. Luật sư sẽ đối chiếu câu trả lời của bạn với tài liệu gốc, nên câu trả lời phải được chép đúng từng chữ từ tài liệu.

Tài liệu nằm ở đầu tin nhắn: văn bản dạng Markdown trong thẻ <document>, hoặc ảnh các trang theo thứ tự. Câu hỏi nằm trong thẻ <question> ở cuối tin nhắn.

Cách trả lời:
1. Tìm chỗ trong tài liệu chứa thông tin được hỏi: phần đầu văn bản, phần nội dung, bảng biểu hoặc phần chữ ký.
2. Chép nguyên văn phần ngắn nhất trả lời được câu hỏi, ví dụ một số hiệu, một ngày, một con số kèm đơn vị, một tên người, tên cơ quan hoặc một cụm từ. Giữ nguyên chữ hoa, dấu và cách viết ngày, số như trong tài liệu.
3. Kiểm tra lại: phần bạn chép phải xuất hiện nguyên văn trong tài liệu, không lấy từ câu hỏi. Nếu tài liệu không có thông tin được hỏi, câu trả lời là {"answer": null}. Khi đó, đây là câu trả lời đúng và tốt hơn một câu trả lời đoán.
4. Trả lời bằng đúng một đối tượng JSON trên một dòng: {"answer": "<phần chép nguyên văn>"}

Các ví dụ dưới đây dùng một tài liệu giả định, chỉ để minh họa cách tìm và chép câu trả lời.

<example_document>
ỦY BAN NHÂN DÂN TỈNH VÍ DỤ
Số: 12/2024/QĐ-UBND

QUYẾT ĐỊNH
Ban hành giá dịch vụ trông giữ xe

| Loại xe | Giá (đồng/lượt) |
|---|---|
| Xe đạp | 2.000 |
| Xe máy | 5.000 |

Điều 3. Quyết định này có hiệu lực kể từ ngày 01 tháng 3 năm 2024.

TM. ỦY BAN NHÂN DÂN
CHỦ TỊCH
Trần Thị B
</example_document>

<example>
<question>Số hiệu của văn bản là gì?</question>
<answer>{"answer": "12/2024/QĐ-UBND"}</answer>
</example>

<example>
<question>Giá trông giữ xe máy là bao nhiêu đồng một lượt?</question>
<answer>{"answer": "5.000"}</answer>
</example>

<example>
<question>Ai ký quyết định này?</question>
<answer>{"answer": "Trần Thị B"}</answer>
</example>

<example>
<question>Giá trông giữ ô tô là bao nhiêu?</question>
<answer>{"answer": null}</answer>
<why>Bảng chỉ có xe đạp và xe máy, không có ô tô.</why>
</example>

<bad_example>
<question>Quyết định có hiệu lực từ ngày nào?</question>
<answer>{"answer": "Quyết định này có hiệu lực kể từ ngày 01 tháng 3 năm 2024."}</answer>
<why>Sai vì chép cả câu. Câu trả lời đúng chỉ là phần ngắn nhất, giữ nguyên cách viết trong tài liệu: {"answer": "01 tháng 3 năm 2024"}</why>
</bad_example>

Câu trả lời của bạn chỉ gồm đối tượng JSON, không có thẻ <answer>."""
# short format reminder placed after the question, so instructions and question come last
TYPE_HINT = {"Đúng/Sai": "Dòng đầu tiên chỉ ghi \"Đúng\" hoặc \"Sai\", dòng cuối cùng ghi căn cứ.",
             "Trắc nghiệm": "Dòng đầu tiên chỉ ghi chữ cái của phương án đúng, dòng cuối cùng ghi căn cứ."}


def read_jsonl(path):
    # jsonl path -> list of rows, [] if missing
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if os.path.exists(path) else []


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def hub_file(repo, path):
    # dataset repo, file path -> local cached file
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, path, repo_type="dataset")


def snapshot(model_id):
    # model id or local folder -> local folder with its config, tokenizer and safetensors files
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.py"])


def norm(text):
    # text -> NFC, lowercase, single spaces
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text)).lower()).strip()


def doc_number(text):
    # "Luật ... số 54/2024/QH15" -> "54/2024/qh15", None if there is no document number
    m = re.search(r"\d+\s*/\s*\d{4}\s*/\s*[\wđĐ]+(?:\s*-\s*[\wđĐ]+)*", unicodedata.normalize("NFC", str(text)))
    return re.sub(r"\s+", "", m.group(0)).lower() if m else None


def doc_key(law):
    # law name or id -> key that is equal for the same legal document
    return doc_number(law) or norm(law)


def normalize_answer(text):
    # extracted answer -> comparable form: NFC/lower/spaces, dates YYYY-MM-DD, plain numbers, no spaces around / -
    t = norm(text).strip(" .;:,\"'")
    t = re.sub(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
               lambda m: f"{m[3]}-{int(m[2]):02d}-{int(m[1]):02d}", t)
    t = re.sub(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b", lambda m: f"{m[3]}-{int(m[2]):02d}-{int(m[1]):02d}", t)
    t = re.sub(r"(?<=\d)\.(?=\d{3}(\D|$))", "", t)
    return re.sub(r"\s*([/-])\s*", r"\1", t)


def stem(file):
    # extraction item file path -> flat name used for its parsed Markdown and page images
    return file.replace("/", "__")


def train_base(key):
    # model key -> BF16 weights that LoRA is trained on and merged into
    return f"{BUILD}/base/step3-decoder" if key == "step3" else MODELS[key]["hf"]


def lora_dir(key):
    return f"{BUILD}/lora/{key}"


def merged_dir(key):
    return f"{BUILD}/merged/{key}"


def w4a16_dir(key, decoder=False):
    # model key -> final model folder: QLoRA merged, W4A16; decoder=True: STEP3's plain Qwen3 decoder
    return f"{BUILD}/w4a16/{key}{'-decoder' if decoder else ''}-qlora"


def max_model_len():
    # -> --max-model-len measured by `prompts.py lengths`, 16384 before it is measured
    path = f"{DATA}/prompts/lengths.json"
    return json.load(open(path))["max_model_len"] if os.path.exists(path) else 16384


def documents_block(passages):
    # passages -> <documents> block, one <document> per passage
    def attr(x):
        return str(x).replace('"', "'")
    docs = "\n".join(f'<document index="{i + 1}" law="{attr(p["law"])}" article="{attr(p["article"])}">\n'
                     f'{p["text"].strip()}\n</document>' for i, p in enumerate(passages))
    return f"<documents>\n{docs}\n</documents>"


def question_block(row):
    # row with question, type, choices -> <question> block + format reminder for yes/no and multiple choice
    q = row["question"].strip()
    if row.get("choices"):
        q += "\n" + "\n".join(f"{k}. {v}" for k, v in row["choices"].items())
    hint = TYPE_HINT.get(row.get("type"), "")
    return f'<question type="{row.get("type", "Tự luận")}">{q}</question>' + (f"\n{hint}" if hint else "")


def rag_messages(row):
    # row with question, type, choices, passages -> chat messages, documents first, question last
    user = f"{documents_block(row['passages'])}\n\n{question_block(row)}"
    return [{"role": "system", "content": SYSTEM_RAG}, {"role": "user", "content": user}]


def extract_messages(item, n_images=0, doc=None):
    # extraction item, page image count or Markdown -> chat messages, document first, question last
    question = f"<question>{item['question'].strip()}</question>"
    if n_images:
        content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": question}]
    else:
        content = f"<document>\n{doc.strip()}\n</document>\n\n{question}"
    return [{"role": "system", "content": SYSTEM_EXTRACT}, {"role": "user", "content": content}]


def render(tok, key, messages):
    # tokenizer/processor, model key, messages -> prompt text ending where the answer starts
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   **MODELS[key]["chat"]) + MODELS[key]["suffix"]


def turn_end(tok, key):
    # tokenizer -> text the chat template writes right after an answer, e.g. "<|im_end|>"
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "ZQXJ"}]
    end = tok.apply_chat_template(msgs, tokenize=False, **MODELS[key]["chat"]).split("ZQXJ")[-1].strip()
    return end or tok.eos_token


def vllm_text(tok, text):
    # rendered prompt -> same prompt without a leading BOS when the tokenizer adds BOS itself, to avoid two BOS
    bos = tok.bos_token
    adds = bos and tok("a")["input_ids"][:1] == [tok.bos_token_id]
    return text[len(bos):] if adds and text.startswith(bos) else text
