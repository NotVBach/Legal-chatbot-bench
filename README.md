## Vietnamese legal LLM bench

### Overview
Test some open models (arround 10B) for Vietnamese legal question answering with RAG. Models are fine-tuned with QLoRA, quantized to W4A16 and tested with vLLM.

### 1. Material
##### Dataset
- **Corpus:** ALQAC 2023–2025 law articles + articles of [thangvip/vietnamese-legal-qa](https://huggingface.co/datasets/thangvip/vietnamese-legal-qa), duplicates merged.
- **Training (RAFT):** ALQAC train + thangvip QA pairs , split by legal document so no test document is seen in training.
- **Test:** [ALQAC](https://huggingface.co/datasets/nguyenlab/ALQAC) public + private test; optional lawyer written fresh-law set (2025–2026 laws).
- **Retriever score:** [Zalo Legal Text Retrieval](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn).
- **Closed-book check:** [VLegal-Bench](https://huggingface.co/datasets/CMC-OPENAI/VLegal-Bench).
- **Extraction:** lawyer-labelled Word, PDF (digital and scanned), image, CSV, XLSX and PowerPoint files, 5 questions each.

##### Models
| | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) | [Step3-VL-10B](https://huggingface.co/stepfun-ai/Step3-VL-10B) |
|---|---|---|---|
| Drafter  | built-in MTP | EAGLE-3 | EAGLE-3  |

- Retriever:  bge-m3.
- Judge: [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) calibrated against a lawyer on 100 answers.

### 2. Method
```
Retrieval -> QLoRA -> Merge -> W4A16 ----> Accuracy
                                      |--> Extraction
                                      |--> Drafter -> Speed
```

### 3. Result
| Model | Correctness (%) | Tok/s | TTFT (s) | Time per question (s) |
|---|---|---|---|---|
| Qwen3.5-9B  | 76.82 | 54 | 0.92 | 1.71 |
| Gemma-4-12B-it| 77.83 | 40 | 1.23 | 2.26 |
| Step3-VL-10B | 72.78 | 59 | 0.91 | 1.52 |

<!-- 
**Expected values, not measured yet**: replace them with the real runs. Correctness: test condition c1, 95% bootstrap CI in brackets.
Speed: one user (one request at a time), best k, each model on one RTX 3090 (GPU 2).
Tok/s: output tokens per second. TTFT and time per question: medians, time per question = from sending the question to the last token.
Peak mem: that GPU, weights + drafter + KV cache + CUDA graphs. vLLM reserves 90% of the GPU, so it is about the same for every model.

##### Extraction: uploaded files (`results/extract_scores.csv`)
| Model | Text files (%) | Text, parser covered (%) | Images & scans (%) | Token F1 | "Not found" correct (%) | JSON fail (%) |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (QLoRA) | – | – | – | – | – | – |
| Gemma 4 12B (QLoRA) | – | – | – | – | – | – |
| Step3-VL-10B (QLoRA) | – | – | – | – | – | – |

"–" = not run yet. Exact match after normalization, 95% bootstrap CI. Text, parser covered: only items whose answer appears in the Docling Markdown.
Token F1: free-text answers only. "Not found" correct: share of items with no answer in the file where the model said so. -->

