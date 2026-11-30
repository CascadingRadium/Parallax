# 🔭 Parallax

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76B900)
![vLLM](https://img.shields.io/badge/serving-vLLM-6E56CF)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

Ask your PDFs anything. Get grounded answers, cited to the page, across every file.

## Features

- **Drop in any PDF:** reports, scans, slides and forms
- **Reads everything:** text, tables, charts and images
- **Connects the dots:** answers that span pages and documents
- **Shows its sources:** every answer cites the PDF and page
- **Gets smarter over time:** the more you add, the better it answers
- **Always on:** upload a PDF and it's searchable in minutes
- **Runs on one GPU:** a single 12 GB card is enough, and 16 GB + card is recommended

## Quick start

Building the image needs only Docker and works on any machine, GPU or not. Running it needs Linux,
an NVIDIA GPU with 12 GB or more, a driver for CUDA 13 (580 or newer) and the NVIDIA Container Toolkit;
the container refuses to start without a usable GPU. The HTTP API is specified in [`openapi.yaml`](openapi.yaml).

```bash
docker compose up                                         # API on http://parallax:8000
curl -F file=@Earnings_Report.pdf parallax:8000/ingest    # one PDF per call
curl -H 'content-type: application/json' -d '{"question": "What was Q3 revenue?"}' parallax:8000/chat
```

## Dependencies

- [Docling](https://github.com/docling-project/docling): pulls text, tables
  and figures out of every page, with OCR for scanned PDFs
- [LightRAG](https://github.com/HKUDS/LightRAG): knowledge-graph construction
  and storage
- [vLLM](https://github.com/vllm-project/vllm): runs the language model fast
  on one GPU
- [Qwen3.5-4B AWQ 4-bit](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit):
  the vision-language model, for extraction and answers
- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
  embeddings, served by [Infinity](https://github.com/michaelfeil/infinity)
- [gte-reranker-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base):
  the base of the fine-tuned graph walker behind `mode: walk`, served by the `walker` service, which downloads the
  checkpoint from the private Hugging Face repo `CascadingRadium/parallax-walker` at a pinned revision (export `HF_TOKEN`
  before `docker compose up`)

## Tests

`test/test_parallax.py` runs every test with all external services mocked, and fails below 100% line and branch coverage.

```bash
pip install -e ".[walker,dev]"
python -m pytest
```
