# 🔭 Parallax

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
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
the container refuses to start without a usable GPU.

```bash
docker compose build       # or `docker build -t parallax .`; no GPU needed
docker compose up          # API on http://localhost:8000
curl -F file=@Earnings_Report.pdf localhost:8000/pdfs
curl -H 'content-type: application/json' -d '{"question": "What was Q3 revenue?"}' localhost:8000/search
```

Or run it locally:

```bash
pip install -e .
parallax doctor                       # checks the GPU, the models and the vLLM / Docling environments
parallax add Earnings_Report.pdf      # add a PDF
parallax serve                        # start the backend; added and uploaded PDFs are ingested automatically
parallax chat                         # or ask from the terminal
```

### HTTP API

```text
POST /pdfs          upload a PDF; it is ingested in the background
GET  /pdfs          every PDF and its state: queued, parsing, ingesting, searchable or failed
GET  /index         ingest progress
POST /search        the answer and the pages it came from (503 while a PDF is being parsed)
POST /retrieve      the matching passages, tables and images, without an answer (503 likewise)
GET  /health        200 while the backend is up
```

## Dependencies

- [Docling](https://github.com/docling-project/docling): pulls text, tables
  and figures out of every page, with OCR for scanned PDFs
- [LightRAG](https://github.com/HKUDS/LightRAG): knowledge-graph construction
  and storage
- [vLLM](https://github.com/vllm-project/vllm): runs the language model fast
  on one GPU
- [Qwen3.5-9B AWQ 4-bit](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit):
  the vision-language model, for extraction and answers
- [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) embeddings
  via sentence-transformers, and [bm25s](https://github.com/xhluca/bm25s) for
  lexical search
