# 🔭 Parallax

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76B900)
![vLLM](https://img.shields.io/badge/serving-vLLM-6E56CF)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

Chat with your PDFs. Ask a question, get the answer and the pages it came from,
even when it's spread across many pages and many files.

## Features

- **Drop in any PDF:** reports, scans, slides and forms
- **Reads everything:** text, tables, charts and images
- **Connects the dots:** answers that span pages and documents
- **Shows its sources:** every answer cites the PDF and page
- **Gets smarter over time:** the more you add, the better it answers
- **Always on:** upload a PDF and it's searchable in minutes
- **Runs on one GPU:** a single 12 GB card is enough

## Quick start

You need Linux, an NVIDIA GPU with 12 GB or more, a driver for CUDA 13 (580 or newer),
Docker and the NVIDIA Container Toolkit.

```bash
docker/build.sh            # fails outright if no usable GPU is found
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
POST /search        the answer and the pages it came from
POST /retrieve      the matching passages, tables and images, without an answer
GET  /health        200 while the backend is up
```

## Repository layout

```text
src/parallax/
├── main.py     the backend: the HTTP API, serving until stopped
├── cli/        parallax add | run | chat | serve | status | doctor
├── config/     Settings: paths, models, endpoints, PARALLAX_* overrides
├── corpus/     the folder of PDFs the index is built from
├── parsing/    Docling service, page features (text, tables, figures), feature DB
├── pipeline/   GPU lock, staging areas, workers: the event-driven ingest
├── models/     vLLM server, LLM client, embedder, cross-encoder
├── rag/        LightRAG engine, provenance (chunk → PDF page), BM25, graph walk, generator
├── learning/   hop judgments → training data → background cross-encoder retraining
└── api/        FastAPI app and service
tests/          unit and pipeline tests
docker/         build.sh (GPU-gated build), entrypoint, GPU check, model download
pins.json       every Hugging Face model, pinned to a commit
requirements*.txt   pinned Python environments: main, Docling, vLLM
```

## Dependencies

All pinned: Python packages in `requirements*.txt`, models by commit in
`pins.json`.

- [Docling](https://github.com/docling-project/docling): PDF layout, tables,
  figures and OCR, run as `docling-serve` in its own environment
- [LightRAG](https://github.com/HKUDS/LightRAG): knowledge-graph construction
  and storage
- [vLLM](https://github.com/vllm-project/vllm): serves the LLM, in its own
  environment
- [Qwen3.5-9B AWQ 4-bit](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit):
  the vision-language model, for extraction and answers
- [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) embeddings
  via sentence-transformers, and [bm25s](https://github.com/xhluca/bm25s) for
  lexical search
