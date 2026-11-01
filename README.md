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
docker compose up          # API on http://localhost:8000
curl -F file=@Earnings_Report.pdf localhost:8000/ingest    # one PDF per call
curl -F file=@Earnings_Report.pdf -F layout=@layout.tar localhost:8000/ingest    # skip Docling and use a prebuilt layout tar
curl localhost:8000/metrics    # searchable, failed and ingesting PDF counts
curl -H 'content-type: application/json' -d '{"question": "What was Q3 revenue?"}' localhost:8000/chat
curl -H 'content-type: application/json' -d '{"question": "What was Q3 revenue?", "mode": "hybrid", "limit": 40}' localhost:8000/retrieve    # mode is mix, naive or hybrid; limit caps the chunks returned
curl -X POST localhost:8000/clear    # delete every PDF and the whole index; 409 while anything is ingesting
curl -X POST -o backup.tar localhost:8000/backup    # download the PDFs and the index as one tar
curl -F file=@backup.tar localhost:8000/restore    # 409 unless the index is empty
curl localhost:8000/health    # 503 until the LLM, Docling and the encoder all answer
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