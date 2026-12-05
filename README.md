# 🔭 Parallax

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-parallax--walker-FFD21E)](https://huggingface.co/CascadingRadium/parallax-walker)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-parallax--bench-FFD21E)](https://huggingface.co/datasets/CascadingRadium/parallax-bench)

A multimodal search engine that learns to navigate long documents and retrieve interconnected evidence across pages, tables, and figures.

## Features

- **Multi-hop search** — Connect evidence across distant pages.
- **Context-aware retrieval** — Discover contextually relevant evidence.
- **Adaptive traversal** — Learn where to search and when to stop.
- **Multimodal search** — Search text, tables, charts, and images.
- **Document chat** — Ask questions and get evidence-grounded answers.
- **Source traceability** — Retrieve original content with page references.
- **Local deployment** — Run the entire stack on a single 12 GB GPU.

## Quick start

Parallax needs Linux, an NVIDIA GPU with 12 GB or more and the NVIDIA Container Toolkit. Prebuilt images for the API
and the walker are published to the GitHub Container Registry with each release. The HTTP API is specified in
[`openapi.yaml`](openapi.yaml).

```bash
docker compose pull                                        # prebuilt images from ghcr.io
docker compose up                                          # API on http://parallax:8000
curl -F file=@Earnings_Report.pdf parallax:8000/ingest     # add a document
```

To build the images from source instead, run `docker compose up --build`.

### Find the evidence

```bash
curl -H 'content-type: application/json' \
  -d '{"question": "What was Q3 revenue?", "top_k": 5}' parallax:8000/retrieve
```

### Ask a question

```bash
curl -H 'content-type: application/json' \
  -d '{"question": "What was Q3 revenue?", "top_k": 5}' parallax:8000/chat   # answer with page citations
```

## Model and data

- [parallax-walker](https://huggingface.co/CascadingRadium/parallax-walker): the trained traversal model
- [parallax-bench](https://huggingface.co/datasets/CascadingRadium/parallax-bench): model training and evaluation
