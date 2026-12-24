# 🔭 Parallax
![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25610496.svg)](https://doi.org/10.5281/zenodo.25610496)

A multimodal search engine that learns to navigate long documents and retrieve interconnected evidence across pages, tables, and figures.

## Features

- **Multi-hop search** — Connect evidence across distant pages
- **Context-aware retrieval** — Discover contextually relevant evidence
- **Adaptive traversal** — Learn where to search and when to stop
- **Multimodal search** — Search text, tables, charts, and images
- **Document chat** — Ask questions and get evidence-grounded answers
- **Source traceability** — Retrieve original content with page references
- **Local deployment** — Run the entire stack on a single 12 GB GPU

## Quick start

Parallax needs Linux, an NVIDIA GPU with 12 GB or more and the NVIDIA Container Toolkit. Prebuilt images for the API
and the walker are published to the GitHub Container Registry with each release. The REST API is specified in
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

## Dependencies

- [Docling](https://github.com/docling-project/docling)
- [LightRAG](https://github.com/HKUDS/LightRAG)
- [BM25S](https://github.com/xhluca/bm25s)
- [vLLM](https://github.com/vllm-project/vllm)
- [Infinity](https://github.com/michaelfeil/infinity)
- [PyTorch](https://github.com/pytorch/pytorch)
- [Transformers](https://github.com/huggingface/transformers)
- [FastAPI](https://github.com/fastapi/fastapi)

## Models

- [Qwen3.5-4B](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)
- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [Parallax Walker](https://huggingface.co/CascadingRadium/parallax-walker)

## Benchmarks
- [Parallax Bench](https://huggingface.co/datasets/CascadingRadium/parallax-bench)

## Citation

If you use Parallax, please cite the paper:

```bibtex
@misc{rampure_2026_25610496,
  author       = {Rampure, Rahul and
                  Ashique, Adil and
                  Bhatia, Sameeksha and
                  Das, Anindya and
                  Jain, Rishabh},
  title        = {Learning to Walk Knowledge Graphs for Long-
                   Document Retrieval
                  },
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = 1,
  doi          = {10.5281/zenodo.25610496},
  url          = {https://doi.org/10.5281/zenodo.25610496},
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
