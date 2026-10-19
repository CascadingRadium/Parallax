# 🔭 Parallax

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76B900)
![vLLM](https://img.shields.io/badge/serving-vLLM-6E56CF)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

A chatbot for a pile of PDFs. Drop the PDFs in, and Parallax reads every page,
links what it finds into one knowledge graph, and answers questions that need
several pages or several documents, whether the answer is in text, a table,
a chart or an image. Every answer comes with the pages it used, and it gets
better the more you feed it.

## Features

- **Just add PDFs:** reports, scans, slides and forms, with no cleanup or
  conversion first
- **Multimodal:** tables, charts, figures and images are first-class. They are
  parsed, linked into the graph, and read by a vision-language model at answer
  time, so "what was Q3 revenue in the chart on page 12?" just works
- **One knowledge graph across everything:** entities and relations from all
  your PDFs land in one graph, so a fact on page 3 of one file connects to a
  fact on page 40 of another
- **Multi-hop answers:** retrieval walks the graph hop by hop, following the
  links a question needs across pages and documents instead of guessing from
  one similarity search
- **Cited answers:** every answer points back to the PDF and page it came from
- **Learns as it grows:** a cross-encoder scores each hop of the walk. It is
  retrained in the background on what has been ingested, so answers get sharper
  as more PDFs come in
- **Runs on one GPU:** a 4-bit Qwen3.5-9B on vLLM. Parsing, graph building and
  training take turns on the card, so a single 12 GB GPU is enough
- **Ingest that never stops:** an event-driven pipeline queues new PDFs, batches
  them through each stage and resumes where it left off after a restart

## How it works

**Ingest:** every PDF becomes pages, text, tables and figures, then entities
and relations in one shared graph.

```text
PDFs ──► Docling ──► feature DB ──► Qwen3.5-9B extraction ──► knowledge graph
         layout,      text, tables,   entities & relations       + chunks, figures, BM25,
         tables, OCR  charts, images  from text and visuals        vectors, page provenance
```

**Answer:** the question seeds a walk through the graph, the cross-encoder
picks which links to follow, and the model answers from the pages it reached.

```text
question ──► seed entities ──► graph walk ──────────► evidence ──────────► answer
             BM25 + dense      cross-encoder scores    text, tables and     Qwen3.5-9B (vision),
                               every hop, beam search  page images          cited by PDF and page
```

**Learn:** the model's own judgments about which hops matter become training
data, and the cross-encoder is retrained whenever enough new material has
arrived.

One GPU, strict turns: Docling, vLLM and training never share the card. Each
one owns all of it for its turn, then hands it over.

## Quick start

You need Linux, an NVIDIA GPU with 12 GB or more, a driver for CUDA 13 (580 or newer),
Docker and the NVIDIA Container Toolkit.

```bash
docker/build.sh            # fails outright if no usable GPU is found
docker compose up          # API on http://localhost:8000
```

Or run it locally:

```bash
pip install -e .
parallax doctor                       # checks the GPU, the models and the vLLM / Docling environments
parallax add ~/papers/*.pdf           # put PDFs in the corpus
parallax run                          # parse + build the knowledge graph
parallax chat                         # ask away
```

### HTTP API

```text
POST /pdfs          upload a PDF; it is ingested in the background
GET  /pdfs          the corpus, with each PDF's ingest status
GET  /index         ingest progress and reranker version
POST /search        answer + cited pages + the graph path it followed
```

## Repository layout

```text
parallax/
├── parsing/    Docling service, page features (text, tables, figures), feature DB
├── pipeline/   GPU lock, staging areas, workers: the event-driven ingest
├── models/     vLLM server, LLM client, embedder, cross-encoder, pinned model revisions
├── rag/        LightRAG engine, provenance (chunk → PDF page), BM25, graph walk, generator
├── learning/   hop judgments → training data → background cross-encoder retraining
├── api/        FastAPI app and service
└── cli.py      parallax add | run | chat | serve | status | doctor
docker/         build.sh (GPU-gated build), entrypoint, GPU check, model download
```

## Dependencies

All pinned: Python packages in `requirements.txt`, models by commit in
`parallax/models/pins.json`.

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
