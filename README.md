# 🔭 Parallax

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-parallax--walker-FFD21E)](https://huggingface.co/CascadingRadium/parallax-walker)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-parallax--bench-FFD21E)](https://huggingface.co/datasets/CascadingRadium/parallax-bench)

Parallax is a retrieval system for long documents, built around a learned walk over a knowledge graph.

Answering a question over a long document often means combining evidence spread across pages, tables and figures, and
a passage can matter only in the context of other evidence. Parallax builds a knowledge graph for each document that
groups its passages by topic into entities, connects them through relations, and links every entity and relation to
the passages it came from. A recurrent cross-encoder then walks this graph from the entities that best match the
question, conditioning every step on the question and the path taken so far, and stops once the evidence is covered.
The passages it reaches are ranked and returned with their pages.

## Features

- **Learned graph traversal:** every hop is scored against the question and the current path
- **Learned stopping:** the traversal ends on its own once the evidence is covered
- **Multi-hop evidence:** retrieves passages several hops away from the starting entities
- **Multimodal documents:** text, tables, charts and images, each traced to its page
- **Single GPU:** the full stack runs on one 12 GB card

## Quick start

Parallax needs Linux, an NVIDIA GPU with 12 GB or more and the NVIDIA Container Toolkit. Prebuilt images for the API
and the walker are published to the GitHub Container Registry with each release. The HTTP API is specified in
[`openapi.yaml`](openapi.yaml).

```bash
docker compose pull
docker compose up -d
```

To build the images from source, run `docker compose up -d --build`.

From the host, check that the API is ready, then upload a PDF.

```bash
curl -f http://localhost:8000/health
curl -f -F file=@Earnings_Report.pdf http://localhost:8000/ingest
curl -f http://localhost:8000/metrics
```

Ingestion runs in the background. Check `/metrics` until `ingesting` is zero and the upload is counted as `searchable`.

### Find the evidence

```bash
curl -H 'content-type: application/json' \
  -d '{"question": "What was Q3 revenue?", "top_k": 5}' http://localhost:8000/retrieve
```

The response groups chunks by document. This excerpt shows one text chunk and its location on page 3.

```json
{
  "documents": [
    {
      "name": "Earnings_Report.pdf",
      "chunks": [
        {
          "chunk_id": "chunk-example",
          "text": "Q3 revenue was $42 million.",
          "tables": [],
          "images": [],
          "equations": [],
          "coordinates": [
            {"page": 3, "type": "block", "bbox": [72, 110, 320, 130], "origin": "LEFTTOP"}
          ]
        }
      ]
    }
  ]
}
```

### Ask a question

```bash
curl -H 'content-type: application/json' \
  -d '{"question": "What was Q3 revenue?", "top_k": 5}' http://localhost:8000/chat
```

## Model and data

- [parallax-walker](https://huggingface.co/CascadingRadium/parallax-walker): the trained traversal model
- [parallax-bench](https://huggingface.co/datasets/CascadingRadium/parallax-bench): model training and evaluation
