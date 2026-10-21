"""Request and response bodies of the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["mix", "local", "global", "hybrid", "naive"]


class DocumentOut(BaseModel):
    name: str
    size_bytes: int
    state: str = Field(description="queued | parsing | parsed | ingesting | searchable | failed")
    searchable: bool = Field(description="fully ingested: in the knowledge graph, the chunk store and the search indexes")
    error: str = Field("", description="why it failed, when state is failed")


class IndexOut(BaseModel):
    state: str = Field(description="empty | ingesting | ready (every PDF searchable or failed)")
    counts: dict[str, int] = Field(description="PDFs per state")
    documents: list[DocumentOut]


class DocumentMetricsOut(BaseModel):
    name: str
    stage: str = Field(
        description="queued | feature_extraction | awaiting_indexing | content_loading | content_analysis | chunk_processing | finalizing"
    )
    size_bytes: int
    elapsed_seconds: float = Field(description="time since the document entered the ingest pipeline")
    chunks_total: int | None = Field(None, description="chunks the document was split into; known once chunk processing starts")


class MetricsOut(BaseModel):
    documents: list[DocumentMetricsOut] = Field(description="documents still being ingested; searchable and failed ones are not listed")


class SearchIn(BaseModel):
    question: str = Field(min_length=1)
    mode: Mode = Field("mix", description="LightRAG retrieval mode: mix, local, global, hybrid or naive")


class EvidenceOut(BaseModel):
    document: str
    pages: list[int]
    chunk_id: str
    kind: str
    excerpt: str = ""


class SearchOut(BaseModel):
    answer: str
    evidence: list[EvidenceOut]
    entities: list[str]
    relations: list[tuple[str, str]]


class NotReadyOut(BaseModel):
    state: str
    message: str


class RetrieveIn(BaseModel):
    question: str = Field(min_length=1)
    mode: Mode = Field("mix", description="LightRAG retrieval mode: mix, local, global, hybrid or naive")
    include_images: bool = Field(True, description="send the actual images (base64) of image chunks")


class RagIn(RetrieveIn):
    include_images: bool = Field(False, description="send the actual images (base64) of image chunks in the retrieval")
    return_prompt: bool = Field(False, description="include the exact prompt sent to the generator")


class EntityOut(BaseModel):
    name: str
    type: str
    description: str


class RelationOut(BaseModel):
    src: str
    tgt: str
    description: str
    keywords: str


class TableOut(BaseModel):
    rows: list[list[str]]
    caption: str = ""
    footnotes: list[str] = []


class ImageOut(BaseModel):
    mime: str
    caption: str = ""
    data_base64: str | None = Field(None, description="the image bytes, base64; null when include_images is false")


class ChunkOut(BaseModel):
    chunk_id: str
    document: str = Field(description="the PDF")
    pages: list[int] = Field(description="1-based pages of the PDF")
    kind: str = Field(description="text | table | image | equation")
    text: str = Field(description="the chunk text; for a table or image, the model's description of it")
    tables: list[TableOut] = Field([], description="the actual table rows, for table chunks")
    images: list[ImageOut] = Field([], description="the actual images, for image chunks")


class RetrieveOut(BaseModel):
    question: str
    entities: list[EntityOut]
    relations: list[RelationOut]
    chunks: list[ChunkOut]


class RagOut(BaseModel):
    answer: str
    retrieval: RetrieveOut
    prompt: str | None = None
