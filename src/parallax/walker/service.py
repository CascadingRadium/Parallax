from __future__ import annotations

import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel

from parallax.graph import Graph
from parallax.items import Entity
from parallax.walker.beam import BeamWalk
from parallax.walker.model import CrossWalker


class EntityRow(BaseModel):
    name: str
    description: str


class RelationRow(BaseModel):
    name: str
    description: str
    src: str
    tgt: str


class GraphPayload(BaseModel):
    entities: list[EntityRow]
    relations: list[RelationRow]


class WalkRequest(BaseModel):
    question: str
    seeds: list[str]
    graph: GraphPayload


def load_model(checkpoint: str, device: str) -> CrossWalker:
    model = CrossWalker().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


def create_app() -> FastAPI:
    state: dict[str, CrossWalker] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        checkpoint = hf_hub_download(os.environ["WALKER_REPO"], os.environ["WALKER_FILE"], revision=os.environ["WALKER_REVISION"])
        state["model"] = load_model(checkpoint, os.environ.get("WALKER_DEVICE", "cuda"))
        yield
        state.clear()

    app = FastAPI(title="Parallax walker", lifespan=lifespan)

    @app.get("/health")
    async def health() -> None:
        return None

    @app.post("/walk")
    def walk(body: WalkRequest) -> dict:
        graph = Graph.from_payload(body.graph.model_dump())
        seeds = [entity for name in body.seeds if (entity := graph.entity(name)) is not None]
        walked, probability = BeamWalk(state["model"], graph, body.question).run(seeds)
        rows = []
        for item in walked:
            key = {"entity": item.name} if isinstance(item, Entity) else {"relation": list(item.key)}
            rows.append({**key, "p": probability[item]})
        return {"walked": rows}

    return app
