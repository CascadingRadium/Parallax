from __future__ import annotations

import os
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from huggingface_hub import hf_hub_download
from pydantic import BaseModel

from parallax.graph import Graph
from parallax.items import Entity, Item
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
    graph: str


def load_model(checkpoint: str, device: str) -> CrossWalker:
    model = CrossWalker().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


GRAPHS = 8


def item_key(item: Item) -> dict:
    return {"entity": item.name} if isinstance(item, Entity) else {"relation": list(item.key)}


def create_app() -> FastAPI:
    state: dict[str, CrossWalker] = {}
    graphs: OrderedDict[str, Graph] = OrderedDict()
    lock = threading.Lock()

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

    @app.put("/graphs/{version}", status_code=204)
    def upload(version: str, body: GraphPayload) -> None:
        graph = Graph.from_payload(body.model_dump())
        with lock:
            graphs[version] = graph
            graphs.move_to_end(version)
            while len(graphs) > GRAPHS:
                graphs.popitem(last=False)

    @app.post("/walk")
    def walk(body: WalkRequest) -> dict:
        with lock:
            graph = graphs.get(body.graph)
        if graph is None:
            raise HTTPException(404, "unknown graph, upload it to /graphs/{version} first")
        seeds = [entity for name in body.seeds if (entity := graph.entity(name)) is not None]
        beam = BeamWalk(state["model"], graph, body.question)
        walked, probability = beam.run(seeds)
        rows = [{**item_key(item), "p": probability[item]} for item in walked]
        events = [{"items": [item_key(item) for item in items], "p": p} for items, p in beam.events]
        return {"walked": rows, "events": events}

    return app
