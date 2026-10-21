"""The entity-extraction prompt profile LightRAG uses: entity types, extraction rules and worked examples.

LightRAG loads the profile named by `addon_params["entity_type_prompt_file"]` from `$PROMPT_DIR/entity_type/`. The profile ships inside
the package (`parallax/prompts`); the engine points `PROMPT_DIR` there before it builds LightRAG.
"""

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
ENTITY_PROFILE = "parallax.yml"


def addon_params() -> dict[str, str]:
    """LightRAG's `addon_params`: only the profile file; LightRAG fills in the language and the chunker defaults."""
    return {"entity_type_prompt_file": ENTITY_PROFILE}
