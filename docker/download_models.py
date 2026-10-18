"""Download the pinned models into the Hugging Face cache (HF_HOME, default ~/.cache/huggingface).

    python download_models.py path/to/pins.json [repo_id ...]      # no repo ids = all of them

Each repo is fetched at its pinned commit. Docling requests some models by a name (a branch or tag) instead of a commit,
so the named refs listed in pins.json are written to the cache to point at the pinned commit too.
"""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

pins = json.loads(Path(sys.argv[1]).read_text())
only = set(sys.argv[2:])
for repo_id, spec in pins.items():
    if only and repo_id not in only:
        continue
    snapshot = Path(snapshot_download(repo_id, revision=spec["revision"]))
    repo_cache = snapshot.parents[1]                              # .../models--org--name
    for ref in spec.get("refs", []):
        ref_file = repo_cache / "refs" / ref
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        ref_file.write_text(spec["revision"])
    print(f"{repo_id} @ {spec['revision'][:10]}  refs {spec.get('refs', [])}  -> {snapshot}")
