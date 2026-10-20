"""openapi.yaml, the API's published spec, matches the app."""

from pathlib import Path

import yaml

from parallax.api.app import create_app

SPEC = Path(__file__).resolve().parent.parent / "openapi.yaml"
REGENERATE = (
    'python -c "import yaml; from parallax.api.app import create_app; '
    "open('openapi.yaml', 'w').write(yaml.safe_dump(create_app(service=object()).openapi(), sort_keys=False, allow_unicode=True))\""
)


def test_openapi_yaml_is_up_to_date():
    published = yaml.safe_load(SPEC.read_text())
    assert published == create_app(service=object()).openapi(), f"openapi.yaml is stale; regenerate it with:\n{REGENERATE}"
