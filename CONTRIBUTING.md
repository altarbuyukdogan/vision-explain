# Contributing

Thanks for helping improve Vision Explain. Keep changes focused on reliable, local, single-image classification inspection. Open an issue before adding a model or changing the JSON schema.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the same checks as CI before submitting a pull request:

```bash
ruff format .
ruff check .
mypy src
pytest
```

Tests must remain offline, CPU-compatible, deterministic, and must not download pretrained weights. Add focused tests for errors as well as successful behavior. Do not add arbitrary checkpoint loading, telemetry, hosted services, or new attribution methods under an unrelated change.

Security reports should follow [SECURITY.md](SECURITY.md), not the public issue tracker.

