# wendepy

Composable, auditable, and independently verified energy-transition modeling in Python, built on PyPSA and linopy.

`wendepy` is a modular Python library of clean building blocks—regions, physical components, sectors, pluggable solver backends, and pre-/post-solve verification—that researchers compose and extend directly in Python without modifying core code.

## Vision

`wendepy` aims to become a compelling option for energy modeling projects, offering clean, well-tested code. Our vision is a world where energy models are open, battle-tested, and optimized.

## Status

Early development: this is the initial repository setup. Core modules and tutorials are being added via pull requests.

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

## License

Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

---

*Style note: code, APIs, and documentation follow US English spelling.*

