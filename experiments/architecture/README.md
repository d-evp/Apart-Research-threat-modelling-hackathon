# SL3 architecture comparison

This earlier experiment compares direct, exhaustive and pairwise assessment. It has its own Python package and configuration files. Use the environment from the repository root and run commands from this directory so Python resolves the correct package.

```bash
python -m src.cli sl3-ingest --sources ../../inputs/sl3
python -m pytest -q
python -m src.cli sl3-run --limit 1
python -m src.cli --help
```
