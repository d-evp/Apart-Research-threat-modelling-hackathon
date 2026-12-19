# LLM screening for frontier AI security assessments

**Apart Research · Threat Intelligence and Threat Modelling Hackathon**  
Ahmad Kitchlew and Dev Patel

Which security controls should an analyst review first when assessing threats to model weights? This project uses language models to rank candidate relationships between security controls and attack vectors. The SL3 benchmark measures agreement with reference annotations. The SL5 experiment produces a ranked review queue.

## Findings

In the hackathon study, the first pass retained 91.38% of known SL3 mappings. A second pass recovered enough missed mappings to raise recall to **98.26%**, but only **2.88%** of all candidates were excluded. The main value for reviewers is the order in which they inspect candidates. The study did not establish that low-scoring candidates can safely be ignored.

The team scored **1,634 SL5 candidates**. These scores express model judgments and require human review.

## How it works

1. **Filter** candidate vectors against a control and the supplied definitions.
2. **Recover** potential matches by reconsidering the discarded IDs.
3. **Score** the combined set and assign zero to candidates still excluded.

See the [pipeline](src/pipeline.py), [prompts](src/prompts.py) and [response schemas](src/schemas.py). The [earlier SL3 experiments](experiments/architecture/) compare alternative classification methods.

## Quick start

Use Python 3.11 or newer. From the repository root, create and activate an environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.txt
python -m src.cli --help
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.

### Prepare the inputs

The public source tree excludes the hackathon datasets and completed reports. Place the supplied files in these directories. Each benchmark can be prepared independently.

| Directory | Required files |
| --- | --- |
| `inputs/sl3/` | `SL3_controls.xlsx`, `SL3_mappings.xlsx`, `SL3_attack_vectors_with_ids.csv`, `RAND_Appendix_A.pdf` |
| `inputs/sl5/` | `SL5_controls.xlsx`, `RAND_attack_vectors_NEW_FOR_SL5.xlsx`, `attackvectorcontext.pdf` |

```bash
python -m src.cli sl3-ingest --sources inputs/sl3
python -m src.cli sl5-ingest --sources inputs/sl5
python -m pytest -q
```

### Run a local smoke test

```bash
python -m src.cli sl3-three-stage --limit 1
python -m src.cli sl5-three-stage --limit 1
```

These commands use mock responses. They check the workflow without reproducing the reported metrics. Inspect `runs/` for per-run logs and scores. Use `--full` in place of `--limit 1` for the complete set.

For live experiments, review the [SL3](configs/sl3-three-stage-terra.yaml) and [SL5](configs/sl5-three-stage-terra.yaml) model settings, pricing assumptions and account access. Supply `OPENAI_API_KEY` locally via an untracked `.env` file. Adding `--live` sends benchmark content to the provider and may incur charges. Keep credentials and run logs private.
