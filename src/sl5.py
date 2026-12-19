import hashlib
import json
import re
from pathlib import Path

import yaml

from .ingest import COLUMNS, build_context, normalized_name, worksheet
from .schemas import Control, PublicBenchmark, json_hash, write_frozen, write_json


CONTROLS = "SL5_controls.xlsx"
TAXONOMY = "RAND_attack_vectors_NEW_FOR_SL5.xlsx"
APPENDIX = "attackvectorcontext.pdf"
CONTROL_ID = re.compile(r"[A-Z]+-\d+(?:\(\d+\))?")
VECTOR_IDS = set(map(str, range(1, 39)))


def read_sl5_controls(data: bytes) -> list[Control]:
    headers, *rows = worksheet(data, "Sheet1")
    if headers != (*COLUMNS[:-1], "SL5 Enhanced Control Text"):
        raise ValueError("unexpected columns in the SL5 controls workbook")
    controls = []
    seen = set()
    for row_number, row in enumerate(rows, start=2):
        number, control_id, family, title, description, discussion, enhanced = row
        if type(number) is not int or number != row_number - 1:
            raise ValueError(f"unexpected sequence number in SL5 controls row {row_number}")
        if not isinstance(control_id, str) or not CONTROL_ID.fullmatch(control_id) or control_id in seen:
            raise ValueError(f"missing, invalid or duplicate ID in SL5 controls row {row_number}")
        if not all(isinstance(value, str) and value.strip() for value in (family, title, description, enhanced)):
            raise ValueError(f"incomplete SL5 control context in row {row_number}")
        seen.add(control_id)
        controls.append(Control(
            example_id=f"SL5-{number:04d}", control_id=control_id, source_row=row_number,
            family=family, title=title,
            passages={"nist_description": description, "nist_discussion": discussion, "sl5_text": enhanced},
        ))
    if not controls:
        raise ValueError("the SL5 controls workbook has no control rows")
    return controls


def read_sl5_taxonomy(data: bytes) -> list[dict[str, str]]:
    headers, *rows = worksheet(data, "Attack vectors")
    if headers != ("id", "attack_category", "attack_vector"):
        raise ValueError("unexpected columns in the SL5 vector workbook")
    taxonomy = []
    for identifier, category, name in rows:
        if type(identifier) is not int or not all(isinstance(value, str) and value.strip() for value in (category, name)):
            raise ValueError("invalid identifier or missing name or category in the SL5 vector workbook")
        taxonomy.append({"id": str(identifier), "attack_category": category, "attack_vector": name})
    names = {normalized_name(row["attack_vector"]).casefold() for row in taxonomy}
    if len(rows) != len(names) or len(rows) != len(VECTOR_IDS) or {row["id"] for row in taxonomy} != VECTOR_IDS:
        raise ValueError("the SL5 vector workbook must contain 38 unique names with IDs 1 through 38")
    return sorted(taxonomy, key=lambda row: int(row["id"]))


def sl5_context_template(taxonomy: list[dict[str, str]], sl3: dict, additions: dict) -> dict:
    entries = [*sl3["definitions"].values(), *additions["definitions"]]
    headings = {normalized_name(entry["heading"]).casefold(): entry for entry in entries}
    definitions = {}
    for row in taxonomy:
        name = normalized_name(row["attack_vector"]).casefold()
        matches = [heading for heading in headings if name == heading or name.startswith(f"{heading} (")]
        if len(matches) != 1:
            raise ValueError(f"expected one reviewed PDF heading for SL5 vector {row['id']}")
        definitions[row["id"]] = headings.pop(matches[0])
    if headings:
        raise ValueError("one or more reviewed PDF headings were not used by the SL5 taxonomy")
    return {**sl3, "version": additions["version"], "definitions": definitions}


def ingest_sl5(sources: Path, data_dir: Path, settings_dir: Path) -> dict:
    files = {name: (sources / name).read_bytes() for name in (CONTROLS, TAXONOMY, APPENDIX)}
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    controls = read_sl5_controls(files[CONTROLS])
    taxonomy = read_sl5_taxonomy(files[TAXONOMY])
    base = yaml.safe_load((settings_dir / "rand-appendix-a.yaml").read_text(encoding="utf-8"))
    additions = yaml.safe_load((settings_dir / "rand-sl5-additions.yaml").read_text(encoding="utf-8"))
    context, audit = build_context(files[APPENDIX], taxonomy, sl5_context_template(taxonomy, base, additions))
    public = PublicBenchmark(
        controls=controls, context=context, controls_sha256=hashes[CONTROLS], taxonomy_sha256=hashes[TAXONOMY],
    ).model_dump(mode="json")
    counts = {
        "controls": len(controls), "families": len({control.family for control in controls}),
        "enhancement_rows": sum("(" in control.control_id for control in controls),
        "attack_vectors": len(taxonomy), "control_vector_pairs": len(controls) * len(taxonomy),
    }
    manifest = {
        "sources": {name: {"sha256": hashes[name], "bytes": len(content)} for name, content in files.items()},
        "counts": counts, "appendix": audit, "public_benchmark_sha256": json_hash(public),
        "smoke_example_ids": [control.example_id for control in controls[:5]],
    }
    for name, content in files.items():
        write_frozen(data_dir / "raw" / name, content)
    write_json(data_dir / "processed" / "sl5.json", public)
    write_json(data_dir / "manifests" / "sources.json", manifest)
    return counts


def load_sl5_inputs(data_dir: Path) -> tuple[PublicBenchmark, dict]:
    manifest = json.loads((data_dir / "manifests" / "sources.json").read_bytes())
    benchmark = PublicBenchmark.model_validate_json((data_dir / "processed" / "sl5.json").read_bytes())
    ids = [item.id for item in benchmark.context.candidates]
    if (json_hash(benchmark.model_dump(mode="json")) != manifest["public_benchmark_sha256"]
        or len(ids) != len(VECTOR_IDS) or set(ids) != VECTOR_IDS
        or manifest["smoke_example_ids"] != [control.example_id for control in benchmark.controls[:5]]):
        raise ValueError("the SL5 inputs differ from the frozen manifest")
    return benchmark, manifest
