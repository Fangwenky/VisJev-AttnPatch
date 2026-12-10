#!/usr/bin/env python3
"""Validate VisJev canonical index, provenance, vectors, and weighted metrics."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "acl2027" / "anonymous_code" / "results" / "canonical"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def npy_shape(path: Path) -> tuple[int, ...]:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".npy")]
        if not names:
            return ()
        raw = z.read(names[0])
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not NPY")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        start = 10
    else:
        header_len = struct.unpack("<I", raw[8:12])[0]
        start = 12
    header = ast.literal_eval(raw[start : start + header_len].decode("latin1"))
    return tuple(header["shape"])


def vector_length(spec: str, expected_n: int) -> int:
    path_str, _, key = spec.partition("#")
    path = ROOT / path_str
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npz":
        if not key:
            raise ValueError("NPZ vector spec requires #key")
        with zipfile.ZipFile(path) as z:
            if key + ".npy" not in z.namelist():
                raise KeyError(key)
        shape = npy_shape(path)
        return int(shape[0]) if shape else 0
    data = json.loads(path.read_text())
    if key:
        if key not in data:
            raise KeyError(key)
        data = data[key]
    if not isinstance(data, list):
        raise TypeError("JSON vector must be a list")
    return len(data)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="fail if any entry is not canonical or invalid")
    args = parser.parse_args()

    index = json.loads((OUT / "canonical_index.json").read_text())
    manifest = json.loads((ROOT / "experiments" / "LOCKED_MANIFEST.json").read_text())
    locked = manifest["canonical_experiment_jsons"]
    errors: list[dict] = []
    warnings: list[dict] = []
    checks: list[dict] = []

    required = [
        "run_id", "status", "method", "backbone", "checkpoint_sha256", "model_revision",
        "code_commit", "dataset_revisions", "selection_protocol", "calibration_protocol",
        "evaluation_subset", "split_spec", "screenspot_selection_count",
        "screenspot_calibration_count", "n", "metrics", "latency", "prediction_vectors", "source_json",
    ]

    for e in index["entries"]:
        rid = e.get("run_id", "<missing>")
        missing = [k for k in required if k not in e]
        if missing:
            errors.append({"run_id": rid, "check": "required_fields", "detail": f"missing {missing}"})
            continue

        source = ROOT / e["source_json"]
        if not source.exists():
            errors.append({"run_id": rid, "check": "source_exists", "detail": str(source)})
        else:
            name = source.name
            if name in locked:
                actual = sha256(source)
                if actual != locked[name]["sha256"]:
                    errors.append({"run_id": rid, "check": "source_hash", "detail": f"{name}: {actual} != {locked[name]['sha256']}"})
                else:
                    checks.append({"run_id": rid, "check": "source_hash", "status": "pass"})

        if e["status"] == "canonical":
            for field in ["model_revision", "code_commit"]:
                if not e.get(field):
                    errors.append({"run_id": rid, "check": "canonical_provenance", "detail": f"{field} is null"})
            if e.get("method") not in {"ar", "abstention_calibration", "closed_loop", "significance"} and not e.get("checkpoint_sha256"):
                errors.append({"run_id": rid, "check": "canonical_provenance", "detail": "checkpoint_sha256 is null"})
            for dataset, revision in e.get("dataset_revisions", {}).items():
                if not revision:
                    errors.append({"run_id": rid, "check": "canonical_provenance", "detail": f"dataset revision {dataset} is null"})
        else:
            warnings.append({"run_id": rid, "check": "status", "detail": e["status"]})

        if e["selection_protocol"] == "waveui_only" and e["screenspot_selection_count"] != 0:
            errors.append({"run_id": rid, "check": "zero_exposure_selection", "detail": e["screenspot_selection_count"]})
        if e["calibration_protocol"] == "waveui_only" and e["screenspot_calibration_count"] != 0:
            errors.append({"run_id": rid, "check": "zero_exposure_calibration", "detail": e["screenspot_calibration_count"]})

        metrics = e["metrics"]
        if all(k in metrics and metrics[k] is not None for k in ["overall", "text", "icon"]) and e.get("text_n") and e.get("icon_n"):
            weighted = (e["text_n"] * metrics["text"] + e["icon_n"] * metrics["icon"]) / (e["text_n"] + e["icon_n"])
            delta = abs(weighted - metrics["overall"])
            if delta > 0.02:
                errors.append({"run_id": rid, "check": "weighted_overall", "detail": f"weighted={weighted:.4f}, reported={metrics['overall']:.4f}"})
            else:
                checks.append({"run_id": rid, "check": "weighted_overall", "status": "pass", "delta": round(delta, 6)})

        for name, spec in e["prediction_vectors"].items():
            if not spec:
                continue
            try:
                length = vector_length(spec, e["n"])
                if length != e["n"]:
                    errors.append({"run_id": rid, "check": "vector_length", "detail": f"{name}: {length} != n={e['n']}"})
                else:
                    checks.append({"run_id": rid, "check": "vector_length", "status": "pass", "vector": name, "length": length})
            except Exception as exc:
                errors.append({"run_id": rid, "check": "vector_read", "detail": f"{name}: {type(exc).__name__}: {exc}"})

    report = {
        "manifest_version": index["manifest_version"],
        "entry_count": len(index["entries"]),
        "canonical_count": sum(e["status"] == "canonical" for e in index["entries"]),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }
    (OUT / "consistency_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    md = [
        "# Canonical Consistency Report",
        "",
        f"- Entries: {report['entry_count']}",
        f"- Canonical: {report['canonical_count']}",
        f"- Errors: {report['error_count']}",
        f"- Warnings: {report['warning_count']}",
        "",
        "## Errors",
    ]
    md.extend([f"- `{x['run_id']}` [{x['check']}]: {x['detail']}" for x in errors] or ["- None"])
    md.extend(["", "## Warnings"])
    md.extend([f"- `{x['run_id']}`: {x['detail']}" for x in warnings] or ["- None"])
    (OUT / "consistency_report.md").write_text("\n".join(md) + "\n")

    print(json.dumps({k: report[k] for k in ["entry_count", "canonical_count", "error_count", "warning_count"]}, indent=2))
    if errors:
        print("First errors:")
        for x in errors[:10]:
            print(f"- {x['run_id']} [{x['check']}]: {x['detail']}")
    if args.strict and (errors or any(e["status"] == "needs_rerun" for e in index["entries"])):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
