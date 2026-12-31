"""Offline evidence v1 for the synthetic inventory-v2 replay. Python 3.10+."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
EVIDENCE = FIXTURES / "evidence"
REFERENCE = "949669de2ca937fa698c38ef3aa86418d95ca837035d307eeffa611725098f96"
# Canonical inventory from the pinned producer revision, independent of the record.
INVENTORY_SHA256 = "7901fb9f8ea14bcf2b4ea5d8b0724f9acbf7dd352f4d082b932e4d0552b6d7d4"
COMMAND = ["xai-dissect", "inventory", "sample", "--json", "inventory.json"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON key")
    return result


def load(data):
    try:
        return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    except RecursionError as error:
        raise ValueError("excessive JSON nesting") from error


def invalid_constant(_):
    raise ValueError("non-finite JSON number")


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except RecursionError as error:
        raise ValueError("excessive JSON nesting") from error


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fields(obj, names, label):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), f"invalid {label} fields")


def replay_binary():
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    return target / "debug" / ("xai-dissect.exe" if os.name == "nt" else "xai-dissect")


def replay(shard):
    # Only run the local binary with fixed arguments. Never execute record content.
    binary = replay_binary()
    with tempfile.TemporaryDirectory() as work:
        sample = Path(work) / "sample"
        sample.mkdir()
        (sample / "tensor0000.pkl").write_bytes(shard)
        try:
            scan = subprocess.run(
                [binary, *COMMAND[1:]],
                cwd=work,
                env={**os.environ, "XAI_DISSECT_SENTRY": "0"},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                check=False,
            )
        except FileNotFoundError as error:
            raise ValueError(
                f"replay binary missing at {binary}. Run cargo build --locked "
                "or set CARGO_TARGET_DIR to the existing build directory"
            ) from error
        if scan.returncode != 0:
            message = scan.stderr.strip() or "no stderr"
            raise ValueError(f"replay exited with status {scan.returncode}: {message}")
        report = load((Path(work) / "inventory.json").read_bytes())
    for row in report["tensors"] + report["shard_parse_summaries"]:
        row["shard_path"] = row["shard_path"].replace("\\", "/")
    return report


def is_nonnegative_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def prediction_outcome(metric, prediction, observed):
    if prediction is None:
        return "inconclusive"

    require(isinstance(prediction, type(observed)), f"invalid prediction for {metric}")
    if metric == "shape":
        require(all(is_nonnegative_int(n) for n in prediction), "invalid shape prediction")
    elif metric == "role":
        require(prediction.strip(), "empty role prediction")
    elif metric == "fp16_payload_bytes":
        require(is_nonnegative_int(prediction), "invalid byte prediction")
    return "positive" if observed == prediction else "negative"


def check_claims(claims, tensor, payload, reference):
    # Each supported metric has exactly one evidence class. No runtime producer exists.
    facts = {
        "shape": ("static", tensor["shape"]),
        "role": ("inferred", tensor["kind"]["kind"]),
        "fp16_payload_bytes": ("simulated", len(payload) // 4 * 2),
    }
    require(isinstance(claims, dict) and claims, "missing claims")
    # Run the required control even for records that only claim structural results.
    require(len(payload) == struct.calcsize("<8f"), "invalid known-answer payload size")
    parity = list(struct.unpack("<8f", payload)) == reference["values"]
    require(parity or "numeric_parity" in claims, "unreported known-answer mismatch")
    for metric, claim in claims.items():
        require(metric in facts or metric == "numeric_parity", "unsupported metric")
        fields(claim, "class prediction observed outcome", metric)
        if metric == "numeric_parity":
            observed = parity
            kind = "common_source_numeric"
            require(claim["prediction"] is True, "parity requires a match prediction")
        else:
            kind, observed = facts[metric]
        require(claim["class"] == kind, f"unsupported evidence class for {metric}")
        require(canonical(claim["observed"]) == canonical(observed), f"{metric} mismatch")
        outcome = prediction_outcome(metric, claim["prediction"], observed)
        require(claim["outcome"] == outcome, f"inconsistent {metric} outcome")


def check_inputs(record, shard, sidecar):
    fields(record, "schema_version hypothesis_id run_id checkpoint input_sha256 "
           "reference_sha256 code_revision command deterministic runtime hardware "
           "controls contributor limitations report claims", "record")
    require(canonical(record["schema_version"]) == b"1", "unsupported evidence schema")
    for key in ("hypothesis_id", "run_id", "runtime", "hardware", "contributor", "limitations"):
        value = record[key]
        require(isinstance(value, str) and value.strip(), f"missing {key}")
    require(record["code_revision"] == "9ec0de193f40c69712440dcc63e9fb9aac184ae8",
            "wrong baseline code revision")
    require(record["command"] == COMMAND and record["deterministic"] is True,
            "unexpected replay settings")
    require(record["controls"] == ["strict_inventory", "known_answer"],
            "missing controls")

    require(digest(sidecar) == record["reference_sha256"] == REFERENCE,
            "reference digest mismatch")
    reference = load(sidecar)
    require(digest(shard) == reference["checkpoint_sha256"], "checkpoint digest mismatch")
    checkpoint = {key: value for key, value in reference.items() if key != "values"}
    require(canonical(record["checkpoint"]) == canonical(checkpoint),
            "checkpoint source, encoding or identity mismatch")

    return reference


def check_report(record, shard, reference, report):
    require(canonical(report["schema_version"]) == b"2", "unsupported inventory schema")
    require(report["skipped_anchor_count"] == 0 and len(report["tensors"]) == 1,
            "incomplete inventory")
    tensor = report["tensors"][0]
    signature = {key: tensor[key] for key in reference["tensor"]}
    require(canonical(signature) == canonical(reference["tensor"]), "tensor mismatch")
    require(digest(canonical(report)) == INVENTORY_SHA256, "baseline inventory digest mismatch")
    expected = {"schema_version": 2, "sha256": INVENTORY_SHA256}
    require(canonical(record["report"]) == canonical(expected), "report mismatch")
    start = tensor["offset"]
    payload = shard[start:start + tensor["nbytes"]]
    require(record["input_sha256"] == digest(payload), "input digest mismatch")
    check_claims(record["claims"], tensor, payload, reference)


def main(path):
    record = load(path.read_bytes())
    shard = bytes.fromhex((FIXTURES / "parser/single_f32_tensor.pkl.hex").read_text())
    sidecar = (EVIDENCE / "reference.json").read_bytes()
    reference = check_inputs(record, shard, sidecar)
    first = replay(shard)
    check_report(record, shard, reference, first)
    require(canonical(first) == canonical(replay(shard)), "inventory replay drift")
    print("Evidence v1 verified, two identical inventory scans")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: validate_evidence.py RECORD.json")
    try:
        main(Path(sys.argv[1]))
    except (ValueError, KeyError, TypeError, OSError) as error:
        sys.exit(f"Evidence rejected: {error}")
