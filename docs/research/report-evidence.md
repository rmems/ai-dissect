# Replaying synthetic inventory evidence

[Issue #39](https://github.com/rmems/ai-dissect/issues/39) defines a CPU check
for evidence accompanying a report. This first profile covers the existing
single-tensor parser fixture. It follows the [RM-1410 audit](audits/RM-1410-reporting-evidence-chain-audit.md)
by checking the canonical [inventory v2 export](../export-contracts.md) directly.
See [the report consumer contract (#54)](https://github.com/rmems/ai-dissect/issues/54)
and [research methodology (#41)](https://github.com/rmems/ai-dissect/issues/41).

## Reproduce the check

Use Python 3.10+ (standard library) and the repository's cached Rust dependencies
from the repository root. On Windows use `python` for `python3`.

```sh
cargo build --locked --offline -j 1
python3 -B scripts/validate_evidence.py tests/fixtures/evidence/valid.json
python3 -B scripts/test_validate_evidence.py -v
```

CI uses the debug binary already built by `cargo test --locked`. The validator
decodes the hex fixture into a temporary directory and runs the fixed inventory
command twice in separate directories, with Sentry disabled. It never unpickles
data or executes a command from the record. Each scan must yield identical JSON
after sorting object keys, using compact separators and normalizing Windows
shard path separators to `/`. Array order is significant. The SHA-256 of that
UTF-8 representation must match both the recorded report digest and the
baseline digest pinned independently in the validator. No timestamps,
host paths or random identifiers enter the comparison.

## Evidence v1

[valid.json](../../tests/fixtures/evidence/valid.json) is the complete record.
All top-level fields are required. The evidence version and the inventory version
are independent integers. Unknown fields, duplicate keys and unsupported versions
are rejected. This companion file is separate from every exported schema.

| Fields | Meaning and check |
| --- | --- |
| `hypothesis_id`, `run_id` | Nonempty identifiers for the proposed tests and the original observation. |
| `checkpoint` | Source and full revision, exact synthetic variant, file format and SHA-256 of the 182 decoded bytes. The tensor signature includes both inventory indices, shape, actual dtype, offset and byte length. |
| `reference_sha256`, `input_sha256` | Exact bytes of the [LF reference sidecar](../../tests/fixtures/evidence/reference.json) and the 32-byte input payload at offset 145, respectively. The validator separately pins the sidecar hash. |
| `code_revision`, `command`, `deterministic` | Original producer commit, exact argument vector and deterministic mode. No seed applies. The current build replays the baseline without checking out historical code. |
| `runtime`, `hardware`, `contributor`, `limitations` | Nonempty original run declarations. The validator cannot authenticate attribution, the binary's build history or machine details. Record public identifiers only. Exclude credentials, private paths and real weights. |
| `controls`, `report` | Require one tensor, zero skipped anchors, matching reference signature, schema v2 and the pinned inventory digest. |
| `claims` | A nonempty set of checked observations, predictions and outcomes, described below. |

This synthetic run has no tokenizer, dataset split, model execution, timing or
memory measurements. Unavailable evidence belongs in limitations. Omit
unsupported claims. Leave runtime gates unknown.

## What the observations establish

- **Static** shape comes from the inventory. **Inferred** role uses the
  classifier's `kind`. An embedding label supplies no behavioral evidence.
- **Simulated** FP16 payload size is element count times two bytes. It excludes
  metadata and says nothing about runtime memory consumption or accuracy.
- **Common-source numeric** parity checks the same pinned source bytes with an
  independent little-endian float32 decoder against the eight known integers.
  Absolute and relative tolerances are zero because 1 through 8 are exactly
  representable. Structure alone cannot justify parity. A file preset such as
  GGUF Q8_0 cannot substitute for measured per-tensor encodings.
- **Runtime** measurements require external evidence. This profile rejects
  runtime claims and all unknown metrics.

Equality with the prediction gives a positive outcome, disagreement gives a
negative outcome, and a null prediction records an inconclusive result.
Parity always tests a positive match prediction. Its observation must be
verified even for a negative result. Every replay checks the known-answer
vector. If it differs, the record must explicitly report negative numeric
parity, even when the structural observations still agree.

The [research charter](https://linear.app/rpd-34/document/scientific-model-analysis-research-charter-model-portfolio-and-9844435e1b07)
records a Qwen2.5-0.5B-Instruct V-projection difference beyond the Q8_0
rounding bound despite matching structure. The negative control changes one
synthetic reference value with shape held fixed. It reproduces the decision
rule only. Real cross-format parity remains unverified and requires common
conversion lineage plus independent checks against the shared Engram pins.

## Reproduce failures

[invalid.json](../../tests/fixtures/evidence/invalid.json) contains triples of
field path, replacement and expected diagnostic applied individually to the
valid record. Run just the rejection tests with

```sh
python3 -B scripts/test_validate_evidence.py EvidenceTests.test_invalid_records EvidenceTests.test_qwen25_negative_control -v
```

For a failing command, copy the valid record to a scratch file, replace
`claims.role.class` with `"runtime"` and pass that file to the validator.
Expect a nonzero exit and `unsupported evidence class for role`. If replay
drifts, compare the original fixture, reference and inventory before changing
any pin.
