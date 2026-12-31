"""CPU contract tests. Run python3 -B scripts/test_validate_evidence.py from the repository root."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import validate_evidence as evidence


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = evidence.EVIDENCE / "valid.json"
        cls.record = evidence.load(cls.path.read_bytes())
        cls.sidecar = (evidence.EVIDENCE / "reference.json").read_bytes()
        cls.shard = bytes.fromhex(
            (evidence.FIXTURES / "parser/single_f32_tensor.pkl.hex").read_text()
        )
        cls.report = evidence.replay(cls.shard)

    def validate(self, record, shard, sidecar, report):
        reference = evidence.check_inputs(record, shard, sidecar)
        evidence.check_report(record, shard, reference, report)

    def test_two_real_scans(self):
        evidence.main(self.path)

    def test_replay_drift(self):
        with (
            patch.object(evidence, "replay", side_effect=[self.report, {}]),
            self.assertRaisesRegex(ValueError, "replay drift"),
        ):
            evidence.main(self.path)

    def test_invalid_records(self):
        cases = evidence.load((evidence.EVIDENCE / "invalid.json").read_bytes())
        self.assertTrue(cases)
        for path, value, error in cases:
            with self.subTest(path=path, value=value), self.assertRaisesRegex(ValueError, error):
                record = copy.deepcopy(self.record)
                *parents, key = path.split(".")
                node = record
                for parent in parents:
                    node = node[parent]
                node[key] = value
                self.validate(record, self.shard, self.sidecar, self.report)

    def test_missing_fields(self):
        for key in self.record:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "record fields"):
                record = self.record.copy()
                del record[key]
                self.validate(record, self.shard, self.sidecar, self.report)

    def test_malformed_json(self):
        for raw in ('{"id":0,"id":1}', '{"id":NaN}', '{"id":'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                evidence.load(raw)

    def test_changed_inputs(self):
        with self.assertRaisesRegex(ValueError, "checkpoint digest"):
            self.validate(self.record, self.shard[:-1], self.sidecar, self.report)
        with self.assertRaisesRegex(ValueError, "reference digest"):
            self.validate(self.record, self.shard, self.sidecar + b" ", self.report)

    def test_inventory_contract(self):
        for key, value, error in [
            ("schema_version", 3, "inventory schema"),
            ("skipped_anchor_count", 1, "incomplete inventory"),
            ("tensors", [], "incomplete inventory"),
            ("tensors", [dict(self.report["tensors"][0], dtype="i8")], "tensor mismatch"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                report = dict(self.report, **{key: value})
                self.validate(self.record, self.shard, self.sidecar, report)

    def test_self_consistent_report_drift(self):
        report = copy.deepcopy(self.report)
        report["totals"]["total_elements"] += 1
        record = copy.deepcopy(self.record)
        record["report"]["sha256"] = evidence.digest(evidence.canonical(report))
        with self.assertRaisesRegex(ValueError, "baseline inventory digest"):
            self.validate(record, self.shard, self.sidecar, report)

    def test_shape_predictions(self):
        for shape in ([], [0, 4], [True, 4], [-1, 4]):
            with self.subTest(shape=shape):
                record = copy.deepcopy(self.record)
                record["claims"]["shape"].update(prediction=shape, outcome="negative")
                if shape in ([], [0, 4]):
                    self.validate(record, self.shard, self.sidecar, self.report)
                else:
                    with self.assertRaisesRegex(ValueError, "invalid shape prediction"):
                        self.validate(record, self.shard, self.sidecar, self.report)

    def test_fp16_byte_predictions(self):
        for count, valid in ((0, True), (-1, False), (False, False)):
            with self.subTest(count=count):
                record = copy.deepcopy(self.record)
                record["claims"]["fp16_payload_bytes"].update(prediction=count, outcome="negative")
                if valid:
                    self.validate(record, self.shard, self.sidecar, self.report)
                else:
                    with self.assertRaisesRegex(ValueError, "invalid .*prediction"):
                        self.validate(record, self.shard, self.sidecar, self.report)

    def test_qwen25_negative_control(self):
        # Synthetic analogue of the V-projection discrepancy. Isolate the numeric
        # comparison even though a real byte change would also fail the hash gate.
        reference = evidence.load(self.sidecar)
        tensor = self.report["tensors"][0]
        payload = self.shard[tensor["offset"]:][:tensor["nbytes"]]
        claims = copy.deepcopy(self.record["claims"])
        structural = {"shape": claims["shape"]}
        evidence.check_claims(structural, tensor, payload, reference)
        with self.assertRaisesRegex(ValueError, "payload size"):
            evidence.check_claims(structural, tensor, payload[:-1], reference)
        reference["values"][0] += 1
        with self.assertRaisesRegex(ValueError, "unreported known-answer mismatch"):
            evidence.check_claims(structural, tensor, payload, reference)
        with self.assertRaisesRegex(ValueError, "numeric_parity mismatch"):
            evidence.check_claims(claims, tensor, payload, reference)
        claims["numeric_parity"].update(observed=False, outcome="negative")
        evidence.check_claims(claims, tensor, payload, reference)


class JsonDiagnosticTests(unittest.TestCase):
    # Exercise the recursive codecs even on Python builds with iterative accelerators.
    def test_deep_record_is_rejected_without_replay(self):
        depth = sys.getrecursionlimit() + 1
        with patch.object(json.scanner, "make_scanner", json.scanner.py_make_scanner):
            self.assertEqual(evidence.load(b'{"shape":[2,4]}'), {"shape": [2, 4]})
            with self.assertRaisesRegex(ValueError, "excessive JSON nesting"):
                evidence.load(b"[" * depth + b"0" + b"]" * depth)

    def test_canonicalization_reports_excessive_nesting(self):
        value = 0
        for _ in range(sys.getrecursionlimit() + 1):
            value = [value]
        with patch.object(json.encoder, "c_make_encoder", None):
            self.assertEqual(evidence.canonical({"shape": [2, 4]}), b'{"shape":[2,4]}')
            with self.assertRaisesRegex(ValueError, "excessive JSON nesting"):
                evidence.canonical(value)


class ReplayDiagnosticTests(unittest.TestCase):
    def test_missing_binary(self):
        with tempfile.TemporaryDirectory() as target, patch.dict(
            os.environ, {"CARGO_TARGET_DIR": target}
        ):
            with self.assertRaisesRegex(ValueError, r"replay binary missing.*cargo build --locked"):
                evidence.replay(b"")

    def test_failed_replay_includes_child_stderr(self):
        # Use the current Python interpreter as a stand-in for a failing local binary.
        command = [
            str(Path(sys.executable).resolve()), "-c",
            "import sys; sys.stderr.write('synthetic scan failure'); sys.exit(7)",
        ]
        with patch.object(evidence, "COMMAND", command), patch.object(
            evidence, "replay_binary", return_value=Path(sys.executable)
        ):
            with self.assertRaisesRegex(ValueError, "replay exited with status 7: synthetic scan failure"):
                evidence.replay(b"")


if __name__ == "__main__":
    unittest.main()
