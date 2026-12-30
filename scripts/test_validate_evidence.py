"""CPU contract tests. Run with unittest discovery from the repository root."""

import copy
import unittest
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
        with patch.object(evidence, "replay", side_effect=[self.report, {}]):
            with self.assertRaisesRegex(ValueError, "replay drift"):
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

    def test_qwen25_negative_control(self):
        # Synthetic analogue of the V-projection discrepancy. Isolate the numeric
        # comparison even though a real byte change would also fail the hash gate.
        reference = evidence.load(self.sidecar)
        tensor = self.report["tensors"][0]
        payload = self.shard[tensor["offset"]:][:tensor["nbytes"]]
        reference["values"][0] += 1
        claims = copy.deepcopy(self.record["claims"])
        evidence.check_claims({"shape": claims["shape"]}, tensor, payload, reference)
        with self.assertRaisesRegex(ValueError, "numeric_parity mismatch"):
            evidence.check_claims(claims, tensor, payload, reference)
        claims["numeric_parity"].update(observed=False, outcome="negative")
        evidence.check_claims(claims, tensor, payload, reference)


if __name__ == "__main__":
    unittest.main()
