import json
import tempfile
import unittest
from pathlib import Path

from aurora.discovery_rights_bridge import (
    DiscoveryRightsBridgeError,
    build_discovery_rights_report,
)


class DiscoveryRightsBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.discovery = self.root / "discovery.json"
        self.discovery.write_text(json.dumps({
            "datasets": [{
                "dataset_id": "org/sample",
                "dataset_url": "https://huggingface.co/datasets/org/sample",
                "revision_or_version": "abc123",
                "license_claimed_by_card": "cc-by-4.0",
            }]
        }), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_rights_evidence_is_blocked(self):
        report = build_discovery_rights_report(
            self.discovery, output_path=self.root / "report.json"
        )
        item = report["assessments"][0]
        self.assertEqual(item["assessment"]["status"], "blocked_pending_evidence")
        self.assertFalse(item["training_eligibility_granted"])
        self.assertFalse(report["policy"]["training_started"])
        self.assertEqual(item["evidence_record"]["version"], "abc123")

    def test_complete_metadata_still_never_grants_training(self):
        evidence = self.root / "evidence.json"
        evidence.write_text(json.dumps({"records": {"org/sample": {
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "intended_use": "foundation_pretraining",
            "upstream_terms_status": "checked_and_compatible",
            "content_rights_status": "contributor_owned_permission",
            "privacy_status": "screened_no_unresolved_personal_data",
            "provenance_status": "complete_and_version_pinned",
        }}}), encoding="utf-8")
        report = build_discovery_rights_report(
            self.discovery, output_path=self.root / "report.json", evidence_path=evidence
        )
        item = report["assessments"][0]
        self.assertEqual(
            item["assessment"]["status"],
            "evidence_complete_external_rights_review_still_required",
        )
        self.assertFalse(item["assessment"]["training_eligibility_granted"])
        self.assertFalse(item["assessment"]["legal_clearance_certified"])
        self.assertFalse(report["policy"]["training_eligibility_granted"])

    def test_unknown_evidence_fields_are_rejected(self):
        evidence = self.root / "evidence.json"
        evidence.write_text(json.dumps({"records": {"org/sample": {
            "license": "CC-BY-4.0", "approve_training": True
        }}}), encoding="utf-8")
        with self.assertRaises(DiscoveryRightsBridgeError):
            build_discovery_rights_report(
                self.discovery, output_path=self.root / "report.json", evidence_path=evidence
            )

    def test_duplicate_dataset_ids_are_rejected(self):
        payload = json.loads(self.discovery.read_text(encoding="utf-8"))
        payload["datasets"].append(payload["datasets"][0])
        self.discovery.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(DiscoveryRightsBridgeError):
            build_discovery_rights_report(self.discovery, output_path=self.root / "report.json")


if __name__ == "__main__":
    unittest.main()
