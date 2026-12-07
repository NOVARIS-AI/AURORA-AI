from __future__ import annotations

import json
import unittest
from pathlib import Path

from aurora.s1_registry import S1RegistryError, validate_s1_registry


ROOT = Path(__file__).resolve().parents[1]


class S1RegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads(
            (ROOT / "configs/aurora-s1-master-dataset-registry.json").read_text(encoding="utf-8")
        )

    def test_user_directory_and_previous_sources_are_preserved(self):
        report = validate_s1_registry(self.registry)
        self.assertEqual(report["capability_lane_count"], 20)
        self.assertEqual(report["master_directory_candidate_count"], 45)
        self.assertEqual(report["previous_user_source_count"], 24)
        self.assertEqual(report["existing_staged_source_count"], 10)
        self.assertTrue(report["all_candidates_pending_review"])

    def test_candidate_cannot_be_marked_training_eligible(self):
        self.registry["user_master_directory"][0]["training_eligible"] = True
        with self.assertRaises(S1RegistryError):
            validate_s1_registry(self.registry)

    def test_candidate_must_keep_user_provenance(self):
        self.registry["user_master_directory"][0]["supplied_by"] = "assistant"
        with self.assertRaises(S1RegistryError):
            validate_s1_registry(self.registry)

    def test_candidate_must_reference_known_lane(self):
        self.registry["user_master_directory"][0]["lane"] = "unknown"
        with self.assertRaises(S1RegistryError):
            validate_s1_registry(self.registry)

    def test_registry_cannot_authorize_training(self):
        self.registry["policy"]["training_authorized"] = True
        with self.assertRaises(S1RegistryError):
            validate_s1_registry(self.registry)


if __name__ == "__main__":
    unittest.main()
