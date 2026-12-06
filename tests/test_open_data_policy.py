import unittest

from aurora.open_data_policy import assess_open_data_record


class OpenDataPolicyTests(unittest.TestCase):
    def test_open_source_toolkit_is_not_training_data_permission(self):
        result = assess_open_data_record({
            "source_id": "dolma-toolkit", "source_url": "https://github.com/allenai/dolma",
            "version": "main", "resource_type": "software", "license": "Apache-2.0",
            "license_url": "https://github.com/allenai/dolma/blob/main/LICENSE",
            "intended_use": "research_only", "upstream_terms_status": "checked_and_compatible",
            "content_rights_status": "unknown", "privacy_status": "pending",
            "provenance_status": "complete_and_version_pinned",
        })
        self.assertFalse(result["training_eligibility_granted"])
        self.assertIn("software_license_does_not_license_training_examples_or_model_outputs", result["warnings"])

    def test_dataset_license_does_not_clear_underlying_content(self):
        result = assess_open_data_record({
            "source_id": "dolma-v1.7", "source_url": "https://huggingface.co/datasets/allenai/dolma",
            "version": "v1.7", "resource_type": "dataset", "license": "ODC-BY-1.0",
            "license_url": "https://huggingface.co/datasets/allenai/dolma",
            "intended_use": "foundation_pretraining", "upstream_terms_status": "pending",
            "content_rights_status": "unknown", "privacy_status": "pending",
            "provenance_status": "complete_and_version_pinned",
        })
        self.assertIn("dataset_or_database_license_may_not_cover_underlying_works", result["warnings"])
        self.assertFalse(result["training_eligibility_granted"])

    def test_complete_metadata_still_does_not_auto_authorize_training(self):
        record = {
            "source_id": "contributor-docs", "source_url": "https://example.org/source",
            "version": "v1", "resource_type": "content_collection", "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "intended_use": "foundation_pretraining", "upstream_terms_status": "checked_and_compatible",
            "content_rights_status": "contributor_owned_permission", "privacy_status": "screened_no_unresolved_personal_data",
            "provenance_status": "complete_and_version_pinned",
        }
        result = assess_open_data_record(record)
        self.assertEqual(result["status"], "evidence_complete_external_rights_review_still_required")
        self.assertFalse(result["training_eligibility_granted"])
        self.assertFalse(result["legal_clearance_certified"])


if __name__ == "__main__":
    unittest.main()
