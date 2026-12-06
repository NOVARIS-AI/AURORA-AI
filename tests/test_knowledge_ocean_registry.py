import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aurora.knowledge_ocean_registry import (
    KnowledgeOceanRegistryError,
    load_registry,
    sources_for_modality,
    validate_source_selection,
)
from aurora.wikidata_knowledge import collect_wikidata_knowledge, _entity_record


class KnowledgeOceanRegistryTests(unittest.TestCase):
    def test_registry_keeps_modalities_separate_and_only_activates_supported_sources(self):
        registry = load_registry("configs/knowledge-ocean-source-registry.json")
        active_text = sources_for_modality(registry, "text")
        self.assertEqual({row["id"] for row in active_text}, {"wikipedia_en", "wikidata", "wiktionary_en", "openalex", "crossref", "nasa_publications", "nist_publications", "nih_bookshelf", "arxiv", "europe_pmc", "stackexchange", "github_open_docs", "openstax", "wikibooks", "onet", "esco"})
        self.assertEqual(sources_for_modality(registry, "image"), [])
        candidates = {row["id"]: row for row in registry["sources"] if row.get("status") == "catalogued_not_ingested"}
        for source_id in ("laion", "datacomp", "obelics", "common_voice", "librispeech", "audioset", "internvid", "webvid"):
            self.assertEqual(candidates[source_id]["training_rights_status"] != "", True)
        self.assertEqual(registry["modalities"]["audio"]["source_groups"]["speech_recognition"], ["common_voice", "librispeech"])
        self.assertEqual(registry["modalities"]["video"]["source_groups"]["video_language"], ["internvid", "webvid"])
        self.assertEqual(registry["operating_rule"], "one_modality_per_ingestion_run")

    def test_rejects_source_from_another_modality_or_unimplemented_adapter(self):
        registry = load_registry("configs/knowledge-ocean-source-registry.json")
        with self.assertRaises(KnowledgeOceanRegistryError):
            validate_source_selection(registry, "text", ["not_a_real_adapter"])
        with self.assertRaises(KnowledgeOceanRegistryError):
            validate_source_selection(registry, "text", ["wikipedia_en", "wikipedia_en"])

    def test_accepts_active_text_sources(self):
        registry = load_registry("configs/knowledge-ocean-source-registry.json")
        selected = validate_source_selection(registry, "text", ["wikipedia_en", "wikidata", "wiktionary_en", "openalex", "crossref", "nasa_publications", "nist_publications", "nih_bookshelf", "arxiv", "europe_pmc", "onet", "esco"])
        self.assertEqual([row["id"] for row in selected], ["wikipedia_en", "wikidata", "wiktionary_en", "openalex", "crossref", "nasa_publications", "nist_publications", "nih_bookshelf", "arxiv", "europe_pmc", "onet", "esco"])


class WikidataKnowledgeTests(unittest.TestCase):
    def test_entity_record_preserves_statements_and_does_not_claim_verification(self):
        payload = {
            "entities": {
                "Q42": {
                    "id": "Q42",
                    "labels": {"en": {"value": "Example"}},
                    "descriptions": {"en": {"value": "an example entity"}},
                    "aliases": {"en": [{"value": "Sample"}]},
                    "claims": {
                        "P31": [{
                            "rank": "normal",
                            "mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": "Q5"}}},
                            "qualifiers": {},
                            "references": [{
                                "snaks": {
                                    "P854": [{
                                        "datavalue": {"value": "https://example.org/source"}
                                    }]
                                }
                            }],
                        }]
                    },
                    "sitelinks": {"enwiki": {"title": "Example"}},
                }
            }
        }
        with patch("aurora.wikidata_knowledge._api_request", return_value=payload):
            row = _entity_record("Q42")
        self.assertEqual(row["label"], "Example")
        self.assertEqual(row["statement_count"], 1)
        self.assertEqual(row["reference_urls"], ["https://example.org/source"])
        self.assertEqual(row["license"], "CC0-1.0 for Wikidata structured data")
        self.assertEqual(row["knowledge_status"], "source_attributed_pending_independent_claim_verification")
        self.assertEqual(row["training_status"], "not_assessed_not_approved")

    def test_collection_stores_bounded_jsonl_and_report_without_training(self):
        entity = {
            "source": "Wikidata",
            "source_id": "wikidata:Q42",
            "entity_id": "Q42",
            "reference_urls": [],
            "training_status": "not_assessed_not_approved",
        }
        with tempfile.TemporaryDirectory() as temp:
            with patch("aurora.wikidata_knowledge._search_entities", return_value=["Q42"]), patch(
                "aurora.wikidata_knowledge._api_request", return_value={"entities": {"Q42": {}}}
            ), patch("aurora.wikidata_knowledge._entity_record", return_value=entity):
                report = collect_wikidata_knowledge(
                    output_dir=temp, topics=["science"], max_entities=1,
                    results_per_topic=1, pause_seconds=0.25,
                )
            row = json.loads((Path(temp) / "wikidata-knowledge.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["entity_id"], "Q42")
            self.assertFalse(report["training_approved"])
            self.assertFalse(report["training_started"])

    def test_rejects_unbounded_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                collect_wikidata_knowledge(
                    output_dir=temp, topics=["science"], max_entities=1001,
                )


if __name__ == "__main__":
    unittest.main()
