import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aurora.wikipedia_knowledge import (
    WikipediaIntakeError,
    collect_wikipedia_knowledge,
)


class WikipediaKnowledgeTests(unittest.TestCase):
    def test_collect_preserves_source_text_and_provenance_without_approving_training(self):
        page = {
            "schema_version": 1,
            "source": "Wikipedia",
            "source_id": "wikipedia:123",
            "page_id": 123,
            "title": "Photosynthesis",
            "article_url": "https://en.wikipedia.org/wiki/Photosynthesis",
            "revision_id": 987,
            "revision_timestamp": "2026-01-01T00:00:00Z",
            "revision_url": "https://en.wikipedia.org/wiki/Photosynthesis?oldid=987",
            "retrieved_at": "2026-01-02T00:00:00+00:00",
            "content": "Original source extract. Keep this text intact.",
            "content_sha256": "abc",
            "categories": ["Category:Biology"],
            "external_link_urls": ["https://example.org/paper"],
            "external_link_count": 1,
            "license": "CC BY-SA 4.0",
            "attribution": {"required": True, "credit": "Wikipedia contributors"},
            "knowledge_status": "source_attributed_pending_independent_claim_verification",
            "evidence_status": "external_links_present_not_independently_verified",
            "training_status": "not_assessed_not_approved",
            "raw_source_preserved": True,
        }
        with tempfile.TemporaryDirectory() as temp:
            with patch("aurora.wikipedia_knowledge._search_titles", return_value=["Photosynthesis"]), patch(
                "aurora.wikipedia_knowledge._page_record", return_value=page
            ):
                report = collect_wikipedia_knowledge(
                    output_dir=temp, topics=["biology"], max_pages=1,
                    results_per_topic=1, pause_seconds=0.25,
                )
            stored = (Path(temp) / "wikipedia-knowledge.jsonl").read_text(encoding="utf-8")
            row = json.loads(stored)
            self.assertEqual(row["content"], page["content"])
            self.assertEqual(row["revision_id"], 987)
            self.assertEqual(row["training_status"], "not_assessed_not_approved")
            self.assertFalse(report["training_approved"])
            self.assertFalse(report["automatic_fact_verification"])

    def test_rejects_unbounded_page_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(WikipediaIntakeError):
                collect_wikipedia_knowledge(
                    output_dir=temp, topics=["biology"], max_pages=101,
                )

    def test_rejects_aggressive_request_pause(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(WikipediaIntakeError):
                collect_wikipedia_knowledge(
                    output_dir=temp, topics=["biology"], max_pages=1,
                    pause_seconds=0.01,
                )


if __name__ == "__main__":
    unittest.main()
