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
            "citation_reference_count": 1,
            "citation_reference_urls": ["https://example.org/paper"],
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

    def test_page_parser_extracts_reference_markup_but_does_not_call_it_verified(self):
        payload = {
            "query": {
                "pages": [{
                    "pageid": 7,
                    "title": "Test page",
                    "fullurl": "https://en.wikipedia.org/wiki/Test_page",
                    "extract": "A sample article extract.",
                    "categories": [{"title": "Category:Science"}],
                    "extlinks": [{"url": "https://example.org"}],
                    "revisions": [{
                        "revid": 42,
                        "timestamp": "2026-01-01T00:00:00Z",
                        "slots": {"main": {"content": '<ref>{{cite web|url=https://evidence.example/paper}}</ref>'}},
                    }],
                }]
            }
        }
        with patch("aurora.wikipedia_knowledge._api_request", return_value=payload):
            from aurora.wikipedia_knowledge import _page_record
            row = _page_record("Test page", max_chars=1000)
        self.assertEqual(row["citation_reference_count"], 1)
        self.assertEqual(row["citation_reference_urls"], ["https://evidence.example/paper"])
        self.assertEqual(row["knowledge_status"], "source_attributed_pending_independent_claim_verification")
        self.assertEqual(row["training_status"], "not_assessed_not_approved")

    def test_api_request_retries_transient_rate_limit(self):
        import io
        import urllib.error
        from unittest.mock import MagicMock
        from aurora.wikipedia_knowledge import _api_request

        response = MagicMock()
        response.__enter__.return_value = response
        response.geturl.return_value = "https://en.wikipedia.org/w/api.php"
        response.read.return_value = b'{"query":{"search":[]}}'
        rate_limit = urllib.error.HTTPError(
            "https://en.wikipedia.org/w/api.php", 429, "Too Many Requests",
            {"Retry-After": "1"}, io.BytesIO(b"")
        )
        with patch("aurora.wikipedia_knowledge.urllib.request.urlopen",
                   side_effect=[rate_limit, response]), patch(
            "aurora.wikipedia_knowledge.time.sleep") as sleep:
            result = _api_request({"action": "query"})
        self.assertEqual(result, {"query": {"search": []}})
        sleep.assert_called_once_with(1.0)

    def test_rejects_unbounded_page_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(WikipediaIntakeError):
                collect_wikipedia_knowledge(
                    output_dir=temp, topics=["biology"], max_pages=201,
                )

    def test_accepts_expanded_page_limit(self):
        page = {"source_id": "wikipedia:123", "content": "A source extract.", "external_link_urls": [], "citation_reference_count": 0}
        with tempfile.TemporaryDirectory() as temp:
            with patch("aurora.wikipedia_knowledge._search_titles", return_value=["Test"]), patch(
                "aurora.wikipedia_knowledge._page_record", return_value=page
            ):
                report = collect_wikipedia_knowledge(
                    output_dir=temp, topics=["biology"], max_pages=200,
                    results_per_topic=1, pause_seconds=0.25,
                )
        self.assertEqual(report["pages_requested"], 1)

    def test_rejects_aggressive_request_pause(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(WikipediaIntakeError):
                collect_wikipedia_knowledge(
                    output_dir=temp, topics=["biology"], max_pages=1,
                    pause_seconds=0.01,
                )


if __name__ == "__main__":
    unittest.main()
