import hashlib
import json

from aurora import openstax_knowledge as source


def _cnxml(title="Motion", paragraph="Physics explains motion through measurable quantities and mathematical models."):
    return (
        '<document xmlns="http://cnx.rice.edu/cnxml">'
        '<title>' + title + '</title><content><section><para>' + paragraph + '</para></section></content>'
        '</document>'
    )


def test_collects_only_exact_cc_by_books_and_extracts_real_module_text(tmp_path, monkeypatch):
    calls = []

    def fake_json(url):
        if "/git/trees/" not in url:
            return {"default_branch": "main", "license": {"spdx_id": "CC-BY-4.0"}}
        return {
            "sha": "tree123", "truncated": False,
            "tree": [
                {"type": "blob", "path": "modules/m1/index.cnxml", "size": 500},
                {"type": "blob", "path": "modules/m2/index.cnxml", "size": 500},
                {"type": "blob", "path": "modules/m3/index.cnxml", "size": 500},
                {"type": "blob", "path": "modules/m4/README.md", "size": 500},
                {"type": "blob", "path": "media/image.png", "size": 500},
            ],
        }

    def fake_raw(url):
        calls.append(url)
        if url.endswith("/README.md"):
            return "# OpenStax book\\nLicense: Creative Commons Attribution (CC BY 4.0)"
        if url.endswith("/LICENSE"):
            return "Attribution 4.0 International\\nCreative Commons Attribution 4.0 International Public License"
        return _cnxml(paragraph="This chapter contains an explanatory discussion of physics and the scientific method. " * 5)

    monkeypatch.setattr(source, "_github_json", fake_json)
    monkeypatch.setattr(source, "_raw_text", fake_raw)
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    report = source.collect_openstax_textbooks(tmp_path, per_book=1)
    rows = [json.loads(line) for line in (tmp_path / "openstax-textbooks.jsonl").read_text().splitlines()]
    assert report["records"] == 3
    assert len(rows) == 3
    assert all(row["full_text_fetched"] is True for row in rows)
    assert all(row["training_approved"] is False for row in rows)
    assert all(row["license"] == "CC-BY-4.0" for row in rows)
    assert all("Motion" in row["content"] for row in rows)
    assert all(hashlib.sha256(row["content"].encode()).hexdigest() == row["content_sha256"] for row in rows)
    assert all(row["privacy_status"] == "automated_pattern_screen_pending_candidate_pack" for row in rows)
    assert len(calls) == 9


def test_skips_non_cc_by_or_unknown_book_licences(tmp_path, monkeypatch):
    def fake_json(url):
        if "/git/trees/" in url:
            raise AssertionError("must not fetch a book tree when licence is not exact CC BY 4.0")
        return {"default_branch": "main", "license": {"spdx_id": "CC-BY-NC-SA-4.0"}}

    monkeypatch.setattr(source, "_github_json", fake_json)
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    report = source.collect_openstax_textbooks(tmp_path)
    assert report["records"] == 0
    assert all(book["status"] == "skipped_license_not_exact_cc_by_4" for book in report["books"])


def test_rejects_truncated_tree_and_xml_entity_declarations(tmp_path, monkeypatch):
    def fake_json(url):
        if "/git/trees/" in url:
            return {"sha": "tree", "truncated": True, "tree": []}
        return {"default_branch": "main", "license": {"spdx_id": "CC-BY-4.0"}}

    monkeypatch.setattr(source, "_github_json", fake_json)
    monkeypatch.setattr(
        source,
        "_raw_text",
        lambda url: (
            "# OpenStax book\\nLicense: Creative Commons Attribution (CC BY 4.0)"
            if url.endswith("/README.md")
            else "Attribution 4.0 International\\nCreative Commons Attribution 4.0 International Public License"
        ),
    )
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    report = source.collect_openstax_textbooks(tmp_path)
    assert report["records"] == 0
    assert any("truncated" in item["error"] for item in report["errors"])
    try:
        source._extract_cnxml('<!DOCTYPE x [<!ENTITY a "boom">]><document>&a;</document>')
    except ValueError as exc:
        assert "DOCTYPE" in str(exc)
    else:
        raise AssertionError("DOCTYPE should be rejected")


def test_skips_malformed_cnxml_without_losing_other_modules(tmp_path, monkeypatch):
    def fake_json(url):
        if "/git/trees/" in url:
            return {"sha": "tree", "truncated": False, "tree": [
                {"type": "blob", "path": "modules/bad/index.cnxml", "size": 500},
                {"type": "blob", "path": "modules/good/index.cnxml", "size": 500},
            ]}
        return {"default_branch": "main", "license": {"spdx_id": "CC-BY-4.0"}}

    def fake_raw(url):
        if url.endswith("/README.md"):
            return "# OpenStax book\\nLicense: Creative Commons Attribution (CC BY 4.0)"
        if url.endswith("/LICENSE"):
            return "Attribution 4.0 International\\nCreative Commons Attribution 4.0 International Public License"
        return "<broken" if "/bad/" in url else _cnxml(paragraph="A sufficiently long clean scientific chapter text. " * 8)

    monkeypatch.setattr(source, "_github_json", fake_json)
    monkeypatch.setattr(source, "_raw_text", fake_raw)
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    report = source.collect_openstax_textbooks(tmp_path, per_book=2)
    assert report["records"] == 3
    assert len(report["errors"]) == 3



def test_skips_book_when_license_file_is_not_cc_by_even_if_repository_metadata_is(tmp_path, monkeypatch):
    def fake_json(url):
        if "/git/trees/" in url:
            raise AssertionError("tree should not be fetched after a book-level licence mismatch")
        return {"default_branch": "main", "license": {"spdx_id": "CC-BY-4.0"}}

    def fake_raw(url):
        if url.endswith("/README.md"):
            return "# Book\\nCC BY 4.0"
        if url.endswith("/LICENSE"):
            return "Attribution-NonCommercial-ShareAlike 4.0 International"
        raise AssertionError("module content must not be fetched")

    monkeypatch.setattr(source, "_github_json", fake_json)
    monkeypatch.setattr(source, "_raw_text", fake_raw)
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    report = source.collect_openstax_textbooks(tmp_path)
    assert report["records"] == 0
    assert all(
        book["status"] == "skipped_book_level_license_notice_not_exact_cc_by_4"
        for book in report["books"]
    )
