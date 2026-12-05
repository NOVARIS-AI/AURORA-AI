from aurora.ocean_crawler import OceanCrawlError, _TextExtractor, _host_allowed


def test_host_allowlist_accepts_exact_and_subdomain_only():
    allowed = {"example.org"}
    assert _host_allowed("example.org", allowed)
    assert _host_allowed("docs.example.org", allowed)
    assert not _host_allowed("notexample.org", allowed)
    assert not _host_allowed("example.org.attacker.test", allowed)


def test_html_extractor_skips_script_and_navigation():
    parser = _TextExtractor()
    parser.feed("""
      <html><head><title>Useful page</title><script>secret()</script></head>
      <body><nav>menu item</nav><article><h1>Science</h1><p>Evidence matters.</p>
      <a href="/next">Next page</a></article></body></html>
    """)
    assert parser.title_parts == ["Useful page"]
    assert "Science" in parser.text
    assert "Evidence matters." in parser.text
    assert "secret()" not in parser.text
    assert "menu item" not in parser.text
    assert "/next" in parser.links


def test_crawler_rejects_credentials_and_non_http_scheme():
    from aurora.ocean_crawler import _validate_public_http_url
    import pytest

    with pytest.raises(OceanCrawlError):
        _validate_public_http_url("file:///etc/passwd", {"example.org"})
    with pytest.raises(OceanCrawlError):
        _validate_public_http_url("https://user:pass@example.org/", {"example.org"})

def test_crawler_persists_text_artifact_and_manifest_path(tmp_path, monkeypatch):
    import json
    import aurora.ocean_crawler as crawler

    monkeypatch.setattr(crawler, "_validate_public_http_url", lambda url, domains: url)
    monkeypatch.setattr(crawler, "_robots_allowed", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        crawler, "_read_url",
        lambda *args, **kwargs: (b"<html><title>Test page</title><p>Ocean evidence.</p></html>", "utf-8"),
    )
    monkeypatch.setattr(crawler.time, "sleep", lambda seconds: None)
    report = crawler.crawl_knowledge_ocean(
        ["https://example.org/"], ["example.org"], tmp_path,
        max_pages=1, max_depth=0, delay_seconds=1.0,
    )
    manifest = json.loads((tmp_path / "crawl-manifest.json").read_text(encoding="utf-8"))
    item = manifest["documents"][0]
    artifact = tmp_path / item["staged_text_path"]
    assert artifact.is_file()
    assert artifact.read_text(encoding="utf-8") == "Test page\nOcean evidence."
    assert item["staged_text_path"].startswith("pages/")
    assert report["document_count"] == 1
