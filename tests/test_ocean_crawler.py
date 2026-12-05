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
