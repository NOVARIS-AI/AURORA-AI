import pytest
from aurora.dataset_discovery import DatasetDiscoveryError, _extract_text, _privacy_flags, _request_json

def test_extract_text_only_uses_known_text_fields():
    row = {"text": "A sufficiently long sample text for review.", "image": "should-not-be-included",
           "nested": {"question": "What is science?", "binary": "ignore"}}
    result = _extract_text(row)
    assert "A sufficiently long sample text" in result
    assert "What is science?" in result
    assert "should-not-be-included" not in result

def test_privacy_patterns_quarantine_obvious_identifiers_and_secrets():
    assert "email_address_pattern" in _privacy_flags("Contact user@example.org for details")
    assert "possible_secret_or_credential" in _privacy_flags("api_key=abcdefghijklmnop")
    assert _privacy_flags("Ordinary educational text without identifiers") == []

def test_remote_fetch_rejects_non_huggingface_hosts():
    with pytest.raises(DatasetDiscoveryError, match="Hugging Face"):
        _request_json("https://example.org/api/datasets")

def test_remote_fetch_rejects_http():
    with pytest.raises(DatasetDiscoveryError, match="Hugging Face"):
        _request_json("http://huggingface.co/api/datasets")

def test_remote_fetch_rejects_embedded_credentials():
    with pytest.raises(DatasetDiscoveryError, match="Hugging Face"):
        _request_json("https://user:pass@huggingface.co/api/datasets")
