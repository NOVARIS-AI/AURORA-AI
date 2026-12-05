import pytest
from scripts.chat import format_chat_prompt

def test_prompt_formats_current_turn():
    assert format_chat_prompt([], "Hi") == "AURORA conversation\nUser: Hi\nAURORA: "

def test_prompt_includes_history_in_order():
    assert format_chat_prompt([("Hi", "Hello!")], "How are you?") == (
        "AURORA conversation\nUser: Hi\nAURORA: Hello!\nUser: How are you?\nAURORA: "
    )

def test_prompt_rejects_empty_message():
    with pytest.raises(ValueError, match="empty"):
        format_chat_prompt([], "   ")
