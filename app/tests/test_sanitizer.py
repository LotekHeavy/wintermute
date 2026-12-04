"""Unit tests for Context Sanitizer."""

from wintermute.sanitizer import sanitize_messages, strip_thinking_blocks


def test_strip_thinking_blocks() -> None:
    raw_gemma = "<|channel>thought\nstep 1\nstep 2<channel|>\nFinal answer."
    assert strip_thinking_blocks(raw_gemma) == "Final answer."

    raw_xml = "<think>internal reasoning</think>\nHello!"
    assert strip_thinking_blocks(raw_xml) == "Hello!"

    raw_unclosed = "Done.<|channel>thought dangling"
    assert strip_thinking_blocks(raw_unclosed) == "Done."


def test_sanitize_messages_preserves_user_and_strips_assistant() -> None:
    messages = [
        {"role": "system", "content": "You are Wintermute."},
        {"role": "user", "content": "Keep <think>example</think> in user prompt"},
        {
            "role": "assistant",
            "content": "<|channel>thought\nsecret<channel|>Clean reply.",
            "reasoning_content": "secret",
        },
    ]
    cleaned = sanitize_messages(messages)
    assert cleaned[1]["content"] == "Keep <think>example</think> in user prompt"
    assert cleaned[2]["content"] == "Clean reply."
    assert "reasoning_content" not in cleaned[2]
