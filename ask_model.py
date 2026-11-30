"""Ask a local Ollama model for a structured answer."""

from __future__ import annotations

import json
import sys

from ollama_client import chat_json


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}


def ask(question: str) -> dict[str, str | float]:
    """Send one question to Ollama and validate the model's JSON response."""
    try:
        result = chat_json(
            [
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question clearly. Return an honest confidence "
                        "estimate from 0 to 1."
                    ),
                },
                {"role": "user", "content": question},
            ],
            ANSWER_SCHEMA,
        )
        answer = result["answer"]
        confidence = result["confidence"]
    except (KeyError, TypeError) as error:
        raise RuntimeError(f"Ollama returned an unexpected response: {result!r}") from error

    if not isinstance(answer, str) or not isinstance(confidence, (int, float)):
        raise RuntimeError("The model response did not match the expected answer schema.")
    if not 0 <= confidence <= 1:
        raise RuntimeError("The model confidence must be between 0 and 1.")

    return {"answer": answer, "confidence": confidence}


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python3 ask_model.py "Your question"', file=sys.stderr)
        return 2

    try:
        result = ask(question)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
