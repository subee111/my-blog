"""Every code sample from the post, runnable end to end.

Usage: python examples.py [model]   (default: qwen3:4b)
"""
import sys

import ollama
from openai import OpenAI

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:4b"


def basic_chat() -> None:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "In one sentence, what is a vector database?"}],
        think=False,
    )
    print(response.message.content)


def streaming_chat() -> None:
    stream = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a concise senior Python engineer."},
            {"role": "user", "content": "Give me three tips for writing clean async Python."},
        ],
        options={"temperature": 0.2, "num_ctx": 8192},
        think=False,
        stream=True,
    )
    for chunk in stream:
        print(chunk.message.content, end="", flush=True)
    print()


def openai_compatible() -> None:
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Say hello from a local model in five words."}],
    )
    print(completion.choices[0].message.content)


if __name__ == "__main__":
    for name, fn in [("Basic chat", basic_chat), ("Streaming", streaming_chat),
                     ("OpenAI-compatible", openai_compatible)]:
        print(f"\n=== {name} ===")
        fn()
