---
title: "Run LLMs Locally on Your Mac with Ollama: Setup, Benchmarks and Python API"
description: "Install Ollama on an Apple Silicon Mac, pick the right model for your RAM, call it from Python, and see real tokens-per-second benchmarks."
pubDate: "2026-11-28"
---

Every prompt you send to a hosted LLM costs money, needs an internet connection, and leaves your machine. For a lot of everyday engineering work — prototyping a RAG pipeline, summarising logs, generating test data, experimenting with prompts — you don't need any of that.

An Apple Silicon Mac is one of the best machines you can own for running models locally. Its **unified memory** lets the GPU use most of your RAM for model weights, so a laptop can comfortably run models that would need a dedicated graphics card on a PC.

In this guide we'll:

1. Install **Ollama** and run your first model in under five minutes
2. Choose a model that fits your Mac's memory
3. Call it from **Python** — basic, streaming, and through the OpenAI SDK
4. **Benchmark** several models on real hardware so you can see the speed trade-offs

## Why run models locally?

|                       | Local (Ollama)               | Hosted API            |
| --------------------- | ---------------------------- | --------------------- |
| Cost per request      | Free after download          | Pay per token         |
| Privacy               | Data never leaves your Mac   | Sent to a third party |
| Works offline         | ✅ Yes                       | ❌ No                 |
| Model quality ceiling | Small/medium open models     | Frontier models       |
| Setup                 | One install + model download | API key               |

Local models won't replace frontier models for hard reasoning, but they're excellent for development loops, private data, and high-volume simple tasks where per-token costs add up.

## Step 1: Install Ollama

You have two options. Pick one.

**Option A — the app (recommended).** Download Ollama from [ollama.com/download](https://ollama.com/download), open the `.dmg`, and drag Ollama into Applications. Launch it once: a llama icon appears in your menu bar and the server starts automatically on login. The app also updates itself.

**Option B — Homebrew.**

```bash
brew install ollama
ollama serve   # keep this running in its own terminal tab
```

Verify the install:

```bash
ollama -v
```

Ollama runs a local server at `http://localhost:11434`. Everything — the CLI, the Python library, other tools — talks to that server.

## Step 2: Pick a model that fits your RAM

The single most important rule: **the model must fit in memory**, with room left for macOS and your apps. If it doesn't, it will either refuse to load or crawl.

| Your Mac's memory | Good starting models                           | Approx. download |
| ----------------- | ---------------------------------------------- | ---------------- |
| 8 GB              | `qwen3:1.7b`, `qwen3:4b`                       | 1.4–2.5 GB       |
| 16 GB             | `qwen3:8b`, `gemma4:e4b`                       | 5–7 GB           |
| 32 GB             | `qwen3:14b`, `gemma4:12b`                      | 8–10 GB          |
| 48 GB+            | `gemma4:26b` (mixture-of-experts), `qwen3:30b` | 16–19 GB         |

A few things worth knowing about model names:

- The part after the colon is the **tag**: usually the parameter count (`4b` = 4 billion parameters).
- Default tags are **quantized** (compressed to around 4 bits per weight), which is why an 8B model downloads at ~5 GB instead of ~16 GB, with only a small quality loss.
- **Mixture-of-experts** models like `gemma4:26b` have many parameters but only activate a few billion per token, so they run faster than their size suggests — but they still need the memory to hold all the weights.
  Pull a model and chat with it:

```bash
ollama pull qwen3:4b
ollama run qwen3:4b
```

Type a question, and type `/bye` to exit.

### Commands you'll use daily

| Command                | What it does                                            |
| ---------------------- | ------------------------------------------------------- |
| `ollama list`          | Show downloaded models and their sizes                  |
| `ollama ps`            | Show models currently loaded in memory                  |
| `ollama show qwen3:4b` | Model details: parameters, context length, quantization |
| `ollama stop qwen3:4b` | Unload a model and free its memory                      |
| `ollama rm qwen3:4b`   | Delete a model from disk                                |

## Step 3: Call it from Python

Install the official client:

```bash
pip install ollama
```

### Basic chat

```python
import ollama

response = ollama.chat(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "In one sentence, what is a vector database?"}],
    think=False,
)
print(response.message.content)
```

Qwen 3 is a "thinking" model: by default it reasons step by step before answering. `think=False` turns that off for fast, direct answers. Set it to `True` when you want better reasoning and can wait longer.

### Streaming, system prompts and options

For chat interfaces you want tokens to appear as they're generated, not all at once at the end:

```python
import ollama

stream = ollama.chat(
    model="qwen3:4b",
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
```

Two options worth knowing:

- **`temperature`** — lower is more deterministic. Use 0–0.3 for code and extraction, higher for creative text.
- **`num_ctx`** — the context window in tokens. Bigger windows let you send longer documents but use more memory, so raise it only when you need to.

### Use the OpenAI SDK (drop-in replacement)

Ollama exposes an **OpenAI-compatible endpoint**, so existing code and frameworks can switch to a local model by changing two lines:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # key is required but unused

completion = client.chat.completions.create(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "Say hello from a local model in five words."}],
)
print(completion.choices[0].message.content)
```

This is the most useful trick in this post: you can develop against a free local model and point the same code at a hosted model in production by changing the `base_url` and model name.

### Plain HTTP

No Python needed — any language that can make an HTTP request can use Ollama:

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen3:4b",
  "messages": [{"role": "user", "content": "Why is the sky blue? One sentence."}],
  "think": false,
  "stream": false
}'
```

## Step 4: How fast is it? Real benchmarks

Speed claims online are all over the place, because they depend heavily on the chip, the memory and the model. So I measured it on my own Mac.

**Method.** Each model received the same prompt (explain RAG in about 200 words, then list three failure modes) with temperature 0 and a 300-token limit. I unloaded the model first to measure a **cold load**, then averaged **three warm runs**. Ollama reports exact token counts and timings with every response, so the numbers come straight from the server:

```python
generation_speed = response.eval_count / (response.eval_duration / 1e9)  # tokens per second
```

<!-- TODO (Subee): paste the table and the italic hardware line from bench_ollama.py here -->

How to read the columns:

- **Generation speed** is what you feel: how fast text appears. Roughly 10 tok/s matches reading speed; above 30 tok/s feels instant.
- **Prompt speed** is how quickly the model reads your input. It matters for RAG, where you send long retrieved context.
- **Time to first token** is the delay before the first word appears.
- **Cold load** is a one-off cost when a model is first loaded. Ollama keeps it in memory for five minutes afterwards by default.
<!-- TODO (Subee): 2–3 sentences in your own words: which model you'd pick for daily use on your Mac and why (speed vs quality), and anything that surprised you. -->

## Tips for better performance

- **Keep one model loaded.** Switching models means reloading weights. Set `keep_alive` (for example `keep_alive="30m"` in Python) to keep a model in memory longer while you work.
- **Close memory-hungry apps.** Browsers with dozens of tabs compete with the model for unified memory.
- **Don't oversize the context.** A huge `num_ctx` reserves memory even if you never fill it.
- **Try the MLX builds.** On Apple Silicon, Ollama now uses Apple's MLX framework, and many models also have `-mlx` tags (for example `gemma4:e4b-mlx`). Benchmark both on your machine and keep the faster one.
- **Start small, then scale up.** Begin with a 4B model; move up only if the answers aren't good enough for your task.

## Where this fits in a RAG stack

A local model is perfect for the generation step of a retrieval pipeline during development. Pair it with the retriever from my previous post, [Hybrid Search for RAG: Combining BM25 and Vector Embeddings in Python](/blog/hybrid-search-bm25-vectors-python/), and you have a complete, private RAG system running entirely on your laptop — no API keys, no per-token bill.

## Key takeaways

- **Ollama** turns an Apple Silicon Mac into a capable local LLM server with one install.
- **Match the model to your memory**: 4B models for 8 GB, 8B-class for 16 GB, larger and mixture-of-experts models from 32 GB up.
- The **Python library** covers chat, streaming and options; the **OpenAI-compatible endpoint** lets existing code run locally unchanged.
- **Measure on your own hardware** — `eval_count / eval_duration` gives you exact tokens per second.
  Next up, I'll wire Ollama into the hybrid retriever to build a fully local RAG chatbot end to end.
