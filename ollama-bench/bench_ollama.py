"""Benchmark local LLMs in Ollama on this machine.

For each model: cold load time, prompt speed, generation speed (tokens/s),
time to first token, and memory used. Prints a Markdown table for the blog post.

Usage:
    python bench_ollama.py                       # default model set
    python bench_ollama.py qwen3:4b gemma4:e4b   # your own list
"""
from __future__ import annotations

import platform
import statistics
import subprocess
import sys

import httpx
import ollama

DEFAULT_MODELS = ["qwen3:1.7b", "qwen3:4b", "gemma4:e4b", "qwen3:8b"]
PROMPT = (
    "Explain retrieval-augmented generation (RAG) to a software engineer "
    "in about 200 words, then list three common failure modes."
)
WARM_RUNS = 3
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 300}
NS = 1e9


def generate(model: str, **kwargs):
    """Call generate with thinking off; retry without the flag for models that reject it."""
    try:
        return ollama.generate(model=model, think=False, **kwargs)
    except ollama.ResponseError as exc:
        if "think" not in str(exc).lower():
            raise
        return ollama.generate(model=model, **kwargs)


def unload(model: str) -> None:
    ollama.generate(model=model, prompt="", keep_alive=0)


def tok_per_s(count: int | None, duration_ns: int | None) -> float:
    return (count or 0) / (duration_ns / NS) if duration_ns else 0.0


def memory_gb(model: str) -> float:
    for m in ollama.ps().models:
        if m.model == model:
            return (m.size_vram or m.size or 0) / 1e9
    return 0.0


def installed_models() -> dict[str, float]:
    return {m.model: (m.size or 0) / 1e9 for m in ollama.list().models}


def bench(model: str) -> dict[str, float]:
    unload(model)
    cold = generate(model, prompt=PROMPT, options=OPTIONS)
    runs = [generate(model, prompt=PROMPT, options=OPTIONS) for _ in range(WARM_RUNS)]
    return {
        "load_s": (cold.load_duration or 0) / NS,
        "prompt_tps": statistics.mean(
            tok_per_s(r.prompt_eval_count, r.prompt_eval_duration) for r in runs
        ),
        "gen_tps": statistics.mean(tok_per_s(r.eval_count, r.eval_duration) for r in runs),
        "ttft_ms": statistics.mean(
            ((r.load_duration or 0) + (r.prompt_eval_duration or 0)) / 1e6 for r in runs
        ),
        "mem_gb": memory_gb(model),
    }


def hardware() -> str:
    if platform.system() == "Darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
            return f"{chip}, {ram:.0f} GB unified memory"
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    return f"{platform.system()} {platform.machine()}"


def main() -> None:
    models = sys.argv[1:] or DEFAULT_MODELS
    try:
        available = installed_models()
        version = httpx.get("http://localhost:11434/api/version", timeout=5).json().get("version", "?")
    except Exception as exc:  # server not running
        sys.exit(f"Cannot reach Ollama ({exc}). Open the Ollama app or run `ollama serve`.")

    results = {}
    for model in models:
        if model not in available:
            print(f"Skipping {model}: not installed (run `ollama pull {model}`)")
            continue
        print(f"Benchmarking {model} ...")
        results[model] = bench(model)
        unload(model)

    if not results:
        sys.exit("No models benchmarked.")

    print("\n--- Paste below into the blog post ---\n")
    print("| Model | Download | Memory in use | Cold load | Prompt speed | Generation speed | Time to first token |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for model, r in results.items():
        print(
            f"| `{model}` | {available[model]:.1f} GB | {r['mem_gb']:.1f} GB | {r['load_s']:.1f} s | "
            f"{r['prompt_tps']:.0f} tok/s | **{r['gen_tps']:.1f} tok/s** | {r['ttft_ms']:.0f} ms |"
        )
    print(
        f"\n*{hardware()} · Ollama {version} · temperature 0, 300 max tokens, "
        f"mean of {WARM_RUNS} warm runs*"
    )


if __name__ == "__main__":
    main()
