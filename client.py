import csv
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import requests

URL = os.environ["MODAL_URL"].rstrip("/")
HEADERS = {"Modal-Key": os.environ["MODAL_KEY"], "Modal-Secret": os.environ["MODAL_SECRET"]}
RESULTS = Path(__file__).parent / "results" / "runs.csv"
FIELDS = ["date", "week", "model", "gpu", "change", "run", "start_state",
          "ttft_s", "output_tokens", "tokens_per_s", "notes"]
MODEL, GPU, WEEK = "Qwen2.5-1.5B-Instruct", "L4", 1  # keep in step with serve.py


def save(change, start_state, ttft, tokens, speed):
    rows = []
    if RESULTS.exists():
        with RESULTS.open(newline="") as f:
            # drop blank template rows
            rows = [r for r in csv.DictReader(f) if r.get("ttft_s")]
    run = 1 + sum(r["week"] == str(WEEK) and r["change"] == change for r in rows)
    rows.append(dict(zip(FIELDS, [date.today().isoformat(), WEEK, MODEL, GPU, change, run,
                                  start_state, f"{ttft:.2f}", tokens, f"{speed:.1f}", ""])))
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved run {run} to {RESULTS}")


def wait_until_ready(timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(f"{URL}/health", headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return
        if r.status_code != 503:  # 503 means the container is still starting
            r.raise_for_status()
        time.sleep(3)
    raise TimeoutError("server did not start")


def ask(prompt, change, start_state):
    body = {"model": "llm", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}}
    start, first, tokens = time.time(), None, 0
    with requests.post(f"{URL}/v1/chat/completions", json=body, headers=HEADERS,
                       stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            if chunk.get("choices"):
                text = chunk["choices"][0]["delta"].get("content")
                if text:
                    first = first or time.time()
                    print(text, end="", flush=True)
    end = time.time()
    if first and end > first:
        ttft, speed = first - start, tokens / (end - first)
        print(f"\n\nTTFT: {ttft:.2f}s | tokens: {tokens} | tokens/s: {speed:.1f}")
        save(change, start_state, ttft, tokens, speed)


if __name__ == "__main__":
    change = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    began = time.time()
    wait_until_ready()
    start_state = "cold" if time.time() - began > 10 else "warm"  # rough guess
    ask("Explain the KV cache in five sentences.", change, start_state)