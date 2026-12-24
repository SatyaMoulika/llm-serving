import csv, json, os, sys, time
from datetime import date
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SESSION = requests.Session()
retry = Retry(total=None, connect=5, read=0, status=0, other=0, backoff_factor=1)
SESSION.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))

URL = os.environ["MODAL_URL"].rstrip("/")
HEADERS = {"Modal-Key": os.environ["MODAL_KEY"], "Modal-Secret": os.environ["MODAL_SECRET"]}
RESULTS = Path(__file__).parent / "results" / "runs.csv"
FIELDS = ["date", "week", "model", "gpu", "change", "run", "start_state",
          "ttft_s", "output_tokens", "tokens_per_s", "notes"]
MODEL, GPU, WEEK = "Qwen2.5-1.5B-Instruct", "L4", 1  # keep in step with serve.py


def wait_until_ready(timeout=900):
    """Wait for the server. Retry temporary problems, fail fast on the rest."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{URL}/health", headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return
            if r.status_code != 503:  # 503 means the container is still starting
                r.raise_for_status()  # e.g. 401: retrying will not help
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            print(f"Network problem, retrying: {type(e).__name__}")
        time.sleep(3)
    raise TimeoutError("server did not become ready")


def stream_chat(prompt, max_tokens=256, ignore_eos=False, on_text=None):
    """Send one request. Return (ttft_s, total_s, output_tokens)."""
    body = {"model": "llm", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "ignore_eos": ignore_eos,
            "stream": True, "stream_options": {"include_usage": True}}
    start, first, tokens = time.perf_counter(), None, 0
    with SESSION.post(f"{URL}/v1/chat/completions", json=body, headers=HEADERS,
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
                    if first is None:
                        first = time.perf_counter()
                    if on_text:
                        on_text(text)
    total = time.perf_counter() - start
    if first is None or tokens == 0:
        raise RuntimeError("stream ended without text or token usage")
    return first - start, total, tokens


def save(change, start_state, ttft, tokens, speed):
    rows = []
    if RESULTS.exists():
        with RESULTS.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("ttft_s")]  # drop blank rows
    run = 1 + sum(r["week"] == str(WEEK) and r["change"] == change for r in rows)
    rows.append(dict(zip(FIELDS, [date.today().isoformat(), WEEK, MODEL, GPU, change, run,
                                  start_state, f"{ttft:.2f}", tokens, f"{speed:.1f}", ""])))
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved run {run} to {RESULTS}")


def ask(prompt, change, start_state):
    ttft, total, tokens = stream_chat(
        prompt, on_text=lambda t: print(t, end="", flush=True))
    speed = tokens / (total - ttft)
    print(f"\n\nTTFT: {ttft:.2f}s | tokens: {tokens} | tokens/s: {speed:.1f}")
    save(change, start_state, ttft, tokens, speed)


if __name__ == "__main__":
    change = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    began = time.time()
    wait_until_ready()
    start_state = "cold" if time.time() - began > 10 else "warm"  # rough guess
    ask("Explain the KV cache in five sentences.", change, start_state)