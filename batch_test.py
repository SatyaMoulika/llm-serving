import csv, statistics, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from client import stream_chat, wait_until_ready

RESULTS = Path(__file__).parent / "results" / "batching.csv"
FIELDS = ["time", "label", "concurrency", "repeat",
          "median_ttft_s", "wall_s", "throughput_tok_s"]
LEVELS = [1, 4, 16, 32]
REPEATS = 3
MAX_TOKENS = 128


def one_request(_):
    # The unique prefix stops requests from sharing a cached beginning
    prompt = f"{uuid.uuid4()} Explain the KV cache."
    return stream_chat(prompt, max_tokens=MAX_TOKENS, ignore_eos=True)


def run_burst(n):
    """Send n requests at once and summarise them."""
    with ThreadPoolExecutor(max_workers=n) as pool:
        start = time.perf_counter()
        results = list(pool.map(one_request, range(n)))
        wall = time.perf_counter() - start
    ttft = statistics.median(r[0] for r in results)
    throughput = sum(r[2] for r in results) / wall
    return ttft, wall, throughput


def append_row(row):
    RESULTS.parent.mkdir(exist_ok=True)
    is_new = not RESULTS.exists()
    with RESULTS.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 batch_test.py <label>, e.g. max-num-seqs-1")
    label = sys.argv[1]  # a label only: the server setting lives in serve.py
    wait_until_ready()
    one_request(0)  # warm-up, not recorded
    for n in LEVELS:
        for repeat in range(1, REPEATS + 1):
            ttft, wall, throughput = run_burst(n)
            print(f"n={n:2} run={repeat} TTFT={ttft:.2f}s "
                  f"wall={wall:.1f}s throughput={throughput:.0f} tok/s")
            append_row({"time": datetime.now().isoformat(timespec="seconds"),
                        "label": label, "concurrency": n, "repeat": repeat,
                        "median_ttft_s": f"{ttft:.2f}", "wall_s": f"{wall:.2f}",
                        "throughput_tok_s": f"{throughput:.1f}"})


if __name__ == "__main__":
    main()