# LLM Serving

Serve a small LLM with [vLLM](https://docs.vllm.ai) on a serverless GPU ([Modal](https://modal.com)), and measure its latency and speed.

- Served `Qwen2.5-1.5B-Instruct` with [vLLM](https://docs.vllm.ai) on a serverless NVIDIA L4 GPU on [Modal](https://modal.com).
- Exposed it as an OpenAI-compatible API, protected with a Modal proxy token.
- Wrote a Python client that streams the reply and records time to first token (TTFT) and tokens per second to `results/runs.csv`.
- Kept costs in check: at most one GPU container, released after 5 idle minutes.
