# LLM Serving

Serve a small LLM with [vLLM](https://docs.vllm.ai) on a serverless GPU ([Modal](https://modal.com)), and measure its latency and speed.

| | |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| GPU | 1 x NVIDIA L4 |
| Server | vLLM 0.21.0, OpenAI-compatible API |
| Auth | Modal proxy token |

## How it works

```
client.py --HTTPS + proxy token--> Modal Server --> vLLM on an L4 GPU
```

The GPU starts on the first request and is released after 5 idle minutes. At most one container runs. Model weights are cached in a Modal Volume.

## Project structure

```
llm-serving/
├── serve.py          # Modal app that starts vLLM
├── client.py         # streams a reply, records TTFT and tokens/s
├── requirements.txt
├── .env.example      # copy to .env
└── results/runs.csv  # measurements, created on first run
```

## Setup

You need Python 3.12 (tested setup) and a Modal account. No local GPU is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
modal setup
```

Create a proxy token and allow it in the environment you deploy to:

```bash
modal workspace proxy-tokens create
modal workspace proxy-tokens allow <wk-token-id> main
```

Deploy, then configure the client:

```bash
modal deploy serve.py          # prints a https://...modal.direct URL
cp .env.example .env           # fill in the URL, token ID and secret
chmod 600 .env
```

## Usage

```bash
set -a; source .env; set +a
python client.py               # saved as "baseline"
python client.py my-change     # label an experiment
```

The first request is slow (cold start). Stop the app when finished:

```bash
modal app stop llm-serving
```

## Metrics

| Column | Meaning |
|---|---|
| `ttft_s` | Seconds from request to first token (after the server is ready) |
| `tokens_per_s` | Output tokens divided by generation time |
| `start_state` | `cold` or `warm`, estimated from how long the server took to respond |

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `401 Webhook token not found` | Token not allowed in the environment, or deleted |
| `405 Method Not Allowed` | `MODAL_URL` is the dashboard page, not the `modal.direct` endpoint |
| `NameResolutionError` | Placeholder URL, or a DNS/network problem |
| `503` | Server is still starting |

Logs: `modal app logs llm-serving`