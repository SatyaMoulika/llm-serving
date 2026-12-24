import subprocess
import modal

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 8000 
MINUTES = 60
EXTRA_FLAGS = ["--max-num-seqs", "1", "--no-enable-prefix-caching"]

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
app = modal.App("llm-serving")


@app.server(
    image=image,
    gpu="L4",
    port=PORT,
    routing_region="us-east",
    volumes={"/root/.cache/huggingface": hf_cache},
    startup_timeout=10 * MINUTES,
    scaledown_window=5 * MINUTES,  # idle time before the GPU is released
    max_containers=1,              # never pay for more than one GPU
    target_concurrency=32,
    unauthenticated=False,         # requires a Modal proxy auth token
)
class Server:
    @modal.enter()
    def start(self):
        self.process = subprocess.Popen([
            "vllm", "serve", MODEL_NAME,
            "--served-model-name", "llm",
            "--host", "0.0.0.0", "--port", str(PORT),
            "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.85",
            *EXTRA_FLAGS
        ])

    @modal.exit()
    def stop(self):
        self.process.terminate()
