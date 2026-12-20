"""Print the `vllm serve` arguments for a variant from configs/models.yaml.

    vllm serve $(python scripts/vllm_args.py int4) --port 8000
    vllm serve $(python scripts/vllm_args.py int4 --gpu-memory-utilization 0.3) --port 8000
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from carouter import load_yaml  # noqa: E402


def serve_args(variant, gpu_memory_utilization=None):
    """Argument list for `vllm serve`; optionally override the memory budget."""
    cfg = load_yaml("configs/models.yaml")
    v, s = cfg["variants"][variant], cfg["serving"]
    util = s["gpu_memory_utilization"] if gpu_memory_utilization is None else gpu_memory_utilization
    args = [v["checkpoint"], "--revision", v["revision"], "--dtype", v["dtype"],
            "--max-model-len", s["max_model_len"], "--gpu-memory-utilization", util,
            "--seed", s["seed"], "--generation-config", s["generation_config"],
            "--served-model-name", variant]
    if v["quantization"]:
        args += ["--quantization", v["quantization"]]
    return [str(a) for a in args]


if __name__ == "__main__":
    util = None
    if "--gpu-memory-utilization" in sys.argv:
        util = float(sys.argv[sys.argv.index("--gpu-memory-utilization") + 1])
    print(" ".join(serve_args(sys.argv[1], util)))
