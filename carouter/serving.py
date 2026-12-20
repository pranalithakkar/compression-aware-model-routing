"""Serving-side measurement: one streamed request to a vLLM OpenAI server,
timed end to end and metered with the NVML GPU energy counter.

Stdlib only (plus optional pynvml), so the runner works in any environment
that can reach the server.
"""
from __future__ import annotations

import json
import time
import urllib.request

try:
    import pynvml
except ImportError:  # CPU-only dev machines; the runner refuses unless --no-energy
    pynvml = None


class GPUMeter:
    """NVML total-energy counter (mJ since driver load; Volta and newer)."""

    def __init__(self, index=0):
        if pynvml is None:
            raise RuntimeError("pynvml not installed: pip install nvidia-ml-py")
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def energy_j(self):
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0

    def info(self):
        def s(x):
            return x.decode() if isinstance(x, bytes) else x
        return {
            "gpu_name": s(pynvml.nvmlDeviceGetName(self.h)),
            "gpu_uuid": s(pynvml.nvmlDeviceGetUUID(self.h)),
            "driver_version": s(pynvml.nvmlSystemGetDriverVersion()),
            "gpu_mem_total_mib": pynvml.nvmlDeviceGetMemoryInfo(self.h).total / 2**20,
        }

    def n_compute_procs(self):
        return len(pynvml.nvmlDeviceGetComputeRunningProcesses(self.h))

    def idle_power_w(self, seconds=30.0):
        """Mean power over an idle window; call with the model loaded and no requests."""
        e0, t0 = self.energy_j(), time.perf_counter()
        time.sleep(seconds)
        return (self.energy_j() - e0) / (time.perf_counter() - t0)


class NullMeter:
    """Stand-in for --no-energy dry runs; energies are NaN, never fake numbers."""

    def energy_j(self):
        return float("nan")

    def info(self):
        return {"gpu_name": None}

    def n_compute_procs(self):
        return 0

    def idle_power_w(self, seconds=0.0):
        return float("nan")


def stream_chat(base_url, model, prompt, max_tokens, seed=0, timeout=600):
    """One greedy chat completion, streamed. Returns text, timings and token counts.

    temperature=0 and repetition_penalty=1.0 are sent explicitly; the server must
    also run with --generation-config vllm so the checkpoint's sampling defaults
    (Qwen ships repetition_penalty=1.05) are not merged in.
    """
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "repetition_penalty": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    parts, ttft, usage, finish = [], None, {}, None
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    e2e = time.perf_counter() - t0
    if finish is None:
        raise RuntimeError("stream ended without a finish_reason")
    return {
        "response_text": "".join(parts),
        "ttft_s": ttft if ttft is not None else e2e,
        "e2e_s": e2e,
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
    }


def wait_for_server(base_url, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=5) as r:
                return json.loads(r.read())["data"][0]["id"]
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"server at {base_url} not ready after {timeout}s")
