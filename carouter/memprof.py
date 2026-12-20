"""Pure helpers for the peak-memory experiment (scripts/profile_memory.py).

No GPU or vLLM imports here, so they are unit-tested on a laptop.
"""
from __future__ import annotations

import re

# vLLM prints its startup memory profile in slightly different words across versions,
# so each quantity has several patterns; the raw lines are kept as well.
_PATTERNS = {
    "weights_gib": [r"[Mm]odel weights take ([\d.]+) ?GiB",
                    r"Actual usage is ([\d.]+) ?GiB for consumed memory",  # vLLM 0.35: incl. non-torch
                    r"[Mm]odel loading took ([\d.]+) ?GiB",
                    r"[Ll]oading (?:model )?weights took ([\d.]+) ?GiB"],
    "activation_peak_gib": [r"([\d.]+) ?GiB for peak activation",
                            r"activation peak memory takes ([\d.]+) ?GiB",
                            r"peak activation memory[^\d]*([\d.]+) ?GiB",
                            r"torch peak memory increase[^\d]*([\d.]+) ?GiB"],
    "non_torch_gib": [r"non_torch_memory takes ([\d.]+) ?GiB",
                      r"non-torch memory[^\d]*([\d.]+) ?GiB"],
    "cuda_graph_gib": [r"([\d.]+) ?GiB for CUDAGraph memory",
                       r"[Gg]raph capturing finished in [\d.]+ secs?, took ([\d.]+) ?GiB",
                       r"CUDA graph[^\n]*?took ([\d.]+) ?GiB"],
    "kv_cache_gib": [r"KV cache blocks \(([\d.]+) ?GiB\) fit",
                     r"[Aa]vailable KV cache memory: ([\d.]+) ?GiB",
                     r"memory reserved for KV Cache is ([\d.]+) ?GiB",
                     r"KV [Cc]ache (?:memory )?(?:size )?(?:is|=) ([\d.]+) ?GiB"],
    "kv_cache_tokens": [r"GPU KV cache size: ([\d,]+) tokens"],
}
_KEEP = re.compile(r"GiB|KV cache|memory|[Mm]ax(imum)? concurrency", re.I)


def parse_vllm_memory(log_text: str, max_lines: int = 60) -> dict:
    """Extract the memory breakdown vLLM logs at startup. Missing values are None."""
    out = {}
    for key, pats in _PATTERNS.items():
        val = None
        for p in pats:
            m = re.findall(p, log_text)
            if m:
                val = m[-1].replace(",", "")  # last occurrence: the final profile
                break
        out[key] = (int(val) if key == "kv_cache_tokens" else float(val)) if val else None
    out["raw_lines"] = [ln.strip() for ln in log_text.splitlines() if _KEEP.search(ln)][-max_lines:]
    return out


def search_min_util(ok, lo: float, hi: float, tol: float = 0.0125, max_steps: int = 10):
    """Smallest gpu_memory_utilization in (lo, hi] for which ok(u) is True.

    Assumes monotonicity (more memory never breaks a working config) and that ok(hi)
    is True; `hi` must already have been checked by the caller. Returns (u, trials)
    where trials is a list of (u, ok) in the order tried.
    """
    trials = []
    for _ in range(max_steps):
        if hi - lo <= tol:
            break
        mid = round((lo + hi) / 2, 4)
        good = bool(ok(mid))
        trials.append((mid, good))
        if good:
            hi = mid
        else:
            lo = mid
    return hi, trials


def kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int = 2):
    """KV-cache bytes per token: keys and values for every layer."""
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
