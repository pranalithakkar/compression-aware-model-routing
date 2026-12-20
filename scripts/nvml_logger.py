"""Log one GPU's cumulative NVML energy counter, power and memory to a CSV.

Runs until killed. Each row: unix time, energy (J, the board's cumulative
counter), power (W), memory used (MiB). Used when servers sit on different
nodes, where no single process can meter every GPU:
scripts/attribute_energy.py later cuts each run's window out of these logs.

    python scripts/nvml_logger.py --out results/routed_load_separate/energy_fp16.csv --interval 0.1
"""
import argparse
import signal
import sys
import time

import pynvml

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--interval", type=float, default=0.1)
a = ap.parse_args()

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(a.gpu)
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
with open(a.out, "w", buffering=1) as f:
    f.write("time,energy_j,power_w,mem_mib\n")
    while not stop:
        f.write(f"{time.time():.3f},{pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0:.3f},"
                f"{pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0:.1f},"
                f"{pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20:.0f}\n")
        time.sleep(a.interval)
sys.exit(0)
