"""Export a compact label table for training routers where the full cache isn't
available (e.g. a GPU job on HPC): one row per prompt with its split, dataset,
per-variant correctness and cost. About 1 MB instead of the ~600 MB cache.

    python scripts/export_labels.py --variants fp16 int4 small --out data/router_labels.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import load_yaml  # noqa: E402
from carouter.labels import load_cache  # noqa: E402
from carouter.splits import router_splits, split_labels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["fp16", "int4", "small"])
ap.add_argument("--config", default="configs/router.yaml")
ap.add_argument("--out", default="data/router_labels.csv")
a = ap.parse_args()

cfg = load_yaml(a.config); rc = cfg["router"]
df = load_cache(cfg["paths"]["cache_dir"], a.variants, cfg["paths"]["subsets"])
sp = router_splits(df, rc["test_size"], rc.get("val_size", 0.2), cfg["seed"])
cols = ["dataset"] + [f"{m}_{v}" for v in a.variants for m in ("correct", "energy_est_j", "e2e_s")
                      if f"{m}_{v}" in df]
out = df[cols].copy()
out.insert(0, "split", split_labels(df, sp))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index_label="id")
print(f"{len(out)} rows -> {a.out}:", out["split"].value_counts().to_dict())
