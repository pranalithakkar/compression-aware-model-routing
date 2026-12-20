"""Prompt embedders for the router.

  * "tfidf"                      CPU-only baseline (TF-IDF + SVD), no downloads
  * "sentence-transformers/..."  any sentence-transformers model (default MiniLM)
  * "hf:<model>"                 mean-pooled last hidden state of an HF model,
                                 e.g. hf:Qwen/Qwen2.5-0.5B-Instruct (ablation)

Each embedder exposes fit(texts) / transform(texts) so it can also be timed at
bs=1 for router-overhead measurement.
"""
from __future__ import annotations

import numpy as np


class TfidfEmbedder:
    def __init__(self, dim=256, seed=0):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.svd = TruncatedSVD(dim, random_state=seed)

    def fit(self, texts):
        X = self.vec.fit_transform(texts)
        self.svd.n_components = min(self.svd.n_components, X.shape[1] - 1)
        self.svd.fit(X)
        return self

    def transform(self, texts):
        return self.svd.transform(self.vec.transform(texts)).astype(np.float32)


class STEmbedder:
    def __init__(self, name, device=None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name, device=device)

    def fit(self, texts):
        return self

    def transform(self, texts):
        return self.m.encode(list(texts), batch_size=64, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)


class HFMeanPoolEmbedder:
    def __init__(self, name, device="cuda", max_len=512):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device, self.max_len = torch, device, max_len
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()

    def fit(self, texts):
        return self

    def transform(self, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(list(texts[i:i + bs]), return_tensors="pt", padding=True,
                           truncation=True, max_length=self.max_len).to(self.device)
            with self.torch.no_grad():
                h = self.m(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
        return np.concatenate(out)


def make_embedder(name, **kw):
    if name == "tfidf":
        return TfidfEmbedder(**kw)
    if name.startswith("hf:"):
        return HFMeanPoolEmbedder(name[3:], **kw)
    return STEmbedder(name, **kw)
