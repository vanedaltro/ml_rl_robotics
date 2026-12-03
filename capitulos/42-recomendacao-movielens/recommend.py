"""Offline MovieLens 100K ranked recommendation, with one global time split."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import urllib.request
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
from torch import nn

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MODEL_NAMES = ("popularity", "item_knn", "pytorch_bpr")
SEEDS = (7, 17, 29)
K = 10
POSITIVE = 4


def download(path: Path) -> None:
    """Download only when explicitly requested; no extraction is needed."""
    if path.exists():
        raise FileExistsError(f"Arquivo já existe: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    # Validate before writing our local copy.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.getinfo("ml-100k/u.data")
    path.write_bytes(data)


def load_ratings(path: Path) -> np.ndarray:
    with zipfile.ZipFile(path) as archive, archive.open("ml-100k/u.data") as stream:
        rows = np.loadtxt(stream, dtype=np.int64, delimiter="\t")
    if rows.shape != (100_000, 4):
        raise ValueError("Esperava 100.000 avaliações com quatro colunas.")
    return rows


def time_split(rows: np.ndarray, fraction: float = 0.8):
    """Train < cutoff <= test. Move timestamp ties together, never random split."""
    if not 0 < fraction < 1 or len(rows) < 2:
        raise ValueError("Partição temporal inválida.")
    cutoff = int(np.sort(rows[:, 3])[int(fraction * len(rows))])
    before = rows[:, 3] < cutoff
    if not before.any() or before.all():
        raise ValueError("Partição vazia: confirme os timestamps e a fração.")
    return rows[before], rows[~before], cutoff


def make_train(train: np.ndarray):
    users, items = np.unique(train[:, 0]), np.unique(train[:, 1])
    user_idx = {int(u): n for n, u in enumerate(users)}
    item_idx = {int(i): n for n, i in enumerate(items)}
    seen = np.zeros((len(users), len(items)), dtype=np.bool_)
    positive = np.zeros_like(seen)
    for u, i, rating, _ in train:
        r, c = user_idx[int(u)], item_idx[int(i)]
        seen[r, c] = True
        positive[r, c] |= rating >= POSITIVE
    return user_idx, item_idx, seen, positive


def item_knn(positive: np.ndarray, neighbors: int = 40) -> np.ndarray:
    """Directed top-K cosine neighbors for each candidate, then sum profile support."""
    if neighbors < 1:
        raise ValueError("neighbors deve ser positivo.")
    x = positive.astype(np.float32)
    # Binary user-item rows; cosine is computed between columns.
    norm = np.sqrt(x.sum(axis=0))
    co = x.T @ x
    denom = norm[:, None] * norm[None, :]
    sim = np.divide(co, denom, out=np.zeros_like(co), where=denom > 0)
    np.fill_diagonal(sim, 0)
    keep = np.argsort(-sim, axis=1, kind="stable")[:, :neighbors]
    sparse = np.zeros_like(sim)
    np.put_along_axis(sparse, keep, np.take_along_axis(sim, keep, axis=1), axis=1)
    return x @ sparse.T


class BPR(nn.Module):
    def __init__(self, users: int, items: int, dim: int = 32):
        super().__init__()
        self.user = nn.Embedding(users, dim)
        self.item = nn.Embedding(items, dim)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)

    def forward(self, user, item):
        return (self.user(user) * self.item(item)).sum(dim=-1)


def fit_bpr(positive: np.ndarray, seen: np.ndarray, seed: int, epochs: int = 18,
            batch: int = 2048, lr: float = 0.02) -> np.ndarray:
    """BPR: a historical positive should outrank a sampled unobserved item."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    model = BPR(*positive.shape)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    pair_u, pair_i = np.nonzero(positive & (~seen).any(axis=1, keepdims=True))
    # No exposure data here: these are unlabeled samples, not proven dislikes.
    for _ in range(epochs):
        for inds in np.array_split(rng.permutation(len(pair_u)), max(1, (len(pair_u)+batch-1)//batch)):
            if not len(inds):
                continue
            u, i = pair_u[inds], pair_i[inds]
            j = rng.integers(positive.shape[1], size=len(u))
            rejected = seen[u, j]
            while np.any(rejected):
                j[rejected] = rng.integers(positive.shape[1], size=int(rejected.sum()))
                rejected = seen[u, j]
            u, i, j = map(torch.as_tensor, (u, i, j))
            diff = model(u, i) - model(u, j)
            reg = (model.user(u).square().mean() + model.item(i).square().mean()
                   + model.item(j).square().mean())
            loss = -torch.nn.functional.logsigmoid(diff).mean() + 1e-3 * reg
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        return (model.user.weight @ model.item.weight.T).numpy()


def top_k(scores: np.ndarray, excluded: np.ndarray, popularity: np.ndarray,
          k: int = K) -> np.ndarray:
    """Sort by score, descending popularity to break ties, then ascending item ID."""
    eligible = np.flatnonzero(~excluded)
    order = np.lexsort((eligible, -popularity[eligible], -scores[eligible]))
    return eligible[order[:k]]


def metrics(ranked: np.ndarray, targets: set[int], total_relevant: int, k: int = K):
    """Use *all* test positives in the primary ideal, even unavailable positives."""
    if total_relevant < len(targets) or total_relevant < 1 or k < 1:
        raise ValueError("Denominador ou K inválido.")
    weights = 1 / np.log2(np.arange(2, k + 2))
    hits = np.isin(ranked[:k], list(targets))
    dcg = float(np.sum(weights[:len(hits)] * hits))
    return float(hits.sum() / total_relevant), dcg / float(weights[:min(k, total_relevant)].sum())


def assess(test, user_index, item_index, seen, positive, pop, knn, bpr_models, k=K):
    test_users = {int(u) for u in test[:, 0]}
    relevant: dict[int, set[int]] = defaultdict(set)
    for u, i, rating, _ in test:
        if rating >= POSITIVE:
            relevant[int(u)].add(int(i))

    empty = np.zeros(len(pop), dtype=bool)
    cohorts = {}
    for name, want_warm in (("warm", True), ("cold", False)):
        members = sorted(u for u in test_users if (u in user_index) == want_warm)
        stats = dict(test_users=len(members), users_with_positive=0, users_with_rankable_positive=0,
                     test_positives=0, test_positives_rankable=0, positives_outside_catalog=0,
                     positives_seen_in_train=0, popularity_fallback_users=0)
        samples = {m: {"all_positive": [], "rankable_only": []} for m in MODEL_NAMES[:2]}
        samples.update({f"pytorch_bpr_{seed}": {"all_positive": [], "rankable_only": []}
                        for seed in bpr_models})
        for u in members:
            target_ids = relevant.get(u, set())
            if not target_ids:
                continue
            row = user_index.get(u)
            exclude = seen[row] if row is not None else empty
            no_profile = row is None or not positive[row].any()
            in_catalog = {item_index[i] for i in target_ids if i in item_index}
            attainable = {i for i in in_catalog if not exclude[i]}
            stats["users_with_positive"] += 1
            stats["users_with_rankable_positive"] += bool(attainable)
            stats["test_positives"] += len(target_ids)
            stats["test_positives_rankable"] += len(attainable)
            stats["positives_outside_catalog"] += len(target_ids) - len(in_catalog)
            stats["positives_seen_in_train"] += len(in_catalog) - len(attainable)
            stats["popularity_fallback_users"] += no_profile
            all_scores = dict(popularity=pop, item_knn=pop if no_profile else knn[row])
            all_scores.update({f"pytorch_bpr_{s}": pop if no_profile else scores[row]
                               for s, scores in bpr_models.items()})
            for key, scores in all_scores.items():
                ranked = top_k(scores, exclude, pop, k)
                samples[key]["all_positive"].append(metrics(ranked, attainable, len(target_ids), k))
                if attainable:
                    samples[key]["rankable_only"].append(metrics(ranked, attainable, len(attainable), k))

        def summarize(scores):
            return {scope: dict(zip(("recall", "ndcg"), map(float, np.mean(values, axis=0))))
                    if values else None for scope, values in scores.items()}

        detail = {key: summarize(vals) for key, vals in samples.items()}
        result = {key: detail[key] for key in MODEL_NAMES[:2]}
        runs = {str(s): detail[f"pytorch_bpr_{s}"] for s in bpr_models}
        result["pytorch_bpr"] = {scope: (
            {key: float(np.mean([d[scope][key] for d in runs.values()]))
             for key in ("recall", "ndcg")}
            if runs and all(d[scope] is not None for d in runs.values()) else None)
            for scope in ("all_positive", "rankable_only")}
        stats["target_coverage"] = (stats["test_positives_rankable"] / stats["test_positives"]
                                    if stats["test_positives"] else None)
        cohorts[name] = {"counts": stats, "metrics": result, "pytorch_runs": runs}
    return cohorts


def run(path: Path, seeds=SEEDS, epochs=18):
    rows = load_ratings(path)
    train, test, cutoff = time_split(rows)
    user_idx, item_idx, seen, pos = make_train(train)
    pop = pos.sum(axis=0)
    knn = item_knn(pos)
    embeddings = {s: fit_bpr(pos, seen, seed=s, epochs=epochs) for s in seeds}
    return {
        "setup": {"source": URL, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                  "platform": platform.machine(), "cutoff_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
                  "cutoff_unix": cutoff, "train_rows": len(train), "test_rows": len(test),
                  "train_users": len(user_idx), "train_catalog": len(item_idx),
                  "train_positives": int(pos.sum()), "k": K, "knn_neighbors": 40,
                  "rating_positive_threshold": POSITIVE, "bpr_seeds": list(seeds), "bpr_epochs": epochs,
                  "bpr_dimensions": 32, "bpr_batch": 2048, "bpr_lr": 0.02},
        "cohorts": assess(test, user_idx, item_idx, seen, pos, pop, knn, embeddings)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, required=True, help="Caminho local de ml-100k.zip")
    p.add_argument("--download", action="store_true", help="Baixa o ZIP oficial caso não exista")
    p.add_argument("--out", type=Path, help="Grava o resultado agregado em JSON")
    a = p.parse_args()
    if not a.zip.exists() and a.download:
        download(a.zip)
    output = json.dumps(run(a.zip), ensure_ascii=False, indent=2)
    if a.out:
        a.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
