"""Train LightGCN on MovieLens and compare it with movie popularity."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

def ranking(name, predictions, train, test, group):
    rows = np.flatnonzero(group & (test >= 4).any(axis=1))
    if rows.size:
        order = np.argsort(-np.where(train[rows] > 0, -np.inf, predictions[rows]), axis=1, kind="stable")
        hits = np.take_along_axis(test[rows] >= 4, order[:, :10], axis=1)
        discount = 1 / np.log2(np.arange(2, hits.shape[1] + 2))
        count = (test[rows] >= 4).sum(1)
        ideal = discount.cumsum()[np.minimum(count, 10) - 1]
        print(f"{name}: Recall@10 {(hits.sum(1) / count).mean():.4f} | "
              f"NDCG@10 {((hits @ discount) / ideal).mean():.4f} | Users {len(rows)}")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path)
parser.add_argument("--items", type=int, default=800)
parser.add_argument("--epochs", type=int, default=12)
args = parser.parse_args()
here = Path(__file__).resolve().parent
defaults = [here, here / "ml-latest-small", Path.cwd(), Path("ml-latest-small")]
folder = args.data or next((p for p in defaults if (p / "ratings.csv").exists()), here)
ratings = pd.read_csv(folder.expanduser() / "ratings.csv").sort_values(["timestamp", "movieId"])
ratings = ratings.drop_duplicates(["userId", "movieId"], keep="last")
movies = pd.read_csv(folder.expanduser() / "movies.csv").set_index("movieId")
groups = ratings.groupby("userId")
held = groups.cumcount(ascending=False) < groups.rating.transform("size") // 5
items = ratings[~held].groupby("movieId").size().nlargest(args.items).index
users = sorted(ratings.loc[~held & ratings.movieId.isin(items), "userId"].unique())
train, test = [ratings[mask].pivot(index="userId", columns="movieId", values="rating")
               .reindex(index=users, columns=items).fillna(0).to_numpy() for mask in (~held, held)]
torch.manual_seed(42)
torch.set_num_threads(2)
rng = np.random.default_rng(42)
user, movie = np.where(train >= 4)
ud, md = (np.bincount(axis, minlength=size) for axis, size in zip((user, movie), train.shape))
eligible = np.flatnonzero((train == 0).any(axis=1)[user])
if not eligible.size:
    raise SystemExit("Need positive edges and unrated movies.")
graph = torch.sparse_coo_tensor(np.vstack([user, movie]), 1 / np.sqrt(ud[user] * md[movie]),
                                train.shape, dtype=torch.float32, check_invariants=True).coalesce()
reverse = graph.transpose(0, 1).coalesce()
user_model, movie_model = [torch.nn.Embedding(size, 32) for size in train.shape]
for weight in (user_model.weight, movie_model.weight):
    torch.nn.init.normal_(weight, std=0.1)
optimizer = torch.optim.Adam([user_model.weight, movie_model.weight], lr=0.015)
def vectors():
    u0, m0 = user_model.weight, movie_model.weight
    u1, m1 = graph @ m0, reverse @ u0
    return (u0 + u1 + graph @ m1) / 3, (m0 + m1 + reverse @ u1) / 3
for _ in range(args.epochs * 6):
    selected = rng.choice(eligible, size=2048)
    u, p = user[selected], movie[selected]
    n = rng.integers(train.shape[1], size=len(selected))
    while (rated := train[u, n] > 0).any():
        n[rated] = rng.integers(train.shape[1], size=rated.sum())
    uv, mv = vectors()
    margin = (uv[u] * (mv[p] - mv[n])).sum(1)
    loss = torch.nn.functional.softplus(-margin).mean()
    loss += 0.0001 * (user_model.weight.square().mean() + movie_model.weight.square().mean())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
uv, mv = vectors()
scores = (uv @ mv.T).detach().numpy()
median = np.median(ud)
print(f"Positive edges: {ud.sum()} | Maximum movie degree: {md.max()}")
ranking("LightGCN", scores, train, test, True)
ranking("Popularity", np.broadcast_to(md, train.shape), train, test, True)
ranking(f"LightGCN degree up to {median:g}", scores, train, test, ud <= median)
ranking(f"LightGCN degree over {median:g}", scores, train, test, ud > median)
print(f"Top suggestions for user {users[0]}:")
unseen = np.flatnonzero(train[0] == 0)
for item in unseen[np.argsort(-scores[0, unseen], kind="stable")[:5]]:
    print(f"  {movies.loc[items[item], 'title']}  ({scores[0, item]:.3f})")
