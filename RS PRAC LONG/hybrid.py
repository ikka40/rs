"""Blend collaborative and content scores and compare both components."""

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import numpy as np
import pandas as pd

def component_scores(train, movies):
    seen = (train > 0).astype(float)
    mean = train.sum(1, keepdims=True) / seen.sum(1, keepdims=True)
    residual = (train - mean) * seen
    cf = cosine_similarity(residual.T)
    valid = (seen.T @ seen >= 3) & ~np.eye(len(cf), dtype=bool)
    cf = np.where(valid, np.maximum(cf, 0), 0)
    k = min(40, len(cf))
    nearest = np.argpartition(cf, -k, axis=1)[:, -k:]
    weights = np.zeros_like(cf)
    rows = np.arange(len(cf))[:, None]
    weights[rows, nearest] = cf[rows, nearest]
    genres = movies.genres.fillna("").str.get_dummies(sep="|").drop(columns="(no genres listed)", errors="ignore")
    genre_weights = cosine_similarity(genres) * ~np.eye(len(genres), dtype=bool)
    def predict(similarity):
        support = seen @ similarity
        return mean + (residual @ similarity) / np.where(support > 0, support, 1)
    return predict(weights.T), predict(genre_weights)

def evaluate(name, scores, test):
    observed = test > 0
    error = np.clip(scores[observed], 0.5, 5) - test[observed]
    rmse, mae = np.sqrt(np.mean(error**2)), np.mean(np.abs(error))
    print(f"{name:18s} RMSE {rmse:.4f} | MAE {mae:.4f}")
    return rmse

def top_items(scores, seen, n=10):
    unseen = np.flatnonzero(~seen)
    return unseen[np.argsort(-scores[unseen], kind="stable")[:n]]

def ranking(name, scores, train, test):
    results = []
    for user in np.flatnonzero((test >= 4).any(axis=1)):
        relevant = test[user] >= 4
        hits = relevant[top_items(scores[user], train[user] > 0)]
        discount = 1 / np.log2(np.arange(2, len(hits) + 2))
        results.append((hits.sum() / relevant.sum(), hits @ discount / discount[:relevant.sum()].sum()))
    if results:
        recall, ndcg = np.mean(results, axis=0)
        print(f"{name}: Recall@10 {recall:.4f} | NDCG@10 {ndcg:.4f} | Users {len(results)}")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path)
parser.add_argument("--items", type=int, default=800)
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
movies = movies.reindex(items)
print(f"Users: {len(users)} | Movies: {len(items)} | Training ratings: {np.count_nonzero(train)}")
print(f"Evaluated ratings: {np.count_nonzero(test)} of {held.sum()} held out")

cf, content = component_scores(train, movies)
hybrid = 0.65 * cf + 0.35 * content
models = {"Item-based CF": cf, "Genre cosine": content, "Hybrid": hybrid}
cf_rmse, genre_rmse, hybrid_rmse = [evaluate(name, scores, test) for name, scores in models.items()]
for label, baseline in (("CF", cf_rmse), ("content", genre_rmse)):
    print(f"Hybrid RMSE reduction vs {label}: {baseline - hybrid_rmse:+.4f}")
for name, scores in models.items():
    ranking(name, scores, train, test)
print(f"Top suggestions for user {users[0]}:")
for item in top_items(hybrid[0], train[0] > 0, 5):
    print(f"  {movies.iloc[item].title}  ({hybrid[0, item]:.3f})")
