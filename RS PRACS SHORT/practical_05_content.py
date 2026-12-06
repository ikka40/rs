"""Genre-based recommendation using cosine similarity."""

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import numpy as np
import pandas as pd

def centered(ratings):
    seen = ratings > 0
    means = ratings.sum(1, keepdims=True) / seen.sum(1, keepdims=True)
    return means, np.where(seen, ratings - means, 0.0)

def content_scores(train, movies):
    genres = movies.genres.fillna("").str.get_dummies(sep="|")
    genres = genres.drop(columns="(no genres listed)", errors="ignore")
    if genres.shape[1] == 0:
        raise SystemExit("Content-based filtering needs genre labels in movies.csv.")
    similarity = cosine_similarity(genres.to_numpy())
    np.fill_diagonal(similarity, 0)
    mean, residual = centered(train)
    support = (train > 0).astype(float) @ similarity
    return mean + (residual @ similarity) / np.where(support > 0, support, 1)

def evaluate(name, scores, test):
    observed = test > 0
    error = np.clip(scores[observed], 0.5, 5) - test[observed]
    rmse, mae = np.sqrt(np.mean(error**2)), np.mean(np.abs(error))
    print(f"{name:18s} RMSE {rmse:.4f} | MAE {mae:.4f}")
    return np.array([rmse, mae])

def top_items(scores, seen, n=10):
    unseen = np.flatnonzero(~seen)
    return unseen[np.argsort(-scores[unseen], kind="stable")[:n]]

def ranking(name, scores, train, test, users=None):
    results = []
    for user in range(len(train)) if users is None else users:
        relevant = test[user] >= 4
        if relevant.any():
            hits = relevant[top_items(scores[user], train[user] > 0)]
            discount = 1 / np.log2(np.arange(2, len(hits) + 2))
            results.append((hits.sum() / relevant.sum(), hits @ discount / discount[:relevant.sum()].sum()))
    if results:
        recall, ndcg = np.mean(results, axis=0)
        print(f"{name}: Recall@10 {recall:.4f} | NDCG@10 {ndcg:.4f} | Users {len(results)}")

def show_top(scores, train, movies, users):
    print(f"Top suggestions for user {users[0]}:")
    for item in top_items(scores[0], train[0] > 0, 5):
        print(f"  {movies.iloc[item].title}  ({scores[0, item]:.3f})")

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

scores = content_scores(train, movies)
evaluate("Genre cosine", scores, test)
ranking("Genre cosine", scores, train, test)
show_top(scores, train, movies, users)
