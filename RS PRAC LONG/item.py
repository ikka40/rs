"""Item-based collaborative filtering and comparison with user-based CF."""

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import numpy as np
import pandas as pd

def centered(ratings):
    seen = ratings > 0
    means = ratings.sum(1, keepdims=True) / seen.sum(1, keepdims=True)
    return means, np.where(seen, ratings - means, 0.0)

def neighbor_weights(vectors, seen, k=40):
    similarities = cosine_similarity(vectors)
    similarities[(seen @ seen.T) < 3] = 0
    np.fill_diagonal(similarities, 0)
    np.maximum(similarities, 0, out=similarities)
    k = min(k, len(vectors))
    best = np.argpartition(similarities, -k, axis=1)[:, -k:]
    weights = np.zeros_like(similarities)
    np.put_along_axis(weights, best, np.take_along_axis(similarities, best, axis=1), axis=1)
    return weights

def user_cf(train):
    mean, residual = centered(train)
    seen = (train > 0).astype(float)
    weights = neighbor_weights(residual, seen)
    support = weights @ seen
    return mean + (weights @ residual) / np.where(support > 0, support, 1)

def item_cf(train):
    mean, residual = centered(train)
    seen = (train > 0).astype(float)
    weights = neighbor_weights(residual.T, seen.T)
    support = seen @ weights.T
    return mean + (residual @ weights.T) / np.where(support > 0, support, 1)

def evaluate(name, scores, test):
    observed = test > 0
    error = np.clip(scores[observed], 0.5, 5) - test[observed]
    rmse, mae = np.sqrt(np.mean(error**2)), np.mean(np.abs(error))
    print(f"{name:18s} RMSE {rmse:.4f} | MAE {mae:.4f}")
    return np.array([rmse, mae])

def top_items(scores, seen, n=10):
    unseen = np.flatnonzero(~seen)
    return unseen[np.argsort(-scores[unseen], kind="stable")[:n]]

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

scores = item_cf(train)
user_error = evaluate("User-based CF", user_cf(train), test)
item_error = evaluate("Item-based CF", scores, test)
rmse, mae = user_error - item_error
print(f"Item-based error reduction: RMSE {rmse:+.4f} | MAE {mae:+.4f}")
show_top(scores, train, movies, users)
