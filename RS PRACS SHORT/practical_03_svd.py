"""Predict missing ratings by reconstructing a truncated SVD."""

from pathlib import Path
from sklearn.utils.extmath import randomized_svd
import argparse
import numpy as np
import pandas as pd

def centered(ratings):
    seen = ratings > 0
    means = ratings.sum(1, keepdims=True) / seen.sum(1, keepdims=True)
    return means, np.where(seen, ratings - means, 0.0)

def evaluate(name, scores, test):
    observed = test > 0
    error = np.clip(scores[observed], 0.5, 5) - test[observed]
    rmse, mae = np.sqrt(np.mean(error**2)), np.mean(np.abs(error))
    print(f"{name:18s} RMSE {rmse:.4f} | MAE {mae:.4f}")
    return np.array([rmse, mae])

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

mean, residual = centered(train)
# Zero residual at a missing cell is equivalent to filling it with the user's mean.
rank = min(20, min(train.shape) - 1)
left, singular, right = randomized_svd(residual, n_components=rank, random_state=42)
scores = np.clip(mean + (left * singular) @ right, 0.5, 5)
print(f"SVD rank: {rank}")
evaluate("Truncated SVD", scores, test)
print(f"Missing training ratings predicted for user {users[0]}:")
for item in np.flatnonzero(train[0] == 0)[:5]:
    print(f"  {movies.iloc[item].title}: {scores[0, item]:.2f} / 5")
