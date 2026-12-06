"""Masked non-negative matrix factorization for top-N recommendation."""

from collections import Counter
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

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

def nmf(train, rank=8, steps=80):
    rng = np.random.default_rng(42)
    user_factors = rng.uniform(0.1, 1, (train.shape[0], rank))
    movie_factors = rng.uniform(0.1, 1, (rank, train.shape[1]))
    seen = train > 0
    # Update both factors using only observed training ratings in the objective.
    for _ in range(steps):
        fitted = (user_factors @ movie_factors) * seen
        user_factors *= (train @ movie_factors.T) / (fitted @ movie_factors.T + 1e-9)
        fitted = (user_factors @ movie_factors) * seen
        movie_factors *= (user_factors.T @ train) / (user_factors.T @ fitted + 1e-9)
    return user_factors, movie_factors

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

user_factors, movie_factors = nmf(train)
scores = user_factors @ movie_factors
ranking("NMF", scores, train, test)
show_top(scores, train, movies, users)
print("Highest-weight movies and recurring genres for each factor:")
for number, weights in enumerate(movie_factors, 1):
    top = movies.iloc[np.argsort(-weights)[:10]]
    genres = Counter(genre for labels in top.genres.dropna()
                     for genre in labels.split("|") if genre != "(no genres listed)")
    frequent = ", ".join(f"{genre} ({count}/{len(top)})"
                         for genre, count in genres.most_common(2))
    print(f"  Factor {number}: {frequent} | {'; '.join(top.title.head(3))}")
