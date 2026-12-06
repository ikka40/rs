"""Predict the next movie from the last five movies with a simple RNN."""

from numpy.lib.stride_tricks import sliding_window_view
from pathlib import Path
from torch import nn
import argparse
import numpy as np
import pandas as pd
import torch

class NextMovie(nn.Module):
    def __init__(self, items):
        super().__init__()
        self.embedding = nn.Embedding(items, 32)
        self.rnn = nn.RNN(32, 48, batch_first=True)
        self.output = nn.Linear(48, items)

    def forward(self, movies):
        states, _ = self.rnn(self.embedding(movies))
        return self.output(states[:, -1])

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

torch.manual_seed(42)
torch.set_num_threads(2)
last = ratings.groupby("userId", sort=False).tail(1)
train = ratings.drop(last.index)
items = train.groupby("movieId").size().nlargest(args.items).index
movie_codes = items.get_indexer(train.movieId)
popularity = np.bincount(movie_codes[movie_codes >= 0], minlength=len(items))
histories = train.assign(item=movie_codes).query("item >= 0").groupby("userId").item.apply(list)
width = 5
windows = [sliding_window_view(h, width + 1) for h in histories if len(h) > width]
if not windows:
    raise SystemExit("No training sequences contain six in-catalog movies.")
examples = torch.tensor(np.concatenate(windows))
model = NextMovie(len(items))
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
for epoch in range(args.epochs):
    losses = []
    for indices in torch.randperm(len(examples)).split(512):
        batch = examples[indices]
        loss = nn.functional.cross_entropy(model(batch[:, :-1]), batch[:, -1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if epoch in (0, args.epochs - 1):
        print(f"Epoch {epoch + 1}: training loss {np.mean(losses):.4f}")

cases = [(histories[u], items.get_loc(m)) for u, m in zip(last.userId, last.movieId)
         if len(histories.get(u, [])) >= width and m in items]
if not cases:
    raise SystemExit("No eligible held-out next movies.")
model.eval()
with torch.no_grad():
    scores = model(torch.tensor([history[-width:] for history, _ in cases])).numpy()
print(f"Evaluated next movies: {len(cases)} of {len(last)} held out")
for name, predictions in [("RNN", scores), ("Popularity", np.broadcast_to(popularity, scores.shape))]:
    ranks = []
    for prediction, (history, target) in zip(predictions, cases):
        unseen = np.flatnonzero(~np.isin(np.arange(len(items)), history))
        top = unseen[np.argsort(-prediction[unseen], kind="stable")[:10]]
        ranks.extend(1 / (position + 1) for position, item in enumerate(top) if item == target)
    print(f"{name}: Hit@10 {len(ranks) / len(cases):.4f} | MRR@10 {sum(ranks) / len(cases):.4f}")
history, target = cases[0]
unseen = np.flatnonzero(~np.isin(np.arange(len(items)), history))
top = unseen[np.argsort(-scores[0, unseen], kind="stable")[:3]]
print("Predicted:", ", ".join(movies.loc[items[top], "title"]))
print("Actual:", movies.loc[items[target], "title"])
