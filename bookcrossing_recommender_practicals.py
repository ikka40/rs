# BOOK-CROSSING DATASET: 8 RECOMMENDER SYSTEM PRACTICALS
# Keep the three CSV files in the same folder as this script.
# Install: pip install pandas numpy scipy scikit-learn torch

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, NMF

# ---------------- COMMON DATA PREPARATION ----------------
ratings = pd.read_csv("BX-Book-Ratings.csv", sep=";", encoding="latin-1",
                      dtype={"ISBN": str}, on_bad_lines="skip")
books = pd.read_csv("BX-Books.csv", sep=";", encoding="latin-1",
                    dtype={"ISBN": str}, on_bad_lines="skip")

# Ignore 0: Book-Crossing uses it for implicit/unrated interactions.
ratings = ratings[ratings["Book-Rating"] > 0].copy()

# Keep reasonably active users and books, then limit size for fast practicals.
for _ in range(2):
    ratings = ratings[ratings.groupby("User-ID")["ISBN"].transform("size") >= 5]
    ratings = ratings[ratings.groupby("ISBN")["User-ID"].transform("size") >= 5]

top_users = ratings["User-ID"].value_counts().head(400).index
top_books = ratings["ISBN"].value_counts().head(600).index
data = ratings[ratings["User-ID"].isin(top_users) &
               ratings["ISBN"].isin(top_books)].copy()

user_ids = pd.Index(sorted(data["User-ID"].unique()))
item_ids = pd.Index(sorted(data["ISBN"].unique()))
u_map = {x: i for i, x in enumerate(user_ids)}
i_map = {x: i for i, x in enumerate(item_ids)}
data["u"] = data["User-ID"].map(u_map)
data["i"] = data["ISBN"].map(i_map)

train, test = train_test_split(data, test_size=0.2, random_state=42)
R = np.zeros((len(user_ids), len(item_ids)), dtype=np.float32)
R[train["u"].to_numpy(), train["i"].to_numpy()] = train["Book-Rating"].to_numpy()
mean_rating = train["Book-Rating"].mean()

meta = books.drop_duplicates("ISBN").set_index("ISBN").reindex(item_ids)
meta["Book-Title"] = meta["Book-Title"].fillna("Unknown title")

def titles(indices):
    return meta.iloc[np.asarray(indices)]["Book-Title"].tolist()

def evaluate(matrix, label):
    actual = test["Book-Rating"].to_numpy()
    pred = matrix[test["u"].to_numpy(), test["i"].to_numpy()]
    pred = np.clip(pred, 1, 10)
    print(label, "RMSE:", round(mean_squared_error(actual, pred) ** 0.5, 3))

# ---------------- PRACTICAL 1: USER-BASED COLLABORATIVE FILTERING ----------------
U_sim = cosine_similarity(R)
user_scores = (U_sim @ R) / (U_sim @ (R > 0) + 1e-9)

pred = []
for u, i in test[["u", "i"]].itertuples(index=False, name=None):
    neighbours = np.argsort(U_sim[u])[::-1]
    neighbours = neighbours[neighbours != u][:20]
    ok = R[neighbours, i] > 0
    weights = U_sim[u, neighbours[ok]]
    pred.append(np.average(R[neighbours[ok], i], weights=weights)
                if ok.any() and weights.sum() > 0 else mean_rating)

print("\nPRACTICAL 1: User-based CF")
print("RMSE:", round(mean_squared_error(test["Book-Rating"], np.clip(pred, 1, 10)) ** 0.5, 3))
u = 0
user_scores[u, R[u] > 0] = -1
print("Top recommendations:", titles(np.argsort(user_scores[u])[-5:][::-1]))

# ---------------- PRACTICAL 2: ITEM-BASED COLLABORATIVE FILTERING ----------------
I_sim = cosine_similarity(R.T)
item_scores = (R @ I_sim) / ((R > 0) @ I_sim + 1e-9)

pred = []
for u, i in test[["u", "i"]].itertuples(index=False, name=None):
    neighbours = np.argsort(I_sim[i])[::-1]
    neighbours = neighbours[neighbours != i][:20]
    ok = R[u, neighbours] > 0
    weights = I_sim[i, neighbours[ok]]
    pred.append(np.average(R[u, neighbours[ok]], weights=weights)
                if ok.any() and weights.sum() > 0 else mean_rating)

print("\nPRACTICAL 2: Item-based CF")
print("RMSE:", round(mean_squared_error(test["Book-Rating"], np.clip(pred, 1, 10)) ** 0.5, 3))
item_scores[u, R[u] > 0] = -1
print("Top recommendations:", titles(np.argsort(item_scores[u])[-5:][::-1]))

# ---------------- PRACTICAL 3: SVD MATRIX FACTORISATION ----------------
# Subtract each user's training mean before factorising; add it back afterwards.
user_mean = np.divide(R.sum(axis=1), (R > 0).sum(axis=1),
                      out=np.full(len(user_ids), mean_rating),
                      where=(R > 0).sum(axis=1) > 0)
R_centered = np.where(R > 0, R - user_mean[:, None], 0)
svd = TruncatedSVD(n_components=20, random_state=42)
P = svd.fit_transform(R_centered)
svd_pred = P @ svd.components_ + user_mean[:, None]

print("\nPRACTICAL 3: SVD")
evaluate(svd_pred, "SVD")
print("Predicted rating for one user-book pair:", round(float(svd_pred[0, 0]), 2))

# ---------------- PRACTICAL 4: NON-NEGATIVE MATRIX FACTORISATION ----------------
nmf = NMF(n_components=15, init="nndsvda", max_iter=250, random_state=42)
W = nmf.fit_transform(R)
H = nmf.components_
nmf_scores = W @ H

print("\nPRACTICAL 4: NMF")
u = 0
nmf_scores[u, R[u] > 0] = -1
print("Top-N recommendations:", titles(np.argsort(nmf_scores[u])[-5:][::-1]))
print("Books strongly associated with latent factor 1:", titles(np.argsort(H[0])[-5:][::-1]))

# ---------------- PRACTICAL 5: CONTENT-BASED FILTERING ----------------
text = (meta["Book-Title"].astype(str) + " " +
        meta["Book-Author"].fillna("").astype(str) + " " +
        meta["Publisher"].fillna("").astype(str))
tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
book_features = tfidf.fit_transform(text)
content_sim = cosine_similarity(book_features)

seed = 0  # Change this to recommend books similar to another item index.
similar = np.argsort(content_sim[seed])[::-1][1:6]
print("\nPRACTICAL 5: Content-based filtering")
print("Books similar to:", meta.iloc[seed]["Book-Title"])
print("Recommendations:", titles(similar))
print("Cosine similarities:", np.round(content_sim[seed, similar], 3))

# ---------------- PRACTICAL 6: HYBRID RECOMMENDER ----------------
numerator = (content_sim @ R.T).T
denominator = (content_sim @ (R > 0).T).T
content_pred = np.divide(numerator, denominator,
                         out=np.full_like(numerator, mean_rating),
                         where=denominator > 0)
hybrid_pred = 0.6 * svd_pred + 0.4 * content_pred

print("\nPRACTICAL 6: Hybrid recommender")
evaluate(svd_pred, "Collaborative (SVD)")
evaluate(content_pred, "Content-based")
evaluate(hybrid_pred, "Hybrid")

# ---------------- PRACTICAL 7: LSTM NEXT-ITEM PREDICTION ----------------
# IMPORTANT: No timestamps exist in this dataset. This uses file row order only
# as a demonstration, not as a true chronological sequence.
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

X_seq, y_seq = [], []
for _, group in data.sort_index().groupby("u", sort=False):
    seq = group["i"].tolist()
    for j in range(1, len(seq)):
        previous = [x + 1 for x in seq[max(0, j - 5):j]]
        X_seq.append([0] * (5 - len(previous)) + previous)
        y_seq.append(seq[j] + 1)

Xtr, Xte, ytr, yte = train_test_split(
    np.asarray(X_seq), np.asarray(y_seq), test_size=0.2, random_state=42
)
Xtr = torch.tensor(Xtr, dtype=torch.long)
Xte = torch.tensor(Xte, dtype=torch.long)
ytr = torch.tensor(ytr, dtype=torch.long)
yte = torch.tensor(yte, dtype=torch.long)
loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

class LSTMRecommender(nn.Module):
    def __init__(self, n_items):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 1, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, 64, batch_first=True)
        self.fc = nn.Linear(64, n_items + 1)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.fc(out[:, -1, :])

model = LSTMRecommender(len(item_ids))
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(3):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    top5 = model(Xte).topk(5, dim=1).indices
    top5_acc = (top5 == yte[:, None]).any(dim=1).float().mean().item()

print("\nPRACTICAL 7: LSTM")
print("Next-item Top-5 accuracy (CSV row-order demonstration):", round(top5_acc, 3))

# ---------------- PRACTICAL 8: GRAPH-BASED RECOMMENDER (LIGHT GCN) ----------------
import scipy.sparse as sp
import torch.nn.functional as F

edges = train[["u", "i"]].to_numpy()
n_users, n_items = R.shape
n_nodes = n_users + n_items

rows = np.r_[edges[:, 0], n_users + edges[:, 1]]
cols = np.r_[n_users + edges[:, 1], edges[:, 0]]
A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)),
                  shape=(n_nodes, n_nodes)).tocsr()
A = A + sp.eye(n_nodes)
degree = np.asarray(A.sum(axis=1)).ravel()
D = sp.diags(1.0 / np.sqrt(degree))
A_norm = (D @ A @ D).tocoo()

indices = torch.tensor(np.vstack((A_norm.row, A_norm.col)), dtype=torch.long)
values = torch.tensor(A_norm.data, dtype=torch.float32)
A_torch = torch.sparse_coo_tensor(indices, values, A_norm.shape).coalesce()

embedding = nn.Parameter(torch.randn(n_nodes, 32) * 0.1)
optimizer = torch.optim.Adam([embedding], lr=0.01)
pu = torch.tensor(edges[:, 0], dtype=torch.long)
pi = torch.tensor(edges[:, 1], dtype=torch.long)

for epoch in range(10):
    z = torch.sparse.mm(A_torch, embedding)
    negative_i = torch.randint(0, n_items, (len(edges),))
    positive_score = (z[pu] * z[n_users + pi]).sum(dim=1)
    negative_score = (z[pu] * z[n_users + negative_i]).sum(dim=1)
    loss = F.softplus(-positive_score).mean() + F.softplus(negative_score).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    z = torch.sparse.mm(A_torch, embedding).numpy()

test_sample = test.sample(min(1000, len(test)), random_state=42)
known = data.groupby("u")["i"].apply(set).to_dict()
rng = np.random.default_rng(42)
negative_i = []
for user in test_sample["u"]:
    candidates = np.array(list(set(range(n_items)) - known[user]))
    negative_i.append(rng.choice(candidates))
negative_i = np.asarray(negative_i)

positive_score = np.sum(z[test_sample["u"]] *
                         z[n_users + test_sample["i"]], axis=1)
negative_score = np.sum(z[test_sample["u"]] *
                         z[n_users + negative_i], axis=1)
labels = np.r_[np.ones(len(test_sample)), np.zeros(len(test_sample))]
scores = np.r_[positive_score, negative_score]

print("\nPRACTICAL 8: Graph-based GCN recommender")
print("User-item graph nodes:", n_nodes, "| training edges:", len(edges))
print("Test ROC-AUC:", round(roc_auc_score(labels, scores), 3))
