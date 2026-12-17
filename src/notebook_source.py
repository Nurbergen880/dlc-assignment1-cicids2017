# %% [markdown]
# # DLC Assignment 1: Deep learning vs classical models on CIC-IDS2017
# **Team:** *(fill in names / groups)*   |   **Course:** Deep Learning in Cybersecurity, Astana IT University
#
# **Data.** CIC-IDS2017 (Sharafaldin et al., 2018), `GeneratedLabelledFlows` CSV release: 8 files `*.pcap_ISCX.csv`, 85 columns including Flow ID, IP addresses, ports and Timestamp.
# Place the eight `.csv` files in `data/cic/`.
#
# **Task.** Binary detection: **attack = positive class (minority, see A1)**, benign = negative. Per-attack-type results are reported in the error analysis.
#
# **Generative AI disclosure:** code and draft text were produced with an AI assistant (Claude, Anthropic). *Student: describe here what you checked, changed and can explain yourself.*
#
# **Hardware constraint (documented as the brief requires).** Everything runs on one CPU core with about 3 GB of free RAM. The full dataset is used for auditing and for Validation/Test; to keep model fitting feasible, the three largest classes are down-sampled to 25% **in the training set only** (see "Training subset").
# %%
import os, glob, time, random, copy, platform, joblib, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score)
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
os.makedirs("cache", exist_ok=True); os.makedirs("figs", exist_ok=True)
SEED = 42
print(platform.python_version(), "torch", torch.__version__, "sklearn", sklearn.__version__, "| CPU cores:", os.cpu_count())

def cached(name, fn):
    """Fit once and reuse. Delete cache/ to retrain (timings are those of the original fit)."""
    p = f"cache/{name}.joblib"
    if os.path.exists(p): return joblib.load(p)
    out = fn(); joblib.dump(out, p, compress=3); return out
# %% [markdown]
# ## Part A. Data engineering and split audit
# ### A1. Loading and basic facts
# %%
DAY = {"Monday": "Mon", "Tuesday": "Tue", "Wednesday": "Wed", "Thursday-WorkingHours-Morning": "Thu-AM",
       "Thursday-WorkingHours-Afternoon": "Thu-PM", "Friday-WorkingHours-Morning": "Fri-AM",
       "Friday-WorkingHours-Afternoon-PortScan": "Fri-PS", "Friday-WorkingHours-Afternoon-DDos": "Fri-DDoS"}
META = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]

def read_day(path):
    day = [v for k, v in DAY.items() if os.path.basename(path).startswith(k)][0]
    chunks = []
    for c in pd.read_csv(path, encoding="latin-1", skipinitialspace=True, chunksize=100000, low_memory=False):
        c.columns = c.columns.str.strip()
        c = c.dropna(subset=["Label"])                                  # the Thursday-morning file ends with empty rows
        if not len(c): continue
        num = [k for k in c.columns if k not in META + ["Label"]]
        c[num] = c[num].apply(pd.to_numeric, errors="coerce").astype("float32")
        c["sid"] = pd.util.hash_pandas_object(day + "|" + c["Flow ID"].astype(str), index=False).to_numpy()
        # Timestamp is day/month/year on a 12-hour clock without AM/PM; capture ran about 08:00-17:00
        hm = c["Timestamp"].str.extract(r" (\d+):(\d+)").astype(int)
        c["minute"] = ((hm[0] + np.where(hm[0] < 8, 12, 0)) * 60 + hm[1]).astype("int16")
        c["Label"] = c["Label"].str.replace(r"[^A-Za-z0-9 \-]+", "-", regex=True).str.replace(" - ", "-", regex=False).astype("category")
        chunks.append(c.drop(columns=META))
    d = pd.concat(chunks, ignore_index=True); d["Label"] = d["Label"].astype(str).astype("category"); d["file"] = day
    return d

def load_all():
    parts = [read_day(p) for p in sorted(glob.glob("data/cic/*.csv"))]
    d = pd.concat(parts, ignore_index=True); del parts
    d["Label"] = d["Label"].astype(str).astype("category"); d["file"] = d["file"].astype("category")
    return d

df = cached("raw_table", load_all)
df["Label"] = df.Label.astype(str); df["file"] = df.file.astype(str)
FEAT_ALL = [c for c in df.columns if c not in ("Label", "file", "sid", "minute")]
print("shape:", df.shape, "| features:", len(FEAT_ALL), "| memory: %.0f MB" % (df.memory_usage().sum() / 1e6))
print(df.groupby("file", sort=False).size().rename("flows").to_frame().T.to_string())
cls = df.Label.value_counts(); print(pd.DataFrame({"flows": cls, "share %": (cls / len(df) * 100).round(3)}).to_string())
print(pd.crosstab(df.Label, df.file).loc[cls.index].to_string())
# %% [markdown]
# ### A2. Quality audit
# %%
n_nan = int(sum(df[c].isna().sum() for c in FEAT_ALL)); n_inf = int(sum(np.isinf(df[c].to_numpy()).sum() for c in FEAT_ALL))
print("NaN:", n_nan, "| +/-Inf:", n_inf)
print("columns with NaN/Inf:", {c: int((~np.isfinite(df[c].to_numpy())).sum()) for c in FEAT_ALL if not np.isfinite(df[c].to_numpy()).all()})
neg = pd.Series({c: int((df[c] < 0).sum()) for c in FEAT_ALL}); print("negative values:"); print(neg[neg > 0].to_string())
const = [c for c in FEAT_ALL if df[c].nunique() <= 1]
near = [c for c in FEAT_ALL if c not in const and df[c].value_counts(normalize=True).iloc[0] >= .999]
print("constant columns (", len(const), "):", const); print("near-constant (mode >= 99.9%):", near)
groups = {}
for c in FEAT_ALL: groups.setdefault(pd.util.hash_array(df[c].to_numpy()).sum(), []).append(c)
ident = [v for v in groups.values() if len(v) > 1]; print("identical columns:", ident)
def row_hash(cols):
    h = np.zeros(len(df), dtype=np.uint64)
    for c in cols: h = h * np.uint64(1099511628211) ^ pd.util.hash_array(df[c].to_numpy())
    return h
hf = row_hash(FEAT_ALL); hl = hf * np.uint64(1099511628211) ^ pd.util.hash_array(df.Label.to_numpy(dtype=object))
dupf = pd.Series(hf).duplicated().to_numpy(); dup = pd.Series(hl).duplicated().to_numpy()
same_file = pd.DataFrame({"h": hl, "f": df.file.to_numpy()}).duplicated().to_numpy()
print("exact duplicate flows (features + label):", int(dup.sum()), "| by class:", df.Label[dup].value_counts().to_dict())
print("  repeated inside one file:", int(same_file.sum()), "| additional repeats across files:", int(dup.sum() - same_file.sum()))
print("same features but different label (conflicting):", int(dupf.sum() - dup.sum()))
# %% [markdown]
# **Reading.** NaN/Inf come from the rate columns (zero-duration flows) and are turned into missing values, imputed with the Train median. Duplicate flows (identical features and label) are removed before splitting, keeping the first copy, so the same vector cannot sit in both Train and Test.
# Negative values such as `Init_Win_bytes = -1` are CICFlowMeter conventions or artefacts and are kept.
# ### A3. Identifier / leakage audit
# **Dropped as identifiers (not loaded into the feature table):** Flow ID, Source IP, Destination IP, Source Port, Destination Port, Timestamp.
# In this testbed the attackers and victims have fixed IP addresses and attacks run in fixed time windows, so these columns would give the answer away. Destination Port is dropped because many attacks target a single service.
# Flow ID and Timestamp are used **only** as split keys (`group` = day:minute and `session`, built from day + Flow ID + time) and never reach a model. `Protocol` is kept.
# %%
import gc
del groups, hf, hl, dupf, same_file; df = df[~dup].reset_index(drop=True); gc.collect(); del dup; gc.collect(); print("after de-duplication:", df.shape)
DROP_IDENT = {c: "identical to another kept column" for grp in ident for c in grp[1:]}
DROP_CONST = {c: "constant (zero variance)" for c in const}
DROPPED = {**DROP_CONST, **{k: v for k, v in DROP_IDENT.items() if k not in DROP_CONST}}
FEATURES = [c for c in FEAT_ALL if c not in DROPPED]
for k, v in DROPPED.items(): print("DROP", k, "->", v)
print("KEEP", len(FEATURES), "features")
# %% [markdown]
# **Leakage vector 1: capture-session fingerprint.** If *benign* flows from different days can be told apart, the features encode capture conditions and not only behaviour.
# Test: benign-only classifier, Monday vs. other days, trained on 30k flows per side (ROC AUC on held-out flows; 0.5 = no fingerprint).
# %%
ben = df[df.Label == "BENIGN"]
a = ben[ben.file == "Mon"].sample(40000, random_state=SEED); b = ben[ben.file != "Mon"].sample(40000, random_state=SEED)
fp = pd.concat([a, b]); yfp = (fp.file != "Mon").astype(int).to_numpy(); idx = np.random.RandomState(SEED).permutation(len(fp)); cut = 60000
m = HistGradientBoostingClassifier(max_iter=100, random_state=SEED).fit(fp[FEATURES].iloc[idx[:cut]], yfp[idx[:cut]])
print("Monday-benign vs other-day-benign ROC AUC: %.3f" % roc_auc_score(yfp[idx[cut:]], m.predict_proba(fp[FEATURES].iloc[idx[cut:]])[:, 1]))
del ben, a, b, fp, m; gc.collect()
# %% [markdown]
# **Leakage vector 2: single features that almost solve the task** (ROC AUC on the whole table, before splitting; this is only a screening step and no threshold or parameter is derived from it).
# %%
yall = (df.Label != "BENIGN").astype(int).to_numpy()
sc = pd.Series({c: roc_auc_score(yall, np.nan_to_num(df[c].to_numpy(dtype="float64"), nan=0, posinf=1e12)) for c in FEATURES}); st = (sc - .5).abs() + .5
print(pd.DataFrame({"auc": sc, "strength": st}).sort_values("strength", ascending=False).head(8).round(3).to_string())
# %% [markdown]
# ### A4. Leak-free split
# The **group key** is `day:minute` taken from Timestamp: all flows that started in the same minute go to the same split. Whole minutes are assigned with `StratifiedGroupKFold(20 folds)`: 14 Train, 3 Validation, 3 Test.
# A **session** is a chain of flows with the same day and Flow ID with no gap longer than one minute (a later reuse of the same ports is a new connection). A session that has flows in Train is deleted from Validation and Test; one with flows in Validation is deleted from Test.
# (Treating every repeat of a Flow ID during a whole day as one session was tried first: attack tools reuse ports, and all DoS flows disappeared from Validation and Test.)
# %%
df["group"] = (df.file + ":" + df.minute.astype(str)).astype("category")
ylab = df.Label.astype("category").cat.codes.to_numpy()
fold = np.full(len(df), -1, dtype=np.int8)
for k, (_, te_idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=SEED).split(np.zeros(len(df)), ylab, df.group.cat.codes.to_numpy())): fold[te_idx] = k
split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
o = np.lexsort((df.minute.to_numpy(), df.sid.to_numpy()))
s_, m_ = df.sid.to_numpy()[o], df.minute.to_numpy()[o].astype(int)
sid = np.empty(len(df), np.int32); sid[o] = np.cumsum(np.r_[True, (s_[1:] != s_[:-1]) | (np.diff(m_) > 1)])
df["session"] = sid; del o, s_, m_
leak_va = (split == "val") & np.isin(sid, sid[split == "train"])
leak_te = (split == "test") & np.isin(sid, sid[(split == "train") | (split == "val")])
print("flows removed because their session is already in an earlier split: val", int(leak_va.sum()), "| test", int(leak_te.sum()))
print("removed by class:", pd.Series(df.Label.to_numpy()[leak_va | leak_te]).value_counts().to_dict())
keep = ~(leak_va | leak_te); df = df[keep].reset_index(drop=True); df["split"] = split[keep]
del keep, leak_va, leak_te, fold, sid; gc.collect()
for key in ["group", "session"]:
    G = {s: set(df[key][df.split == s]) for s in ["train", "val", "test"]}
    assert not (G["train"] & G["val"]) and not (G["train"] & G["test"]) and not (G["val"] & G["test"])
    print(key, "keys per split:", {s: len(v) for s, v in G.items()}, "| overlap: 0 (asserted)")
del G
print(df.split.value_counts(normalize=True).round(3).to_dict())
tab = pd.crosstab(df.Label, df.split)[["train", "val", "test"]]; tab["train %"] = (tab.train / tab.sum(1) * 100).round(1)
print(tab.loc[cls.index].to_string())
print("attack share per split:", {s: round(float((df.Label[df.split == s] != "BENIGN").mean()), 4) for s in ["train", "val", "test"]})
htr = row_hash(FEATURES)
print("test rows whose feature vector also occurs in Train:", int(np.isin(htr[df.split.to_numpy() == "test"], htr[df.split.to_numpy() == "train"]).sum()))
del htr; gc.collect()
# %% [markdown]
# **Reading.** Minute groups and sessions do not cross splits. All Web SQL-injection flows fall into Validation/Test, so this class is never seen in training. The session rule shrinks Validation and Test, more for some classes than for others (table above), so the shares are not exactly 70/15/15.
# Neighbouring minutes can still belong to the same attack burst, so Test is easier than a truly new campaign; this is why two stress tests with **whole held-out days/families** follow in Part D.
# ### A5. Training subset and preprocessing (fitted on Train only)
# %%
big = ["BENIGN", "DoS Hulk", "DDoS"]
def subset_mask(labels, frac=.25):
    """Keep every flow of the small classes and a random 25% of BENIGN / DoS Hulk / DDoS (fixed seed)."""
    return ~np.isin(labels, big) | (np.random.RandomState(SEED).rand(len(labels)) < frac)

tr = df[df.split == "train"]; tr = tr[subset_mask(tr.Label.to_numpy())]; va = df[df.split == "val"]; te = df[df.split == "test"]
print("Train rows:", (df.split == "train").sum(), "-> fit subset:", len(tr), "| attack share in fit subset: %.3f" % (tr.Label != "BENIGN").mean())

def feat(d):
    M = d[FEATURES].to_numpy(dtype="float64"); M[~np.isfinite(M)] = np.nan
    return np.sign(M) * np.log1p(np.abs(M))                 # signed log: no fitted parameters

def fit_prep(train):
    imp = SimpleImputer(strategy="median").fit(feat(train)); sc = StandardScaler().fit(imp.transform(feat(train)))
    return lambda d: sc.transform(imp.transform(feat(d))).astype(np.float32)

prep = fit_prep(tr)
Xtr, Xva, Xte = prep(tr), prep(va), prep(te)
ytr, yva, yte = [(d.Label != "BENIGN").astype(int).to_numpy() for d in (tr, va, te)]
print(Xtr.shape, Xva.shape, Xte.shape)
# compact copy of all flows (signed-log, float32) for the stress tests; raw feature columns of `df` are then released
meta = df[["Label", "file", "split"]].copy(); meta["Label"] = meta.Label.astype(str); meta["file"] = meta.file.astype(str)
del va; gc.collect()
FR = np.empty((len(df), len(FEATURES)), dtype=np.float32)
for j, c in enumerate(FEATURES):                                        # column by column to stay within memory
    v = df.pop(c).to_numpy(dtype="float64"); v[~np.isfinite(v)] = np.nan; FR[:, j] = np.sign(v) * np.log1p(np.abs(v))
del df, v; gc.collect(); print("feature matrix for stress tests:", FR.shape, FR.dtype)
# %% [markdown]
# ## Metrics and operating threshold (identical rule for every model)
# Positive class = attack. Threshold = the value that gives the **highest Validation recall with Validation FPR ≤ 1%** (a 5% budget would mean about 12,700 false alarms on this Test set); it is then locked for Test and for the stress tests.
# %%
def pick_threshold(y, p, max_fpr=.01):
    neg = np.sort(p[y == 0]); k = int(np.floor(max_fpr * len(neg)))
    return float(np.nextafter(neg[len(neg) - k - 1], np.inf))

def metrics(y, p, t):
    yh = (p >= t).astype(int); has_b, has_a = bool((y == 0).any()), bool((y == 1).any())
    return {"PR-AUC": average_precision_score(y, p) if has_a and has_b else np.nan,
            "Precision": precision_score(y, yh, zero_division=0), "Recall": recall_score(y, yh) if has_a else np.nan,
            "Macro F1": f1_score(y, yh, average="macro"), "Weighted F1": f1_score(y, yh, average="weighted"),
            "FPR": float(yh[y == 0].mean()) if has_b else np.nan}

def proba(m, X): return m.predict_proba(X)[:, 1]
# %% [markdown]
# ## Part B. Classical baselines (validation-tuned)
# Selection metric: Validation PR-AUC (attack). Random Forest and HistGradientBoosting use `class_weight='balanced'`, Logistic Regression too.
# %%
def tune(name, make, grid, Xa=None, ya=None, Xv=None, yv=None):
    Xa, ya, Xv, yv = (Xtr if Xa is None else Xa), (ytr if ya is None else ya), (Xva if Xv is None else Xv), (yva if yv is None else yv)
    rows = []
    for i, g in enumerate(grid):
        def run(g=g):
            m = make(**g); t = time.perf_counter(); m.fit(Xa, ya); dt = time.perf_counter() - t
            return m, float(average_precision_score(yv, proba(m, Xv))), dt
        m, s, dt = cached(f"{name}_cfg{i}", run); rows.append((i, g, s, dt, m))
    best = max(rows, key=lambda r: r[2])
    print(name); print(pd.DataFrame([{**{k: str(v) for k, v in r[1].items()}, "val_PR_AUC": r[2], "train_s": r[3]} for r in rows]).round(4).to_string(index=False)); print("best:", best[1])
    return best[4], best[1], best[3]

make_lr = lambda **g: LogisticRegression(class_weight="balanced", max_iter=300, **g)
make_rf = lambda seed=SEED, **g: RandomForestClassifier(n_estimators=60, max_samples=.3, class_weight="balanced_subsample", random_state=seed, n_jobs=1, **g)
make_hgb = lambda seed=SEED, **g: HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, max_iter=150, early_stopping=False, **g)
lr_m, lr_p, lr_s = tune("LogReg", make_lr, [{"C": c} for c in [.01, .1, 1]])
# %%
rf_m, rf_p, rf_s = tune("RandomForest", make_rf, [{"max_depth": d, "min_samples_leaf": l} for d in [14, 24] for l in [2, 10]])
# %%
hg_m, hg_p, hg_s = tune("HistGB", make_hgb, [{"learning_rate": r, "min_samples_leaf": l} for r in [.05, .15] for l in [20, 200]])
# %% [markdown]
# ## Part C. PyTorch MLP
# Architecture: `Linear(d→128)` → 2 **residual blocks** (BatchNorm1d → GELU → Dropout(0.2) → Linear) → BatchNorm → GELU → `Linear(128→1)`.
# *Justification:* flow features after signed-log scaling still have strongly correlated groups (packet counts, IATs, lengths); the identity path lets each block learn a correction to the previous representation, which keeps optimisation stable with BatchNorm and Dropout.
# Loss: `BCEWithLogitsLoss(pos_weight = n_benign / n_attack)` or focal loss (γ=2). Optimiser AdamW + cosine annealing. Early stopping on Validation PR-AUC (patience 5) with restoration of the best checkpoint.
# %%
class Block(nn.Module):
    def __init__(self, w, p):
        super().__init__(); self.f = nn.Sequential(nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(p), nn.Linear(w, w))
    def forward(self, x): return x + self.f(x)

class MLP(nn.Module):
    def __init__(self, d, w=128, p=.2):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, w), Block(w, p), Block(w, p), nn.BatchNorm1d(w), nn.GELU(), nn.Linear(w, 1))
    def forward(self, x): return self.net(x).squeeze(1)

def predict(model, X, bs=65536):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out).astype(float)

def train_mlp(Xa, ya, Xv, yv, seed=SEED, lr=1e-3, wd=1e-4, loss="weighted_bce", epochs=25, patience=5, bs=2048):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = MLP(Xa.shape[1]); Xt, yt = torch.from_numpy(Xa), torch.from_numpy(ya.astype(np.float32))
    pw = torch.tensor(float((ya == 0).sum() / (ya == 1).sum())); bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    if loss == "weighted_bce": crit = bce
    else:
        def crit(z, y):
            raw = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
            w = torch.where(y == 1, pw, torch.ones_like(y)); return (w * (1 - torch.exp(-raw)) ** 2 * raw).mean()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist, best, wait, t0 = [], (-1, None, 0), 0, time.perf_counter()
    for ep in range(epochs):
        model.train(); total = 0
        for idx in torch.randperm(len(yt)).split(bs):
            if len(idx) < 2: continue
            opt.zero_grad(); l = crit(model(Xt[idx]), yt[idx]); l.backward(); opt.step(); total += l.item() * len(idx)
        sch.step(); p = predict(model, Xv)
        vl = crit(torch.logit(torch.from_numpy(p).clamp(1e-7, 1 - 1e-7)).float(), torch.from_numpy(yv.astype(np.float32))).item()
        s = average_precision_score(yv, p); hist.append((total / len(yt), vl, s))
        if s > best[0]: best, wait = (s, copy.deepcopy(model.state_dict()), ep + 1), 0
        else: wait += 1
        if wait >= patience: break
    model.load_state_dict(best[1]); return model, np.array(hist), best[0], best[2], time.perf_counter() - t0
# %%
rows = []
for lr in [3e-3, 1e-3]:
    for wd in [1e-4, 1e-2]:
        r = cached(f"mlp_grid_{lr}_{wd}", lambda: train_mlp(Xtr, ytr, Xva, yva, lr=lr, wd=wd))
        rows.append(dict(lr=lr, wd=wd, loss="weighted_bce", val_PR_AUC=r[2], best_epoch=r[3], train_s=r[4]))
grid = pd.DataFrame(rows); b = grid.loc[grid.val_PR_AUC.idxmax()]
r = cached("mlp_focal", lambda: train_mlp(Xtr, ytr, Xva, yva, lr=b.lr, wd=b.wd, loss="focal"))
grid.loc[len(grid)] = [b.lr, b.wd, "focal", r[2], r[3], r[4]]
print(grid.round(4).to_string(index=False))
best = grid.loc[grid.val_PR_AUC.idxmax()]; CFG = dict(lr=float(best.lr), wd=float(best.wd), loss=best.loss); print("chosen:", CFG)
# %%
SEEDS = [42, 1024, 2026]
mlps = {s: cached(f"mlp_seed_{s}", lambda: train_mlp(Xtr, ytr, Xva, yva, seed=s, **CFG)) for s in SEEDS}
n_params = sum(p.numel() for p in mlps[42][0].parameters() if p.requires_grad); print("trainable parameters:", n_params)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for s in SEEDS: ax[1].plot(mlps[s][1][:, 2], label=f"seed {s}")
ax[0].plot(mlps[42][1][:, 0], label="train loss"); ax[0].plot(mlps[42][1][:, 1], label="val loss")
ax[0].set_title("Loss (seed 42)"); ax[1].set_title("Validation PR-AUC (attack)")
for a in ax: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig("figs/learning_curves.png", dpi=130); plt.show()
# %% [markdown]
# ### Threshold selection on Validation
# %%
pv = predict(mlps[42][0], Xva); ts = np.quantile(pv, np.linspace(0, .9995, 300))
sweep = pd.DataFrame([{"t": t, "Recall": (pv[yva == 1] >= t).mean(), "FPR": (pv[yva == 0] >= t).mean(), "Precision": precision_score(yva, pv >= t, zero_division=0)} for t in ts])
t42 = pick_threshold(yva, pv); ax = sweep.plot(x="t", figsize=(7, 3.5)); ax.axvline(t42, ls="--", c="k"); ax.set_title("Validation sweep, MLP seed 42 (dashed = FPR 1% rule)")
plt.savefig("figs/threshold_sweep.png", dpi=130, bbox_inches="tight"); plt.show(); print("locked threshold:", round(t42, 4))
# %% [markdown]
# ## Part D. Multi-seed benchmark on Test
# LR and HistGB have no random component in these settings (std = 0); Random Forest and the MLP are run with seeds 42, 1024, 2026. Compute is measured on the same single core.
# %%
def latency(fn, X, n=50000):
    X = X[:n]; ts = []
    for _ in range(3):
        t = time.perf_counter(); fn(X); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) / len(X) * 1e6          # ms per 1,000 flows

zoo = {("LogReg", 42): (lambda X, m=lr_m: proba(m, X), lr_s), ("HistGB", 42): (lambda X, m=hg_m: proba(m, X), hg_s)}
for s in SEEDS:
    if s == 42: zoo[("RandomForest", s)] = (lambda X, m=rf_m: proba(m, X), rf_s)
    else:
        def fit(s=s):
            m = make_rf(seed=s, **rf_p); t = time.perf_counter(); m.fit(Xtr, ytr); return m, time.perf_counter() - t
        m, secs = cached(f"RandomForest_seed_{s}", fit); zoo[("RandomForest", s)] = (lambda X, m=m: proba(m, X), secs)
    zoo[("MLP", s)] = (lambda X, m=mlps[s][0]: predict(m, X), mlps[s][4])
thr, rows = {}, []
for (name, s), (fn, secs) in zoo.items():
    thr[(name, s)] = pick_threshold(yva, fn(Xva)); p = fn(Xte)
    rows.append({"model": name, "seed": s, **metrics(yte, p, thr[(name, s)]), "train_s": secs, "ms_per_1000": latency(fn, Xte)})
res = pd.DataFrame(rows); res.to_csv("figs/results_all_runs.csv", index=False)
g = res.drop(columns="seed").groupby("model", sort=False); mu, sd = g.mean(), g.std().fillna(0)
summary = pd.DataFrame({c: [f"{mu.loc[i, c]:.4f} ± {sd.loc[i, c]:.4f}" for i in mu.index] for c in mu}, index=mu.index).T
print("TEST, mean ± std over seeds (Test attack prevalence: %.3f, MLP trainable parameters: %d)" % (yte.mean(), n_params)); print(summary.to_string())
# %% [markdown]
# ## Regime-shift stress tests
# Models are **refitted** without the held-out data (same hyper-parameters, seed 42, preprocessing refitted, threshold re-picked on the reduced Validation set).
# * **Shift 1, unseen day:** every Friday flow (Bot, PortScan, DDoS and Friday background traffic) is removed from Train/Validation and used as the test set.
# * **Shift 2, unseen attack family:** the five DoS classes of Wednesday are removed from Train/Validation; test = Wednesday Test-split flows (DoS attacks + benign).
# %%
LAB, SPL, FIL = meta.Label.to_numpy(), meta.split.to_numpy(), meta.file.to_numpy()
def shift_run(tag, tr_mask, va_mask, ev_mask):
    ia = np.flatnonzero(tr_mask); ia = ia[subset_mask(LAB[ia])]; iv, ie = np.flatnonzero(va_mask), np.flatnonzero(ev_mask)
    imp = SimpleImputer(strategy="median").fit(FR[ia]); sc = StandardScaler().fit(imp.transform(FR[ia]))
    pr = lambda i: sc.transform(imp.transform(FR[i])).astype(np.float32)
    A, V, E = pr(ia), pr(iv), pr(ie); ya, yv, ye = [(LAB[i] != "BENIGN").astype(int) for i in (ia, iv, ie)]
    def fit_one(mk, p):
        m = mk(**p).fit(A, ya); return proba(m, V), proba(m, E)
    def fit_mlp():
        m = train_mlp(A, ya, V, yv, **CFG)[0]; return predict(m, V), predict(m, E)
    out = {n: cached(f"shift_{tag}_{n}", lambda: fit_one(mk, p)) for n, mk, p in [("LogReg", make_lr, lr_p), ("RandomForest", make_rf, rf_p), ("HistGB", make_hgb, hg_p)]}
    out["MLP"] = cached(f"shift_{tag}_MLP", fit_mlp)
    rows = []
    for n, (pv_, pe_) in out.items():
        t = pick_threshold(yv, pv_); r = metrics(ye, pe_, t); by = pd.Series(pe_ >= t).groupby(LAB[ie]).mean()
        rows.append({"model": n, **{k: r[k] for k in ["PR-AUC", "Precision", "Recall", "Macro F1", "FPR"]}, **{f"flag {k}": by[k] for k in by.index}})
    print(tag, "| train rows", len(ia), "| val rows", len(iv), "| eval rows", len(ie), "| eval attack share %.3f" % ye.mean())
    return pd.DataFrame(rows).set_index("model").round(3)
friday = np.isin(FIL, ["Fri-AM", "Fri-PS", "Fri-DDoS"]); dos = ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "Heartbleed"]
s1 = shift_run("friday", (SPL == "train") & ~friday, (SPL == "val") & ~friday, friday)
print("Shift 1: unseen Friday (flag X = share of X flows flagged; for Benign this is the FPR)"); print(s1.T.to_string())
# %%
s2 = shift_run("dos", (SPL == "train") & ~np.isin(LAB, dos), (SPL == "val") & ~np.isin(LAB, dos), (SPL == "test") & (FIL == "Wed"))
print("Shift 2: unseen DoS family, Wednesday Test flows"); print(s2.T.to_string())
# %% [markdown]
# ## Error analysis
# %%
P = {n: zoo[(n, 42)][0](Xte) for n in ["LogReg", "RandomForest", "HistGB", "MLP"]}
H = {n: (P[n] >= thr[(n, 42)]).astype(int) for n in P}
fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
for a, n in zip(ax, P):
    cm = confusion_matrix(yte, H[n]); a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black" if cm[i, j] / cm[i].sum() < .6 else "white")
    a.set_title(n); a.set_xticks([0, 1], ["benign", "attack"]); a.set_yticks([0, 1], ["benign", "attack"]); a.set_xlabel("predicted")
ax[0].set_ylabel("true"); plt.tight_layout(); plt.savefig("figs/confusion.png", dpi=130); plt.show()
t = te.reset_index(drop=True); y = yte
rec = pd.DataFrame({n: pd.Series(H[n]).groupby(t.Label).mean() for n in H}); rec.insert(0, "test flows", t.Label.value_counts())
print("Share of Test flows flagged, by class (for Benign this is the FPR; for attacks it is recall)"); print(rec.loc[cls.index].round(3).to_string())
# %%
atk_tr = tr[tr.Label != "BENIGN"][FEATURES].median(); ben_tr = tr[tr.Label == "BENIGN"][FEATURES].median(); sd_b = tr[tr.Label == "BENIGN"][FEATURES].std() + 1e-9
def show(title, mask, order, pick="median"):
    i = np.flatnonzero(mask); print(f"\n=== {title}: {len(i)} flows ===")
    if not len(i): return
    i = i[np.argsort(order[i])]; i = i[-1] if pick == "max" else i[len(i) // 2]
    row = t.loc[i, FEATURES].astype(float); z = ((row - ben_tr) / sd_b).abs().sort_values(ascending=False).head(6).index
    print("true label:", t.Label[i], "| day:", t.file[i], "| scores:", {n: round(float(P[n][i]), 3) for n in P}, "| thresholds:", {n: round(thr[(n, 42)], 3) for n in P})
    print(pd.DataFrame({"this flow": row[z], "benign median": ben_tr[z], "attack median": atk_tr[z]}).round(3).to_string())
rare = ["Infiltration", "Web Attack-Sql Injection", "Web Attack-XSS", "Heartbleed", "Bot"]
show("Case 1: rare/low-support attack missed by MLP", (y == 1) & (H["MLP"] == 0) & t.Label.isin(rare).to_numpy(), P["MLP"], pick="max")
vol = t["Flow Packets/s"].to_numpy() + t["Total Fwd Packets"].to_numpy()
show("Case 2: benign flow flagged by MLP (highest-volume one)", (y == 0) & (H["MLP"] == 1), vol, pick="max")
show("Case 3: MLP and RandomForest disagree", H["MLP"] != H["RandomForest"], P["MLP"] - P["RandomForest"], pick="median")
dis = H["MLP"] != H["RandomForest"]; print("\ndisagreements:", int(dis.sum()), "| by true label:", t.Label[dis].value_counts().head(6).to_dict(), "| MLP right in", int((H["MLP"][dis] == y[dis]).sum()))
# %% [markdown]
# ## Discussion
# **Test split.** HistGB (PR-AUC 0.9998, recall 0.9995), Random Forest (0.9996, 0.998) and the MLP (0.9992, 0.995) are all near the ceiling at 0.8-0.9% FPR. The MLP does **not** beat the tree ensembles.
# Logistic Regression is clearly weaker (PR-AUC 0.908, recall 0.69), so the classes are not linearly separable in this feature space; it flags no Bot, web-attack or Infiltration flows.
# Differences among the three strong models are very small, and neighbouring minutes can share one attack burst, so this split mostly measures recognition of known attack types.
# Compute: Logistic Regression is cheapest; the MLP (42,113 parameters) is the slowest to train (about 105 s against about 20 s for the trees) but its inference is faster than Random Forest and HistGB on this machine.
#
# **Stress test 1, unseen day (Friday).** All models degrade. PR-AUC: Random Forest 0.858, HistGB 0.842, MLP 0.776, LogReg 0.750. Recall: HistGB 0.655, Random Forest 0.626, MLP 0.306, LogReg 0.212.
# No model detects Bot. The MLP has the lowest FPR (1.2%) of the four but misses most DDoS and PortScan flows; Random Forest raises the most false alarms (4.8%).
# A3 showed that Monday's benign traffic can partly be told apart from other days (ROC AUC 0.758). Friday was not tested separately, but a similar day-to-day difference may explain why the 1% FPR target is not kept.
#
# **Stress test 2, unseen attack family (DoS).** Random Forest keeps PR-AUC 0.968 and HistGB 0.937, the MLP falls to 0.853 and LogReg to 0.641. Recall: HistGB 0.728, Random Forest 0.643, MLP 0.417, LogReg 0.053.
# Slow attacks are the hardest: Slowhttptest is flagged at most 12% of the time. A possible reason, **not tested here**, is that they look like ordinary long connections, while GoldenEye and Hulk share traffic patterns with attacks seen in training.
# Both stress tests use one seed.
#
# **Error analysis** (Test, seed 42).
# *Case 1, rare attack missed.* A Bot flow: MLP score 0.232 against a threshold of 0.236, while Random Forest and HistGB catch it. The flow has tiny packets (average size 9 bytes) with URG and ACK flags set, unlike the typical attack flow in training (median size 800 bytes).
# *Case 2, benign false alarm.* A Thursday benign flow with the same shape (9-byte average size, URG and ACK) gets MLP score 0.274 and is also flagged by Random Forest.
# *Case 3, disagreement.* A Wednesday benign flow of the same shape: the MLP flags it (0.247), Random Forest does not (0.085). MLP and Random Forest disagree on 2,801 flows, 2,635 of them benign; the MLP is right in 43%.
# Cases 1-3 show that some Bot and benign flows are very close in these features, so small changes of score around the threshold decide the outcome.
#
# ## Limitations
# Validation and Test are smaller than 15% (session purge); Web SQL Injection has no training flows; Infiltration and Heartbleed have only a few flows, so their results are anecdotal.
# Removing identifiers makes many PortScan flows identical, and de-duplication leaves only about 2,000 of 158,930.
# Timestamps have minute precision for most files, so session boundaries are approximate. A few Test flows (67) share a feature vector with a Train flow.
# Training uses a 25% sample of BENIGN, DoS Hulk and DDoS. CIC-IDS2017 has documented labelling problems (Engelen et al., 2021) that are not corrected here.
#
# ## References
# Sharafaldin I., Habibi Lashkari A., Ghorbani A. A. Toward generating a new intrusion detection dataset and intrusion traffic characterization. ICISSP 2018.
# Engelen G., Rimmer V., Joosen W. Troubleshooting an intrusion detection dataset: the CICIDS2017 case study. IEEE S&P Workshops 2021.
