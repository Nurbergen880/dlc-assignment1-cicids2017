# %% [markdown]
# # DLC Assignment 1: Deep learning vs classical models on CIC-IDS2017
# **Team:** *(fill in names / groups)*   |   **Course:** Deep Learning in Cybersecurity, Astana IT University
#
# **Data.** CIC-IDS2017 (Sharafaldin et al., 2018) in the per-day parquet release from Kaggle (`dhoogla/cicids2017`, "no-metadata"): 8 files, 77 flow features + `Label`.
# Place the eight `.parquet` files in `data/cic/` (file names must start with `Benign-Monday`, `Bruteforce-Tuesday`, `DoS-Wednesday`, `WebAttacks-Thursday`, `Infiltration-Thursday`, `Botnet-Friday`, `Portscan-Friday`, `DDoS-Friday`).
#
# **Task.** Binary detection: **attack = positive class (minority, about 14%)**, benign = negative. Per-attack-type results are reported in the error analysis.
#
# **Generative AI disclosure:** code and draft text were produced with an AI assistant (Claude, Anthropic). *Student: describe here what you checked, changed and can explain yourself.*
#
# **Hardware constraint (documented as the brief requires).** Everything runs on one CPU core with 4 GB RAM. The full dataset is used for auditing and for Validation/Test; to keep model fitting feasible, the three largest classes are down-sampled to 25% **in the training set only** (see "Training subset").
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
DAY = {"Benign-Monday": "Mon", "Bruteforce-Tuesday": "Tue", "DoS-Wednesday": "Wed", "WebAttacks-Thursday": "Thu-AM",
       "Infiltration-Thursday": "Thu-PM", "Botnet-Friday": "Fri-AM", "Portscan-Friday": "Fri-PS", "DDoS-Friday": "Fri-DDoS"}
parts = []
for path in sorted(glob.glob("data/cic/*.parquet")):
    d = pd.read_parquet(path); name = os.path.basename(path)
    d["Label"] = d["Label"].astype(str).str.replace("\ufffd", "-", regex=False).str.replace(" - ", "-", regex=False)
    d["file"] = [v for k, v in DAY.items() if name.startswith(k)][0]
    d["row"] = np.arange(len(d), dtype=np.int32)            # original row order inside the capture file
    parts.append(d)
df = pd.concat(parts, ignore_index=True); del parts
FEAT_ALL = [c for c in df.columns if c not in ("Label", "file", "row")]
print("shape:", df.shape, "| features:", len(FEAT_ALL), "| memory: %.0f MB" % (df.memory_usage().sum() / 1e6))
print(df.groupby("file", sort=False).size().rename("flows").to_frame().T.to_string())
cls = df.Label.value_counts(); print(pd.DataFrame({"flows": cls, "share %": (cls / len(df) * 100).round(3)}).to_string())
print(pd.crosstab(df.Label, df.file).loc[cls.index].to_string())
# %% [markdown]
# ### A2. Quality audit
# %%
X = df[FEAT_ALL]
n_nan = int(X.isna().sum().sum()); n_inf = int(sum(np.isinf(X[c]).sum() for c in X if X[c].dtype.kind == "f"))
print("NaN:", n_nan, "| +/-Inf:", n_inf)
print("negative values in columns that should not be negative:")
neg = (X < 0).sum(); print(neg[neg > 0].to_string())
const = [c for c in FEAT_ALL if X[c].nunique() <= 1]
near = [c for c in FEAT_ALL if c not in const and X[c].value_counts(normalize=True).iloc[0] >= .999]
print("constant columns (", len(const), "):", const); print("near-constant (mode >= 99.9%):", near)
groups = {}
for c in FEAT_ALL: groups.setdefault(pd.util.hash_array(X[c].to_numpy().astype("float64")).sum(), []).append(c)
ident = [v for v in groups.values() if len(v) > 1]; print("identical columns:", ident)
dup = df.duplicated(FEAT_ALL + ["Label"]); dupf = df.duplicated(FEAT_ALL)
print("exact duplicate rows (features + label):", int(dup.sum()), "| by class:", df[dup].Label.value_counts().to_dict())
print("duplicates inside the same file:", int(df.duplicated(FEAT_ALL + ["Label", "file"]).sum()), "| duplicates across different files:", int(dup.sum()))
print("same features but different label (conflicting):", int(dupf.sum() - dup.sum()))
# %% [markdown]
# **Reading.** The release is already free of NaN/Inf and of duplicates *inside* a file, but 100% of the remaining duplicates are benign flows repeated across different days.
# With a day-based or segment-based split they would leak straight from Train to Test, so they are removed before splitting (keep first copy).
# Negative `Init Win Bytes` (-1) means "no value" in CICFlowMeter, the few negative durations/IATs are known CICFlowMeter artefacts; both are kept as raw values and handled by the signed-log transform.
# ### A3. Identifier / leakage audit
# This release has **no** Flow ID, IP, port or timestamp columns, so there are no identifier columns to drop. `file` (capture day) and `row` (position in the capture) are kept only as split metadata and are never given to a model.
# %%
import gc
del X, groups; df = df[~dup].reset_index(drop=True); gc.collect(); print("after de-duplication:", df.shape)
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
ben = df[df.Label == "Benign"]
a = ben[ben.file == "Mon"].sample(40000, random_state=SEED); b = ben[ben.file != "Mon"].sample(40000, random_state=SEED)
fp = pd.concat([a, b]); yfp = (fp.file != "Mon").astype(int).to_numpy(); idx = np.random.RandomState(SEED).permutation(len(fp)); cut = 60000
m = HistGradientBoostingClassifier(max_iter=100, random_state=SEED).fit(fp[FEATURES].iloc[idx[:cut]], yfp[idx[:cut]])
print("Monday-benign vs other-day-benign ROC AUC: %.3f" % roc_auc_score(yfp[idx[cut:]], m.predict_proba(fp[FEATURES].iloc[idx[cut:]])[:, 1]))
del ben, a, b, fp, m; gc.collect()
# %% [markdown]
# **Leakage vector 2: single features that almost solve the task** (ROC AUC on the whole table, before splitting; this is only a screening step and no threshold or parameter is derived from it).
# %%
yall = (df.Label != "Benign").astype(int).to_numpy()
sc = pd.Series({c: roc_auc_score(yall, df[c].to_numpy(dtype="float64")) for c in FEATURES}); st = (sc - .5).abs() + .5
print(pd.DataFrame({"auc": sc, "strength": st}).sort_values("strength", ascending=False).head(8).round(3).to_string())
# %% [markdown]
# ### A4. Leak-free split
# Without timestamps, rows cannot be ordered globally, but **row order inside each capture file is chronological** (attack flows are interleaved with background traffic in time order).
# Each file is cut into **segments of 500 consecutive flows** (the *group key* `file:segment`). Whole segments are assigned to Train / Validation / Test with
# `StratifiedGroupKFold(20 folds)`: 14 folds Train (70%), 3 Validation (15%), 3 Test (15%). Rows of one segment never appear in two splits, and the stratification keeps every attack type spread over the splits as far as the grouping allows.
# %%
SEG = 500
df["group"] = (df.file.astype(str) + ":" + (df.row // SEG).astype(str)).astype("category")
ylab = df.Label.astype("category").cat.codes.to_numpy()
fold = np.full(len(df), -1)
for k, (_, te_idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=SEED).split(np.zeros(len(df)), ylab, df.group.cat.codes.to_numpy())): fold[te_idx] = k
df["split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
G = {s: set(df.group[df.split == s]) for s in ["train", "val", "test"]}
assert not (G["train"] & G["val"]) and not (G["train"] & G["test"]) and not (G["val"] & G["test"])
print("group keys:", {s: len(v) for s, v in G.items()}, "| overlap between any two splits: 0 (asserted)")
print(df.split.value_counts(normalize=True).round(3).to_dict())
tab = pd.crosstab(df.Label, df.split)[["train", "val", "test"]]; tab["train %"] = (tab.train / tab.sum(1) * 100).round(1)
print(tab.loc[cls.index].to_string())
print("attack share per split:", df.groupby("split").apply(lambda d: round(float((d.Label != "Benign").mean()), 4)).to_dict())
dtr = set(pd.util.hash_pandas_object(df.loc[df.split == "train", FEATURES], index=False))
print("test rows whose feature vector also occurs in Train:", int(pd.util.hash_pandas_object(df.loc[df.split == "test", FEATURES], index=False).isin(dtr).sum()))
del dtr; gc.collect()
# %% [markdown]
# Segment size was chosen by looking at class counts only (500 gave the best coverage of rare classes; 2,000 left e.g. DoS Slowhttptest out of Test). **The rarest classes remain tiny:** Heartbleed (11 flows) is 5 / 0 / 6 over Train / Validation / Test, Web SQL-injection (21 flows) is 11 / 8 / 2, Infiltration (36 flows) is 24 / 6 / 6. Results for these classes are anecdotal.
#
# **Reading.** Splits are close to 70/15/15 for every class. A neighbouring segment can still belong to the same attack burst, so Test is easier than a truly new attack campaign;
# this is why two stress tests with **whole held-out days/families** follow in Part D.
# ### A5. Training subset and preprocessing (fitted on Train only)
# %%
big = ["Benign", "DoS Hulk", "DDoS"]
def subset_mask(labels, frac=.25):
    """Keep every flow of the small classes and a random 25% of Benign / DoS Hulk / DDoS (fixed seed)."""
    return ~np.isin(labels, big) | (np.random.RandomState(SEED).rand(len(labels)) < frac)

tr = df[df.split == "train"]; tr = tr[subset_mask(tr.Label.to_numpy())]; va = df[df.split == "val"]; te = df[df.split == "test"]
print("Train rows:", (df.split == "train").sum(), "-> fit subset:", len(tr), "| attack share in fit subset: %.3f" % (tr.Label != "Benign").mean())

def feat(d):
    M = d[FEATURES].to_numpy(dtype="float64"); M[~np.isfinite(M)] = np.nan
    return np.sign(M) * np.log1p(np.abs(M))                 # signed log: no fitted parameters

def fit_prep(train):
    imp = SimpleImputer(strategy="median").fit(feat(train)); sc = StandardScaler().fit(imp.transform(feat(train)))
    return lambda d: sc.transform(imp.transform(feat(d))).astype(np.float32)

prep = fit_prep(tr)
Xtr, Xva, Xte = prep(tr), prep(va), prep(te)
ytr, yva, yte = [(d.Label != "Benign").astype(int).to_numpy() for d in (tr, va, te)]
print(Xtr.shape, Xva.shape, Xte.shape)
# compact copy of all flows (signed-log, float32) for the stress tests; raw feature columns of `df` are then released
FR = np.vstack([feat(df.iloc[i:i + 300000]).astype(np.float32) for i in range(0, len(df), 300000)])
meta = df[["Label", "file", "split"]].copy(); meta["Label"] = meta.Label.astype(str); meta["file"] = meta.file.astype(str)
del df, va; gc.collect(); print("feature matrix for stress tests:", FR.shape, FR.dtype)
# %% [markdown]
# ## Metrics and operating threshold (identical rule for every model)
# Positive class = attack. Threshold = the value that gives the **highest Validation recall with Validation FPR ≤ 1%** (a 5% budget would mean about 14,000 false alarms on this Test set); it is then locked for Test and for the stress tests.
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
# Architecture: `Linear(69→128)` → 2 **residual blocks** (BatchNorm1d → GELU → Dropout(0.2) → Linear) → BatchNorm → GELU → `Linear(128→1)`.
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
    A, V, E = pr(ia), pr(iv), pr(ie); ya, yv, ye = [(LAB[i] != "Benign").astype(int) for i in (ia, iv, ie)]
    def run():
        out = {}
        for n, mk, p in [("LogReg", make_lr, lr_p), ("RandomForest", make_rf, rf_p), ("HistGB", make_hgb, hg_p)]:
            m = mk(**p).fit(A, ya); out[n] = (proba(m, V), proba(m, E))
        m = train_mlp(A, ya, V, yv, **CFG)[0]; out["MLP"] = (predict(m, V), predict(m, E)); return out
    out = cached("shift_" + tag, run); rows = []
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
atk_tr = tr[tr.Label != "Benign"][FEATURES].median(); ben_tr = tr[tr.Label == "Benign"][FEATURES].median(); sd_b = tr[tr.Label == "Benign"][FEATURES].std() + 1e-9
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
# **Test split.** The three non-linear models are at the ceiling: PR-AUC 0.9992-0.9999 and recall 0.997-0.9996 at about 1% FPR (the locked Validation rule). HistGB is best by a very small margin; the MLP is about 0.0007 lower in PR-AUC.
# Logistic Regression is clearly weaker (PR-AUC about 0.967, recall 0.87), so attack and benign flows are not linearly separable in this feature space.
# Precision is about 0.94-0.95 for every model, which follows from the rule and the prior: 1% of roughly 284k benign test flows is about 2,850 false alarms against about 50k attacks.
# The gaps among the three strong models are too small to rank them, because neighbouring segments often belong to the same attack burst (see A4); this split mostly tests memorisation of known attack types.
# Compute: Logistic Regression is cheapest by far; the MLP is the slowest to train (and its time varies with the epoch at which early stopping fires, hence the large std) with 42,113 trainable parameters; its inference cost is of the same order as Random Forest and lower than HistGB in this single-core setting. Timings differ between machines and runs.
#
# **Stress test 1, unseen day (Friday removed from training).** Every model degrades: PR-AUC falls to 0.84-0.89 and recall to 0.42-0.65. **Bot is never detected** by any model, PortScan only partly (18-51%) and DDoS 43-66%.
# Trees keep the most recall; the MLP loses the most recall (0.42) but also has the lowest FPR (0.9%), while Random Forest's FPR rises to 4%. Friday's benign traffic differs from Monday-Thursday, which is consistent with the day fingerprint found in A3 (AUC 0.76), and the 1% budget chosen on older days does not carry over. No model is robust; the ranking depends on whether recall or false alarms matter more. These are single-seed results.
#
# **Stress test 2, unseen attack family (DoS removed from training).** HistGB and Random Forest keep PR-AUC 0.94-0.95 and recall 0.61-0.67, the MLP drops to PR-AUC 0.72 and recall 0.32, Logistic Regression to 0.54 and 0.05. Inside the family, HistGB flags 87% of GoldenEye, the MLP 37%, and the MLP almost never flags the slow attacks (Slowloris 3%, Slowhttptest 0.1%).
# A possible explanation, **not tested here**: trees cut on single features such as packet rates or flag counts that other attacks seen in training share with DoS, while the MLP draws a smooth boundary around the attack types it was trained on. Feature ablations would be needed to confirm this. Heartbleed (6 test flows) is missed by all models in this test.
#
# **Error analysis.**
# *Case 1 (rare attack missed as benign).* A Web SQL-injection flow: MLP score 0.161 (threshold 0.193), RandomForest 0.553, HistGB 0.901. With only 11 training flows of this class the MLP has little to learn from; the flow's most unusual features are URG and ACK flags set, zero average packet size and a very high backward packet rate. A likely reason the trees catch it is that a few single-feature thresholds can isolate such flows, but which feature drives the miss was not tested. In the class table the MLP recovers 0 of 2 SQL-injection test flows, the trees 2 of 2, but with n = 2 this is only an illustration.
# *Case 2 (benign false alarm).* The highest-volume benign flow flagged by the MLP has 3,000,000 packets/s and zero average packet size, i.e. a tiny exchange lasting about a microsecond. Such flows look like scan/flood traffic (many tiny flows at extreme rate) in the attack classes, and RandomForest and HistGB flag this flow too; only the linear model does not. In this case it is the extreme packet rate, not the byte volume, that triggers the alarm (one example; no systematic count was made).
# *Case 3 (MLP and Random Forest disagree).* They disagree on 3,726 test flows, 3,644 of them benign; the MLP is right in about 46% of the disagreements, so neither model is better there. A typical case is a benign Monday flow with 285,714 packets/s and 9-byte average packet size: MLP score 0.199 against a threshold of 0.193, Random Forest 0.046 against 0.101. Both scores are close to their thresholds, so these are borderline cases where a smooth boundary on log-scaled features and axis-aligned splits fall on different sides.
# Class table: Logistic Regression misses most web attacks, Bot and SSH-Patator (recall 0.00-0.06); the MLP is weaker than the trees on Web brute force (0.92 vs 1.00) and Bot (0.89 vs 0.97-0.99); Infiltration (5 of 6) is caught by all non-linear models.
#
# ## Limitations
# Segments of 500 flows from the same attack burst can fall in different splits, so the main Test score is optimistic; training uses a 25% sample of the three largest classes; binary labels hide per-family behaviour (only seen in the class table); the rarest classes have fewer than 10 test flows; benign traffic comes from one lab network and differs by day (A3); CIC-IDS2017 has documented labelling problems (Engelen et al., 2021) that this work does not correct.
#
# ## References
# Sharafaldin I., Habibi Lashkari A., Ghorbani A. A. Toward generating a new intrusion detection dataset and intrusion traffic characterization. ICISSP 2018.
# Engelen G., Rimmer V., Joosen W. Troubleshooting an intrusion detection dataset: the CICIDS2017 case study. IEEE S&P Workshops 2021.
