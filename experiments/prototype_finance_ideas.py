import sys, json, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, roc_auc_score, accuracy_score

df = pd.read_parquet(sys.argv[1])
allm = df.copy()
df = df[(df.budget >= 1_000_000) & (df.revenue >= 10_000) & (df.status == "Released")].copy()
df["date"] = pd.to_datetime(df.release_date, errors="coerce")
df["year"] = df.date.dt.year
df["month"] = df.date.dt.month
df = df[df.year >= 1980].copy()
names = lambda s: [d["name"] for d in json.loads(s)] if s else []
df["g"] = df.genres.map(names)
df["kw"] = df.keywords.map(names)
df["pc"] = df.production_companies.map(names)
genres = sorted({x for l in df.g for x in l})
for gname in genres:
    df["g_" + gname] = df.g.map(lambda l: int(gname in l))
df["log_budget"] = np.log10(df.budget)
df["log_rev"] = np.log10(df.revenue)
df["is_en"] = (df.original_language == "en").astype(int)
df["is_sequel"] = df.kw.map(lambda l: int("sequel" in l))
df["based_on_book"] = df.kw.map(lambda l: int("based on novel" in l or "based on comic book" in l))
majors = ["Warner Bros.", "Universal Pictures", "Paramount Pictures", "Twentieth Century Fox Film Corporation",
          "Columbia Pictures", "Walt Disney Pictures", "New Line Cinema", "Metro-Goldwyn-Mayer (MGM)",
          "DreamWorks SKG", "Lionsgate"]
df["major"] = df.pc.map(lambda l: int(any(m in l for m in majors)))
mon = pd.get_dummies(df.month.astype(int), prefix="m").astype(int)
df = pd.concat([df, mon], axis=1)
content = ["runtime", "is_en", "major", "is_sequel", "based_on_book"] + ["g_" + g for g in genres] + list(mon.columns)
pre = ["log_budget"] + content
tr = df[df.year <= 2010]
te = df[df.year >= 2011]
hgr = lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)
hgc = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)
print("n", len(df), "train", len(tr), "test", len(te))

print("\n[1] Revenue threshold classification (pre-release features)")
for thr in [50e6, 100e6, 300e6]:
    ytr = (tr.revenue >= thr).astype(int); yte = (te.revenue >= thr).astype(int)
    m = hgc().fit(tr[pre], ytr); p = m.predict_proba(te[pre])[:, 1]
    mb = hgc().fit(tr[["log_budget"]], ytr); pb = mb.predict_proba(te[["log_budget"]])[:, 1]
    print(f"  revenue >= ${thr/1e6:.0f}M: pos test={yte.mean():.2f} AUC={roc_auc_score(yte, p):.3f} acc={accuracy_score(yte, p >= .5):.3f}"
          f" | budget-only AUC={roc_auc_score(yte, pb):.3f} | majority acc={max(yte.mean(), 1-yte.mean()):.3f}")

print("\n[2] Log revenue regression")
m_rev = hgr().fit(tr[pre], tr.log_rev); p_rev = m_rev.predict(te[pre])
print(f"  pre-release R2(log)={r2_score(te.log_rev, p_rev):.3f}; budget-only={r2_score(te.log_rev, hgr().fit(tr[['log_budget']], tr.log_rev).predict(te[['log_budget']])):.3f}")
print(f"  content-only (no budget) R2(log)={r2_score(te.log_rev, hgr().fit(tr[content], tr.log_rev).predict(te[content])):.3f}")

print("\n[3] Imputation framing: estimate missing revenue using audience signals (vote_count, popularity, rating)")
imp = pre + ["vote_count", "popularity", "vote_average"]
mi = hgr().fit(tr[imp], tr.log_rev); pi_ = mi.predict(te[imp])
ratio = 10 ** (pi_ - te.log_rev)
print(f"  R2(log)={r2_score(te.log_rev, pi_):.3f} median abs err={np.median(np.abs(ratio-1))*100:.0f}% within x1.5={((ratio>=1/1.5)&(ratio<=1.5)).mean()*100:.0f}%")
ratio0 = 10 ** (p_rev - te.log_rev)
print(f"  (pre-release model for comparison: median abs err={np.median(np.abs(ratio0-1))*100:.0f}% within x1.5={((ratio0>=1/1.5)&(ratio0<=1.5)).mean()*100:.0f}%)")
miss = allm[(allm.revenue == 0) & (allm.status == "Released")]
print(f"  films in TMDB 5000 with revenue missing (0): {len(miss)}; with budget>0 too: {int((miss.budget>0).sum())}")

print("\n[4] Budget estimation from content (no revenue)")
m_b = hgr().fit(tr[content + ["year"]], tr.log_budget); pb = m_b.predict(te[content + ["year"]])
rb = 10 ** (pb - te.log_budget)
print(f"  R2(log)={r2_score(te.log_budget, pb):.3f} median abs err={np.median(np.abs(rb-1))*100:.0f}% within x1.5={((rb>=1/1.5)&(rb<=1.5)).mean()*100:.0f}%")

print("\n[5] Portfolio (slate) aggregation: individual vs slate-level revenue prediction error")
res_tr = tr.log_rev - m_rev.predict(tr[pre])
smear = np.mean(10 ** res_tr)  # Duan smearing for mean revenue
pred_rev = 10 ** p_rev * smear
act = te.revenue.values
rng = np.random.default_rng(0)
for k in [1, 5, 10, 20, 50]:
    errs = []
    for _ in range(3000):
        idx = rng.choice(len(te), k, replace=False)
        errs.append(pred_rev[idx].sum() / act[idx].sum() - 1)
    errs = np.array(errs)
    print(f"  slate of {k:2d}: median |error|={np.median(np.abs(errs))*100:5.1f}%  within +-25%={np.mean(np.abs(errs)<=.25)*100:5.1f}%  mean bias={np.mean(errs)*100:+.1f}%")

print("\n[6] Slate risk from history (no model): P(slate total revenue < 2.5x total budget)")
pool = {"low-budget horror (<$10M)": df[df.g.map(lambda l: "Horror" in l) & (df.budget < 10e6)],
        "tentpole action (>$100M)": df[df.g.map(lambda l: "Action" in l) & (df.budget > 100e6)],
        "mid-budget drama ($10-40M)": df[df.g.map(lambda l: "Drama" in l) & df.budget.between(10e6, 40e6)],
        "all films": df}
for name, p in pool.items():
    b = p.budget.values; r = p.revenue.values
    out = [f"{name:28s} n={len(p):4d}"]
    for k in [1, 5, 20]:
        sims = []
        for _ in range(4000):
            i = rng.integers(0, len(p), k)
            sims.append(r[i].sum() / b[i].sum())
        sims = np.array(sims)
        out.append(f"k={k}: P(<2.5x)={np.mean(sims<2.5)*100:4.0f}% median={np.median(sims):.1f}x p10={np.percentile(sims,10):.1f}x")
    print("  " + " | ".join(out))
