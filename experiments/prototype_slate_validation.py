import sys, json, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score, mean_absolute_error

df = pd.read_parquet(sys.argv[1])
df = df[(df.budget >= 1_000_000) & (df.revenue >= 10_000) & (df.status == "Released")].copy()
df["date"] = pd.to_datetime(df.release_date, errors="coerce")
df["year"] = df.date.dt.year
df["month"] = df.date.dt.month
df = df[df.year >= 1980].reset_index(drop=True)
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
F = ["log_budget", "runtime", "is_en", "major", "is_sequel", "based_on_book"] + ["g_" + g for g in genres] + list(mon.columns)
print("features", len(F), "| genres", len(genres))

dev = df[df.year <= 2010].reset_index(drop=True)
te = df[df.year >= 2011].reset_index(drop=True)
print("dev 1980-2010:", len(dev), " test 2011-2016:", len(te))

hgb = lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)
ridge = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))

# model selection: inner time split train <=2005, val 2006-2010
a = dev[dev.year <= 2005]; b = dev[dev.year > 2005]
for nm, mk in [("HGB", hgb), ("Ridge", ridge)]:
    m = mk().fit(a[F], a.log_rev); p = m.predict(b[F])
    print(f"  val 2006-2010 {nm}: R2(log)={r2_score(b.log_rev, p):.3f} MAE(log10)={mean_absolute_error(b.log_rev, p):.3f}")

# out-of-fold residuals on dev for uncertainty model
oof = np.zeros(len(dev))
for trn, val in KFold(5, shuffle=True, random_state=0).split(dev):
    m = hgb().fit(dev.loc[trn, F], dev.loc[trn, "log_rev"]); oof[val] = m.predict(dev.loc[val, F])
res = dev.log_rev.values - oof
dev["res"] = res
year_eff = dev.groupby("year").res.mean()
year_n = dev.groupby("year").size()
idio = res - dev.year.map(year_eff).values
sd_total = res.std(); sd_year = year_eff.std(); sd_idio = idio.std()
print(f"OOF residual sd (log10)={sd_total:.3f} | year-effect sd={sd_year:.3f} (years={len(year_eff)}, median films/yr={int(year_n.median())}) | idio sd={sd_idio:.3f}")
# sampling noise of year means: expected sd from pure noise = sd_idio/sqrt(n)
noise = np.sqrt(np.mean(sd_idio**2 / year_n.values))
sd_shock = np.sqrt(max(sd_year**2 - noise**2, 0))
print(f"  noise part of year sd={noise:.3f} -> estimated true common shock sd={sd_shock:.3f}")
print(f"  residual quantiles (log10): p10={np.percentile(res,10):.2f} p50={np.percentile(res,50):.2f} p90={np.percentile(res,90):.2f}  skew: mean={res.mean():.3f}")

final = hgb().fit(dev[F], dev.log_rev)
mu = final.predict(te[F])
tres = te.log_rev.values - mu
print(f"TEST individual: R2(log)={r2_score(te.log_rev, mu):.3f} mean resid={tres.mean():+.3f} (x{10**tres.mean():.2f}) median abs err={np.median(np.abs(10**(-tres)-1))*100:.0f}%")
print("  test year-mean residuals:", te.assign(r=tres).groupby("year").r.mean().round(3).to_dict())

rng = np.random.default_rng(0)
lo, hi = np.percentile(res, [10, 90])
cov = np.mean((tres >= lo) & (tres <= hi))
print(f"  80% interval (empirical OOF residuals) coverage on test: {cov*100:.1f}%  | median width: x{10**(hi-lo):.1f}")

# P(revenue >= 100M) from predictive distribution vs truth
S = 4000
draws = rng.choice(res, size=(len(te), S))
p100 = np.mean(mu[:, None] + draws >= 8.0, axis=1)
y100 = (te.revenue >= 1e8).astype(int)
print(f"  P(rev>=$100M) derived from distribution: AUC={roc_auc_score(y100, p100):.3f}  mean p={p100.mean():.2f} vs actual rate={y100.mean():.2f}")
# calibration bins
bins = pd.cut(p100, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
print("  calibration:", pd.DataFrame({"p": p100, "y": y100, "b": bins}).groupby("b").agg(n=("y", "size"), pred=("p", "mean"), act=("y", "mean")).round(2).to_dict("index"))


# --- heteroscedastic residual pools by budget bin (from OOF) ---
edges = np.quantile(dev.log_budget, [0, .25, .5, .75, 1.0]); edges[0] -= 1; edges[-1] += 1
dev["bbin"] = np.digitize(dev.log_budget, edges[1:-1])
te_bbin = np.digitize(te.log_budget, edges[1:-1])
pools = {b: idio[dev.bbin.values == b] for b in range(4)}
print("budget bins ($M):", [round(10**e/1e6,1) for e in edges[1:-1]], "| idio sd by bin:", {b: round(p.std(),3) for b,p in pools.items()},
      "| p10/p90:", {b: (round(np.percentile(p,10),2), round(np.percentile(p,90),2)) for b,p in pools.items()})
def draw(bins_, n):
    out = np.empty((n, len(bins_)))
    for j, b in enumerate(bins_):
        out[:, j] = rng.choice(pools[b], n)
    return out
# individual coverage with bin pools
lo_b = np.array([np.percentile(pools[b], 10) for b in te_bbin]); hi_b = np.array([np.percentile(pools[b], 90) for b in te_bbin])
print(f"individual 80% coverage (bin pools)={np.mean((tres>=lo_b)&(tres<=hi_b))*100:.1f}% median width x{np.median(10**(hi_b-lo_b)):.1f}")
for b in range(4):
    msk = te_bbin == b
    print(f"   bin {b}: n={msk.sum()} coverage={np.mean((tres[msk]>=lo_b[msk])&(tres[msk]<=hi_b[msk]))*100:.0f}% width x{10**(hi_b[msk][0]-lo_b[msk][0]):.1f}")
def sim(idx, n=2000, shock=True):
    e = draw(te_bbin[idx], n); s = rng.normal(0, sd_shock, (n, 1)) if shock else 0
    return (10 ** (mu[idx][None, :] + e + s)).sum(axis=1) / te.budget.values[idx].sum()
print("SLATE validation with budget-bin pools + common shock:")
years = te.year.values
for same_year in [False, True]:
    for k in [1, 5, 10, 20]:
        hits=0; errs=[]; bp=[]; ba=[]; w=[]
        for _ in range(800):
            if same_year:
                y = rng.choice(np.unique(years)); idx = rng.choice(np.where(years==y)[0], k, replace=False)
            else:
                idx = rng.choice(len(te), k, replace=False)
            sm = sim(idx); act = te.revenue.values[idx].sum()/te.budget.values[idx].sum()
            l,h = np.percentile(sm,[10,90]); hits += (l<=act<=h); errs.append(abs(np.median(sm)/act-1)); w.append(h/l)
            bp.append(np.mean(sm<2.5)); ba.append(act<2.5)
        print(f"  {'same-year' if same_year else 'mixed-year':10s} k={k:2d} cov={hits/8:4.0f}% err={np.median(errs)*100:4.0f}% width(p90/p10)=x{np.median(w):.1f} P<2.5x pred={np.mean(bp):.2f} act={np.mean(ba):.2f}")
def mkrow(budget, gs, month, runtime, major=0, sequel=0, book=0, en=1):
    r = {c: 0 for c in F}
    r.update(log_budget=np.log10(budget), runtime=runtime, is_en=en, major=major, is_sequel=sequel, based_on_book=book)
    r["m_%d" % month] = 1
    for g in gs: r["g_" + g] = 1
    return r
def demo(name, rows):
    X = pd.DataFrame(rows)[F]; m = final.predict(X); b = np.array([10 ** r["log_budget"] for r in rows])
    bb = np.digitize(np.log10(b), edges[1:-1]); n = 10000
    e = draw(bb, n); s = rng.normal(0, sd_shock, (n, 1))
    mult = (10 ** (m[None, :] + e + s)).sum(axis=1) / b.sum()
    print(f"  DEMO {name:40s} n={len(rows):2d} budget=${b.sum()/1e6:5.0f}M | median={np.median(mult):.2f}x P(<2.5x)={np.mean(mult<2.5)*100:3.0f}% P(<1x)={np.mean(mult<1)*100:3.0f}% p10={np.percentile(mult,10):.2f}x p90={np.percentile(mult,90):.2f}x")
demo("1 horror $5M Oct", [mkrow(5e6, ["Horror","Thriller"], 10, 95)])
demo("5 horror $5M", [mkrow(5e6, ["Horror","Thriller"], m, 95) for m in [1,4,8,10,10]])
demo("10 horror $5M", [mkrow(5e6, ["Horror","Thriller"], m, 95) for m in [1,2,3,4,6,8,9,10,10,11]])
demo("1 action sequel $150M Jul", [mkrow(1.5e8, ["Action","Adventure"], 7, 130, major=1, sequel=1)])
demo("5 action sequels $150M", [mkrow(1.5e8, ["Action","Adventure"], m, 130, major=1, sequel=1) for m in [5,6,7,11,12]])
demo("1 drama $25M", [mkrow(2.5e7, ["Drama"], 10, 120)])
demo("10 drama $25M", [mkrow(2.5e7, ["Drama"], m, 120) for m in [1,2,3,4,5,9,10,10,11,12]])
mixed = [mkrow(1.5e8, ["Action","Adventure"], 7, 130, major=1, sequel=1), mkrow(1.5e8, ["Animation","Family"], 6, 95, major=1)] + \
        [mkrow(5e6, ["Horror"], m, 92) for m in [1,4,8,10]] + [mkrow(2.5e7, ["Comedy"], m, 100, major=1) for m in [2,5,8,11]]
demo("mixed 10 (2 tentpole/4 horror/4 comedy)", mixed)
for nm, r in [("horror $5M Oct", mkrow(5e6, ["Horror","Thriller"], 10, 95)), ("action sequel $150M Jul", mkrow(1.5e8, ["Action","Adventure"], 7, 130, major=1, sequel=1)), ("drama $25M Oct", mkrow(2.5e7, ["Drama"], 10, 120))]:
    m = final.predict(pd.DataFrame([r])[F])[0]; b = np.digitize(r["log_budget"], edges[1:-1])
    lo_, hi_ = np.percentile(pools[b], [10, 90]); p100 = np.mean(m + pools[b] >= 8.0)
    print(f"  SINGLE {nm:26s} median=${10**(m+np.median(pools[b]))/1e6:6.1f}M 80% range=${10**(m+lo_)/1e6:.1f}M-${10**(m+hi_)/1e6:.1f}M P(>=$100M)={p100*100:.0f}%")
