# Cells 46-53: BIO lane, integration, status aggregation, Atlas Fusion / LambdaRank
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# =============================================================== Integration 46-49
md(r"""
## Cross-module integration (cells 46-49)
* **47 BIO lane.** `BIO1` = M3 (alias, no duplicate columns). `BIO2` enzyme orthology and `BIO3` molecule-AlphaFold follow the scoring
  formulas of the V39 notebook (`BIO5-11100`, schema `ik14`, `n_sprot_enzymes`, `max_global_plddt`, ...). `BIO4` metabolic network and
  `BIO5` cross-scale mapping were inactive in V39 and stay pending slots. Flag string in `CFG["bio_flags"]` (default `11100`).
* **48 Feature matrix and status aggregation.** All module results are stacked into one sparse CSR matrix with per-module column slices and within-list
  z-score / rank-percentile transforms. Training features are produced **out-of-fold** (molecule-grouped), so a module fitted on a molecule never scores that molecule.
  Status aggregation: `HARD_FAIL` pushes a candidate to the bottom (fail-open if a whole list would fail), `SOFT_PENALTY` subtracts a penalty, `UNKNOWN` is neutral.
* **49 Integration self-test.**
""")
code(r"""
# Cell 46: BIO lane (BIO1 alias of M3; BIO2, BIO3 active by default; BIO4, BIO5 pending)
BIO_TABLES: Dict[str, "pd.DataFrame"] = {}
def synthetic_bio_tables(seed=SEED):
    rng = np.random.default_rng(seed + 1); truths = set(DATA["pairs"].truth_key.tolist()); r2, r3 = [], []
    for k in MOL:
        if rng.random() < 0.25: continue
        t = k in truths
        r2.append(dict(ik14=k, is_hub_cofactor=False, n_sprot_enzymes=int(rng.poisson(3.0 if t else 1.5)), is_secondary_metab_ec=bool(rng.random() < (0.6 if t else 0.4))))
        r3.append(dict(ik14=k, max_global_plddt=float(rng.uniform(55, 95)), max_frac_plddt_very_high=float(rng.uniform(0, 1)),
                       has_afill_pocket=bool(rng.random() < (0.5 if t else 0.3)), min_afill_local_rmsd=float(rng.uniform(0.2, 3.0)), min_afill_clash_count=int(rng.integers(0, 6))))
    BIO_TABLES["m2"] = pd.DataFrame(r2).set_index("ik14"); BIO_TABLES["m3"] = pd.DataFrame(r3).set_index("ik14")

def load_bio_tables(directory):                       # UNTESTED_REAL: V39 BIO5 directory layout
    require_source("own:v39_assets"); d = Path(directory)
    BIO_TABLES["m2"] = pd.read_parquet(d / "m2_enzyme_orthology.parquet").set_index("ik14")
    BIO_TABLES["m3"] = pd.read_parquet(d / "m3_molecule_alphafold.parquet").set_index("ik14")

class BIO2EnzymeOrthology(Module):
    name = "BIO2"; _names = ["score", "log_n_enzymes", "is_hub", "has_record"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        t = BIO_TABLES.get("m2"); F = np.zeros((len(pairs), 4), np.float32)
        for i, k in enumerate(pairs.mol_key):
            if t is None or k not in t.index: continue
            r = t.loc[k]; hub = bool(r.is_hub_cofactor); ne = int(r.n_sprot_enzymes); sec = 1.0 if r.is_secondary_metab_ec else 0.0
            raw = math.tanh(0.30 * math.log1p(ne) + 0.35 * sec) if not hub else 0.10
            conf = (0.85 if ne > 0 else 0.55) if not hub else 0.15
            F[i] = [raw * conf, math.log1p(ne), hub, 1.0]
        return make_result(self.name, F, self._names, real_assets=False)

class BIO3AlphaFold(Module):
    name = "BIO3"; _names = ["score", "plddt", "pocket_bonus", "has_record"]
    def feature_names(self): return self._names
    def transform(self, pairs, upstream=None):
        t = BIO_TABLES.get("m3"); F = np.zeros((len(pairs), 4), np.float32)
        for i, k in enumerate(pairs.mol_key):
            if t is None or k not in t.index: continue
            r = t.loc[k]; pl = float(r.max_global_plddt) / 100.0; sq = pl * (0.5 + 0.5 * float(r.max_frac_plddt_very_high)); pb = 0.0
            if r.has_afill_pocket and pd.notna(r.min_afill_local_rmsd):
                pb = 0.35 * math.exp(-max(float(r.min_afill_local_rmsd), 0.0)) / (1.0 + 0.25 * max(int(r.min_afill_clash_count or 0), 0))
            raw = min(max(sq * 0.65 + pb, 0.0), 1.0); conf = 0.90 if r.has_afill_pocket else 0.65
            F[i] = [raw * conf, pl, pb, 1.0]
        return make_result(self.name, F, self._names, real_assets=False)

BIO_FLAGS = CFG["bio_flags"]; assert len(BIO_FLAGS) == 5 and set(BIO_FLAGS) <= {"0", "1"}
if DATA: synthetic_bio_tables()
if BIO_FLAGS[1] == "1": register(BIO2EnzymeOrthology())
if BIO_FLAGS[2] == "1": register(BIO3AlphaFold())
register(PendingModule("BIO4", "metabolic network: inactive in V39 (flag 0); no definition provided"))
register(PendingModule("BIO5", "cross-scale mapping: inactive in V39 (flag 0); no definition provided"))
if DATA:
    for n in ("BIO2", "BIO3"):
        if n in MODULES: rep, r = run_selftest(MODULES[n], *SPLIT); print(rep, list_percentile(r, SPLIT[1])["score"])
print("BIO lane flags", BIO_FLAGS, "| BIO1 == M3 (alias)")
""")
code(r"""
# Cell 48: feature matrix, out-of-fold training features, status aggregation
PIPELINE_ORDER = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "BIO2", "BIO3", "BIO4", "BIO5", "M8", "M8P", "M9", "TB"]
def active_modules(): return [n for n in PIPELINE_ORDER if n in MODULES]

@dataclass
class FeatureMatrix:
    X: sparse.csr_matrix; names: List[str]; module_cols: Dict[str, List[int]]; status: np.ndarray; penalty: np.ndarray
    by_module_status: Dict[str, np.ndarray]; pairs: PairTable
    def dense(self): return self.X.toarray().astype(np.float32)

def fit_modules(fit_pairs, names=None):
    return {n: copy.deepcopy(MODULES[n]).fit(fit_pairs) for n in (names or active_modules())}

def aggregate_status(results):
    ks = list(results); S = np.stack([results[k].status for k in ks]); P = np.stack([results[k].penalty for k in ks])
    soft = (S == int(Status.SOFT_PENALTY)); return combine_status(S), np.minimum((P * soft).sum(0), 3.0).astype(np.float32)

def transform_modules(fitted, pairs, listwise=True):
    results, cols, names, blocks = {}, {}, [], []
    sid = pd.Series(pairs.spec_id.astype(str))
    for n, mod in fitted.items():
        r = mod.transform(pairs, upstream=results).validate(len(pairs)); results[n] = r
        D = r.X.toarray(); blk, nm = [D], [f"{n}.{c}" for c in r.names]
        if listwise and D.shape[1]:
            df = pd.DataFrame(D); g = df.groupby(sid.values)
            sd = g.transform("std").fillna(0.0).replace(0.0, 1.0).values            # std 0 -> z becomes 0 (no signal)
            blk += [((df - g.transform("mean")) / sd).values, g.rank(pct=True).values]
            nm += [f"{n}.{c}|z" for c in r.names] + [f"{n}.{c}|r" for c in r.names]
        start = sum(b.shape[1] for b in blocks); cols[n] = list(range(start, start + sum(b.shape[1] for b in blk)))
        blocks += blk; names += nm
    X = sparse.csr_matrix(np.hstack(blocks).astype(np.float32)) if blocks else sparse.csr_matrix((len(pairs), 0))
    st, pen = aggregate_status(results)
    return FeatureMatrix(X, names, cols, st, pen, {k: v.status for k, v in results.items()}, pairs)

def group_sizes(pairs):
    s = pairs.spec_id.astype(str); chg = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]); assert len(chg) == len(set(s)), "pairs must be contiguous per spectrum"
    return np.diff(np.r_[chg, len(s)])

def molecule_folds(pairs, k, seed=SEED):
    keys = sorted(set(pairs.truth_key.tolist())); rng = np.random.default_rng(seed); rng.shuffle(keys)
    fold_of = {key: i % k for i, key in enumerate(keys)}; f = np.array([fold_of[t] for t in pairs.truth_key])
    out = []
    for i in range(k):
        tr, te = np.where(f != i)[0], np.where(f == i)[0]
        assert not (set(pairs.truth_key[tr].tolist()) & set(pairs.truth_key[te].tolist())), "molecule leak between folds"
        out.append((tr, te))
    return out

def oof_matrix(train_pairs, k_inner=None, names=None):
    # training features where every molecule is scored by modules that never saw it
    k_inner = k_inner or CFG["inner_folds"]; parts = []; order = []
    for tr, te in molecule_folds(train_pairs, k_inner):
        fm = transform_modules(fit_modules(train_pairs.take(tr), names), train_pairs.take(te)); parts.append(fm); order.append(te)
    idx = np.concatenate(order); inv = np.argsort(idx)
    return parts, idx

def build_fold(train_pairs, test_pairs, names=None):
    parts, idx = oof_matrix(train_pairs, names=names)
    names_ = parts[0].names; assert all(p.names == names_ for p in parts)
    X = sparse.vstack([p.X for p in parts]).tocsr(); inv = np.argsort(idx); X = X[inv]
    st = np.concatenate([p.status for p in parts])[inv]; pen = np.concatenate([p.penalty for p in parts])[inv]
    tr_fm = FeatureMatrix(X, names_, parts[0].module_cols, st, pen, {}, train_pairs)
    te_fm = transform_modules(fit_modules(train_pairs, names), test_pairs); assert te_fm.names == names_
    return tr_fm, te_fm

# ---- status aggregation applied to scores
BIG = 1e6
def apply_status(score, fm, lam=None, audit=None):
    lam = CFG["soft_penalty_weight"] if lam is None else lam
    adj = np.asarray(score, float) - lam * fm.penalty * (fm.status == int(Status.SOFT_PENALTY))
    sid = fm.pairs.spec_id.astype(str); fail_open = 0
    for s in dict.fromkeys(sid.tolist()):
        ix = np.where(sid == s)[0]; f = fm.status[ix] == int(Status.HARD_FAIL)
        if f.all(): fail_open += 1; continue                       # never empty a list: keep it unfiltered
        adj[ix[f]] -= BIG
    if audit is not None: audit["lists_fail_open"] = audit.get("lists_fail_open", 0) + fail_open
    return adj
""")
code(r"""
# Cell 49: integration self-test
if DATA:
    tr_p, te_p = SPLIT; t0 = time.time(); tr_fm, te_fm = build_fold(tr_p, te_p)
    D = te_fm.dense(); assert np.isfinite(D).all() and D.shape == (len(te_p), len(te_fm.names)); assert tr_fm.X.shape[1] == te_fm.X.shape[1]
    tr2, te2 = build_fold(tr_p, te_p); assert (te2.X != te_fm.X).nnz == 0 and (tr2.X != tr_fm.X).nnz == 0, "feature pipeline not deterministic"
    print(f"features: train {tr_fm.X.shape}, test {te_fm.X.shape}, sparse nnz {te_fm.X.nnz}, {time.time()-t0:.1f}s")
    print({m: len(c) for m, c in te_fm.module_cols.items()}); print("pending modules contribute 0 columns:", [m for m, c in te_fm.module_cols.items() if not c])
""")

# =============================================================== Fusion 50-53
md(r"""
## Atlas Fusion / LambdaRank (cells 50-53)
One listwise ranker over every module's columns. LightGBM `lambdarank` when installed, otherwise a pure-NumPy linear LambdaRank.
Rank metrics, molecule-grouped cross-validation, then status aggregation. `TB` (Track B outputs) is a normal module that is only
allowed in profile `trackb_public`.
""")
code(r"""
# Cell 51: Atlas Fusion ranker
try:
    import lightgbm as lgb; HAVE_LGB = True
except ImportError: HAVE_LGB = False

class AtlasFusion:
    def __init__(self, backend="auto", seed=SEED, n_estimators=150):
        self.backend = ("lgb" if HAVE_LGB else "numpy") if backend == "auto" else backend; self.seed = seed; self.n = n_estimators
    def fit(self, X, y, sizes):
        X = np.asarray(X, np.float32)
        if self.backend == "lgb":
            self.m = lgb.LGBMRanker(objective="lambdarank", n_estimators=self.n, learning_rate=0.05, num_leaves=7, min_child_samples=5,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=self.seed,
                                    n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)
            self.m.fit(X, y, group=sizes)
        else:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6; Z = (X - self.mu) / self.sd; w = np.zeros(Z.shape[1]); off = np.r_[0, np.cumsum(sizes)]
            for ep in range(60):
                g = np.zeros_like(w); s = Z @ w
                for a, b in zip(off[:-1], off[1:]):
                    yy, ss = y[a:b], s[a:b]; pos, neg = np.where(yy > 0)[0], np.where(yy == 0)[0]
                    if not len(pos) or not len(neg): continue
                    rank = np.argsort(np.argsort(-ss)) + 1
                    for p in pos:
                        for n_ in neg:
                            dn = abs(1 / np.log2(1 + rank[p]) - 1 / np.log2(1 + rank[n_]))
                            lam = dn / (1 + np.exp(ss[p] - ss[n_])); g += lam * (Z[a + p] - Z[a + n_])
                w += 0.05 * g / max(len(sizes), 1)
            self.w = w
        return self
    def predict(self, X):
        X = np.asarray(X, np.float32)
        return self.m.predict(X) if self.backend == "lgb" else ((X - self.mu) / self.sd) @ self.w
print("fusion backend:", "lightgbm lambdarank" if HAVE_LGB else "numpy linear lambdarank")
""")
code(r"""
# Cell 52: rank metrics (pessimistic tie handling) and molecule-split cross-validation
def evaluate(scores, pairs, k=25):
    rows = []; sid = pairs.spec_id.astype(str)
    for s in dict.fromkeys(sid.tolist()):
        ix = np.where(sid == s)[0]; t = ix[pairs.label[ix] == 1]
        if len(t) != 1: rows.append((s, np.inf)); continue
        sc = scores[ix]; st = scores[t[0]]; rows.append((s, 1 + int((sc > st).sum()) + int((sc == st).sum()) - 1))
    df = pd.DataFrame(rows, columns=["spec_id", "rank"])
    df["top1"] = (df["rank"] == 1).astype(float); df["top5"] = (df["rank"] <= 5).astype(float); df["mrr25"] = np.where(df["rank"] <= k, 1.0 / df["rank"], 0.0)
    return df
def summarize(df): return dict(n=len(df), top1=round(df.top1.mean(), 4), top5=round(df.top5.mean(), 4), mrr25=round(df.mrr25.mean(), 4))

FOLDS = []      # cached per-fold feature matrices (computed once, reused by validation and ablation)
def prepare_cv(pairs, k=None, names=None):
    FOLDS.clear()
    for tr, te in molecule_folds(pairs, k or CFG["cv_folds"]):
        trp, tep = pairs.take(tr), pairs.take(te); tr_fm, te_fm = build_fold(trp, tep, names); FOLDS.append((trp, tep, tr_fm, te_fm))
    return FOLDS
def cv_scores(cols=None, use_status=True, label_shuffle_seed=None, audit=None):
    # returns (OOF score vector aligned with concatenated test pairs, concatenated test pairs)
    out, tps = [], []
    for trp, tep, tr_fm, te_fm in FOLDS:
        c = cols if cols is not None else slice(None)
        Xtr, Xte = tr_fm.dense()[:, c], te_fm.dense()[:, c]; y = trp.label.copy()
        if label_shuffle_seed is not None:                       # negative control: break the label-feature link inside each list
            rng = np.random.default_rng(label_shuffle_seed); sz = group_sizes(trp); off = np.r_[0, np.cumsum(sz)]
            for a, b in zip(off[:-1], off[1:]): y[a:b] = rng.permutation(y[a:b])
        model = AtlasFusion().fit(Xtr, y, group_sizes(trp)); s = model.predict(Xte)
        out.append(apply_status(s, te_fm, audit=audit) if use_status else s); tps.append(tep)
    cat = lambda a: np.concatenate(a)
    allp = PairTable(cat([p.spec_id for p in tps]), cat([p.mol_key for p in tps]), cat([p.label for p in tps]), cat([p.truth_key for p in tps]))
    return cat(out), allp
""")
code(r"""
# Cell 53: Track B adapter (profile-gated, consumes OUTPUT of the verbatim public notebooks) and final ranking helper
class TrackBAdapter(Module):
    # Reads a ranked list written by the verbatim Track B run: columns spec_id, mol_key (or smiles), rank. Code is never copied here.
    name = "TB"; sources = ("thirdparty:trackb_v66ag_stack",)
    def __init__(self, table=None): require_source(self.sources[0]); self.table = table; self.sha = None
    @classmethod
    def from_csv(cls, path):
        df = pd.read_csv(path)
        if "mol_key" not in df.columns and "smiles" in df.columns: df["mol_key"] = [register_molecule(s) for s in df["smiles"]]
        if {"spec_id", "mol_key", "rank"} - set(df.columns): raise ValueError("Track B table needs spec_id, mol_key|smiles, rank")
        o = cls(df.set_index(["spec_id", "mol_key"])["rank"].to_dict()); o.sha = sha256_file(path); return o
    def feature_names(self): return ["rank_score", "in_list"]
    def transform(self, pairs, upstream=None):
        r = np.array([self.table.get((s, k), np.nan) for s, k in zip(pairs.spec_id, pairs.mol_key)], float)
        F = np.column_stack([np.where(np.isnan(r), 0.0, 1.0 / np.nan_to_num(r, nan=1.0)), ~np.isnan(r)])
        return make_result(self.name, F, self.feature_names(), real_assets=True, sha256=self.sha)
def final_rank(scores, fm, k=25):
    adj = apply_status(scores, fm); rows = []
    for s in dict.fromkeys(fm.pairs.spec_id.astype(str).tolist()):
        ix = np.where(fm.pairs.spec_id.astype(str) == s)[0]; o = ix[np.argsort(-adj[ix], kind="stable")][:k]
        rows += [(s, r + 1, fm.pairs.mol_key[i], MOL[fm.pairs.mol_key[i]]["smiles"], float(adj[i])) for r, i in enumerate(o)]
    return pd.DataFrame(rows, columns=["spec_id", "rank", "mol_key", "smiles", "score"])
if PROFILE == "own_only":
    try: TrackBAdapter(); print("BUG: TB allowed in own_only")
    except PermissionError as e: print("TB adapter blocked in own_only (expected):", e)
else:
    print("TB adapter allowed in trackb_public: pass CFG['trackb_dir'] with the verbatim run's ranked-list CSV; neural rank-1 swap is already inside that output.")
""")
