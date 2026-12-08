# Cells 54-60: GPU batching, validation/ablation, MLflow, submission, audit
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# =============================================================== GPU 54-55
code(r"""
# Cell 54: memory-budgeted chunked Tanimoto on sparse CSR (CPU sparse path, optional torch/CUDA dense path)
def available_ram_bytes():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"): return int(l.split()[1]) * 1024
    except OSError: pass
    return 4 << 30
def rss_bytes():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS:"): return int(l.split()[1]) * 1024
    except OSError: pass
    return 0
def rows_for_budget(n_cols, itemsize=4, budget=None):
    budget = budget or min(available_ram_bytes() // 4, 2 << 30); return int(max(1, budget // max(1, n_cols * itemsize)))

try:
    import torch; HAVE_TORCH = True; N_CUDA = torch.cuda.device_count()
except ImportError:
    HAVE_TORCH = False; N_CUDA = 0

def tanimoto_chunked(A, B, budget_bytes=None, device=None):
    # identical result to tanimoto_csr, but never materialises more than `budget_bytes` of dense output at once
    A = (A > 0).astype(np.float32).tocsr(); B = (B > 0).astype(np.float32).tocsr(); step = rows_for_budget(B.shape[0], 4, budget_bytes)
    nb = np.asarray(B.sum(1)).T; out = np.empty((A.shape[0], B.shape[0]), np.float32)
    if device is not None and HAVE_TORCH and device.startswith("cuda"):
        Bt = torch.from_numpy(B.toarray()).to(device); nbt = torch.from_numpy(nb).to(device)
    for a in range(0, A.shape[0], step):
        blk = A[a:a + step]; na = np.asarray(blk.sum(1))
        if device is not None and HAVE_TORCH and device.startswith("cuda"):
            At = torch.from_numpy(blk.toarray()).to(device); inter = At @ Bt.T; nat = torch.from_numpy(na).to(device)
            out[a:a + step] = (inter / torch.clamp(nat + nbt - inter, min=1e-9)).cpu().numpy()
        else:
            inter = (blk @ B.T).toarray(); out[a:a + step] = inter / np.maximum(na + nb - inter, 1e-9)
    return out

_rng = np.random.default_rng(0); _A = sparse.random(300, CFG["fp_bits"], 0.03, "csr", random_state=1); _B = sparse.random(500, CFG["fp_bits"], 0.03, "csr", random_state=2)
_ref = tanimoto_csr(_A, _B); _t = time.time(); _got = tanimoto_chunked(_A, _B, budget_bytes=100_000)      # tiny budget forces many chunks
assert np.allclose(_ref, _got, atol=1e-6); print(f"chunked == reference (budget 100 kB, {time.time()-_t:.2f}s); RSS {rss_bytes()>>20} MiB; torch={HAVE_TORCH} cuda_devices={N_CUDA}")
""")
code(r"""
# Cell 55: device manager and work-stealing batch runner (dual-GPU T4 layout on Kaggle, plain threads on CPU)
import threading, queue
class DeviceManager:
    def __init__(self): self.devices = [f"cuda:{i}" for i in range(N_CUDA)] or ["cpu"]
    def run(self, fn, items, workers=None, max_rss_bytes=None):
        # shared queue: a fast worker takes the next item (work stealing). Order of results is preserved.
        q = queue.Queue(); [q.put((i, x)) for i, x in enumerate(items)]; res = [None] * len(items); errs = []
        def work(dev):
            while True:
                try: i, x = q.get_nowait()
                except queue.Empty: return
                try:
                    if max_rss_bytes and rss_bytes() > max_rss_bytes: raise MemoryError("RSS budget exceeded")
                    res[i] = fn(x, dev)
                except Exception as e: errs.append((i, repr(e)))
        ts = [threading.Thread(target=work, args=(self.devices[w % len(self.devices)],)) for w in range(workers or len(self.devices))]
        [t.start() for t in ts]; [t.join() for t in ts]
        if errs: raise RuntimeError(f"{len(errs)} batch failures, first: {errs[0]}")
        return res
DM = DeviceManager()
_blocks = [_A[i:i + 100] for i in range(0, 300, 100)]
_par = DM.run(lambda blk, dev: tanimoto_chunked(blk, _B, device=dev if dev != "cpu" else None), _blocks, workers=max(2, len(DM.devices)))
assert np.allclose(np.vstack(_par), _ref, atol=1e-6); print("devices:", DM.devices, "| work-stealing result == reference, order preserved")
""")

# =============================================================== Validation 56-58
md(r"""
## Independent validation and ablation (cells 56-58)
* **57 Leakage suite:** molecule-disjoint folds, library/test disjointness, a *label-shuffle negative control* (must not beat
  "random scores + the same status rules", because the status rules carry signal of their own), check that no feature equals the label,
  and the hard-fail recall check (a true molecule must never be `HARD_FAIL`).
* **58 Ablation and gain report:** full model vs drop-one vs only-one per module, plus status-off (dropped columns are removed, not
  zeroed); paired bootstrap over spectra per module; the 0.70 target is reported as `NOT_PROVEN` unless real, held-out,
  molecule-split data say otherwise; dev CV is never reported as a leaderboard score.
* **59-60** MLflow/JSONL tracking, submission file, source-policy report and audit receipt (module status, untested real adapters).
""")
code(r"""
# Cell 57: leakage suite (also builds the cached cross-validation folds)
SCOPE = f"REAL_DEV_MOLECULE_SPLIT_CV_{len(DATA['spectra'])}_QUERIES"
LEAK = {}
if DATA:
    prepare_cv(DATA["pairs"])
    for trp, tep, tr_fm, te_fm in FOLDS: assert not (set(trp.truth_key.tolist()) & set(tep.truth_key.tolist()))
    LEAK["folds_molecule_disjoint"] = True
    lib_ok = all(not (set(copy.deepcopy(MODULES["M2"]).fit(trp).lib_keys) & set(tep.truth_key.tolist())) for trp, tep, _, _ in FOLDS); assert lib_ok; LEAK["m2_library_excludes_test"] = lib_ok
    s_real, allp = cv_scores(); real = summarize(evaluate(s_real, allp))
    # negative control: a model trained on within-list shuffled labels must not beat "random scores + the same status rules".
    # (Status rules carry real signal of their own, so the reference is NOT 1/list-size.)
    shuf = [summarize(evaluate(cv_scores(label_shuffle_seed=sd)[0], allp))["top1"] for sd in (7, 8, 9)]
    @dataclass
    class _FM: status: np.ndarray; penalty: np.ndarray; pairs: PairTable
    _fm = _FM(np.concatenate([f[3].status for f in FOLDS]), np.concatenate([f[3].penalty for f in FOLDS]), allp)
    rnd = [summarize(evaluate(apply_status(np.random.default_rng(sd).normal(size=len(allp)), _fm), allp))["top1"] for sd in range(20)]
    LEAK.update(real=real, label_shuffle_top1=round(float(np.mean(shuf)), 4), random_plus_status_top1=round(float(np.mean(rnd)), 4),
                random_plus_status_sd=round(float(np.std(rnd)), 4))
    assert LEAK["label_shuffle_top1"] <= LEAK["random_plus_status_top1"] + 0.10, "shuffled labels beat the status-only baseline: leakage suspected"
    D = np.vstack([f[3].dense() for f in FOLDS]); y = allp.label; cors = [abs(np.corrcoef(D[:, j], y)[0, 1]) for j in range(D.shape[1]) if D[:, j].std() > 0]
    LEAK["max_abs_feature_label_corr"] = round(float(np.nanmax(cors)), 3); assert LEAK["max_abs_feature_label_corr"] < 0.98, "a feature equals the label"
    st_all = np.concatenate([f[3].status for f in FOLDS]); LEAK["truth_hard_fail_fraction"] = float(((st_all == int(Status.HARD_FAIL)) & (y == 1)).sum() / max(y.sum(), 1))
    assert LEAK["truth_hard_fail_fraction"] == 0.0, "true molecule marked HARD_FAIL: a hard rule is too strict"
    print(json.dumps(LEAK, indent=1))
""")
code(r"""
# Cell 58: ablation (full / drop-one / only-one / no-status), paired-bootstrap gain per module, 0.70 target check
ABL = pd.DataFrame()
def module_columns(name): return FOLDS[0][3].module_cols[name]
def run_ablation():
    mods = [m for m in active_modules() if module_columns(m)]; ncols = FOLDS[0][3].X.shape[1]; allc = np.arange(ncols); rows, per_spec = [], {}
    def add(tag, cols, use_status=True):
        s, p = cv_scores(cols=np.array(cols), use_status=use_status); ev = evaluate(s, p); per_spec[tag] = ev.set_index("spec_id")["mrr25"]
        rows.append(dict(variant=tag, **summarize(ev)))
    add("full", allc); add("full_no_status", allc, use_status=False)
    for m in mods:
        add(f"drop:{m}", np.setdiff1d(allc, module_columns(m))); add(f"only:{m}", module_columns(m))
    return pd.DataFrame(rows), per_spec
if DATA:
    ABL, PER_SPEC = run_ablation(); print(ABL.to_string(index=False)); ABL.to_csv(WORK / "ablation.csv", index=False)

# ---- paired bootstrap gain per module + the 0.70 target check
def bootstrap_delta(a, b, n=2000, seed=SEED):
    d = (a - b).values; rng = np.random.default_rng(seed); m = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
GAIN = pd.DataFrame()
if DATA:
    rows = []
    for m in [m for m in active_modules() if module_columns(m)]:
        mean, lo, hi = bootstrap_delta(PER_SPEC["full"], PER_SPEC[f"drop:{m}"])
        rows.append(dict(module=m, gain_mrr25=round(mean, 4), ci95_lo=round(lo, 4), ci95_hi=round(hi, 4), verdict="helps" if lo > 0 else ("hurts" if hi < 0 else "not distinguishable from zero")))
    GAIN = pd.DataFrame(rows); print(GAIN.to_string(index=False))
    full = float(ABL.loc[ABL.variant == "full", CFG["primary_metric"]].iloc[0])
    TARGET = dict(metric=CFG["primary_metric"], target=CFG["target_score"], measured=full, scope=SCOPE,
                  verdict="NOT_PROVEN" if full < CFG["target_score"] else "MET_ON_DEV_MOLECULE_SPLIT_ONLY (leaderboard not asserted)")
    print(TARGET)
    print("NOTE: dev molecule-split CV on a sample of train identities with mass-window candidate lists; MRR@25 is the competition metric (datamodel v1). Not a leaderboard score.")
""")

# =============================================================== MLflow / audit 59-60
code(r"""
# Cell 59: experiment tracking. JSONL audit trail always; MLflow (SQLite store under WORK) additionally when installed
try:
    import mlflow; HAVE_MLFLOW = True
except ImportError: HAVE_MLFLOW = False
class RunLogger:
    def __init__(self, experiment="casmi26-unified"):
        self.run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{PROFILE}"; self.path = WORK / "runs.jsonl"; self.ml = None
        if HAVE_MLFLOW:
            try:       # SQLite store: MLflow's plain file store is in maintenance mode. Any MLflow failure falls back to the JSONL trail.
                mlflow.set_tracking_uri(f"sqlite:///{(WORK / 'mlflow.db').resolve()}"); mlflow.set_experiment(experiment); self.ml = mlflow.start_run(run_name=self.run_id)
            except Exception as e: print("MLflow unavailable, using JSONL only:", repr(e)[:120]); self.ml = None
    def log(self, params=None, metrics=None, artifacts=()):
        rec = dict(run_id=self.run_id, params=params or {}, metrics=metrics or {}, artifacts=[str(a) for a in artifacts], backend="mlflow+jsonl" if self.ml else "jsonl")
        with open(self.path, "a") as f: f.write(json.dumps(rec, default=str) + "\n")
        if self.ml:
            mlflow.log_params({k: str(v)[:250] for k, v in (params or {}).items()}); mlflow.log_metrics({k: float(v) for k, v in (metrics or {}).items() if np.isfinite(v)})
            [mlflow.log_artifact(str(a)) for a in artifacts if Path(a).exists()]
        return rec
    def close(self):
        if self.ml: mlflow.end_run()
LOGGER = RunLogger()
if DATA:
    metrics = {f"ablation.{r.variant.replace(':', '_')}.{k}": getattr(r, k) for r in ABL.itertuples() for k in ("top1", "top5", "mrr25")}
    metrics.update({f"gain.{r.module}": r.gain_mrr25 for r in GAIN.itertuples()}); metrics.update({f"leak.{k}": v for k, v in LEAK.items() if isinstance(v, float)})
    rec = LOGGER.log(params=dict(profile=PROFILE, scope=SCOPE, bio_flags=CFG["bio_flags"], modules=",".join(active_modules()), seed=SEED, fusion=("lgb" if HAVE_LGB else "numpy")),
                     metrics=metrics, artifacts=[WORK / "ablation.csv"])
    print("logged run", rec["run_id"], "via", rec["backend"], "->", LOGGER.path)
""")
code(r"""
# Cell 60: final fit, outputs, source-policy report and audit receipt.
def fit_final(train_pairs):
    parts, idx = oof_matrix(train_pairs); inv = np.argsort(idx); Xtr = sparse.vstack([p.X for p in parts]).tocsr()[inv].toarray()
    fitted = fit_modules(train_pairs); return AtlasFusion().fit(Xtr, train_pairs.label, group_sizes(train_pairs)), fitted

def to_submission(ranked):
    # competition format: molecule_id + up to 25 SMILES joined by ';', unique per metric_key (export SMILES = first-seen original SMILES)
    rows = []
    for qid, g in ranked.groupby("spec_id", sort=True):
        g = g.sort_values("rank").drop_duplicates("mol_key").head(25); rows.append(dict(molecule_id=qid, smiles=";".join(MOL[k]["export_smiles"] for k in g.mol_key)))
    sub = pd.DataFrame(rows); assert sub.molecule_id.is_unique and all(len({metric_identity(x)[0] for x in r.split(";")}) == len(r.split(";")) for r in sub.smiles); return sub

def build_test_pairs(test_df):
    cat = pd.read_parquet(_find("training_candidate_catalog.parquet"), columns=["smiles", "mass"]).sort_values("mass").reset_index(drop=True); cm = cat.mass.to_numpy(); rows = []
    spectra_for_test(test_df)
    for qid in sorted(set(test_df.molecule_id.astype(str))):
        q = SPECTRA[qid]; nm = neutral_mass(q.precursor_mz, q.adduct); w = nm * CFG["ppm_hard"] * 1e-6
        lo, hi = np.searchsorted(cm, nm - w), np.searchsorted(cm, nm + w); keys = {register_molecule(sm) for sm in cat.smiles.iloc[lo:hi]} - {None}
        rows += [(qid, k) for k in sorted(keys)]
    d = pd.DataFrame(rows, columns=["spec_id", "mol_key"]); return PairTable(d.spec_id.values.astype(object), d.mol_key.values.astype(object))

# 1) dev outputs (always): final model fitted on SPLIT[0], ranked on the held-out SPLIT[1]
model, fitted = fit_final(SPLIT[0]); dev_te = transform_modules(fitted, SPLIT[1]); dev_ranked = final_rank(model.predict(dev_te.dense()), dev_te)
dev_path = WORK / "dev_ranking.csv"; dev_ranked.to_csv(dev_path, index=False); outputs = dict(dev_ranking=str(dev_path))
# 2) hidden-test submission: only inside the rerun (test.parquet present), with the pinned RDKit, and only when explicitly enabled
test_p = _find("test.parquet", required=False)
if os.environ.get("CASMI_WRITE_SUBMISSION") == "1":
    assert test_p is not None, "CASMI_WRITE_SUBMISSION=1 but no test.parquet"; assert RDKIT_PINNED_OK, "refusing to write a submission with an unpinned RDKit"
    full = DATA["pairs"]; model, fitted = fit_final(full); tp = build_test_pairs(pd.read_parquet(test_p)); te = transform_modules(fitted, tp)
    sub = to_submission(final_rank(model.predict(te.dense()), te)); sub_path = WORK / "submission.csv"; sub.to_csv(sub_path, index=False)
    outputs.update(submission=str(sub_path), submission_sha256=sha256_file(sub_path), submission_rows=len(sub), test_sha256=sha256_file(test_p))

violations = [x for x in USED_SOURCES if PROFILE not in SOURCES[x]["profiles"]]; assert not violations, violations
if PROFILE == "own_only": assert not any(x.startswith("thirdparty:") for x in USED_SOURCES)
policy = dict(profile=PROFILE, used={x: SOURCES[x] for x in sorted(USED_SOURCES)}, track_tags=sorted({SOURCES[x]["tag"] for x in USED_SOURCES}),
              unverified_licences=sorted(x for x in USED_SOURCES if not SOURCES[x]["verified"]), violations=violations)
(WORK / "source_policy_report.json").write_text(json.dumps(policy, indent=1, default=str))
UNTESTED = ["M4.backends(dreams,ultrams,fpnet)", "M5.external scorers(ICEBERG/GLACIER)", "M6/M7 xtb quantum dimension", "TB.from_csv", "CUDA path", "hidden-test path (test.parquet)"]
audit = dict(schema=2, run_id=LOGGER.run_id, profile=PROFILE, scope=SCOPE, metric="MRR@25 (competition metric, datamodel v1)",
    claim="molecule-split dev CV on real train identities; no leaderboard score asserted", rdkit=rdkit.__version__, rdkit_pinned_ok=RDKIT_PINNED_OK,
    env=dict(python=sys.version.split()[0], numpy=np.__version__, lightgbm=(lgb.__version__ if HAVE_LGB else None), mlflow=(mlflow.__version__ if HAVE_MLFLOW else None), cuda_devices=N_CUDA),
    cfg_sha256=hashlib.sha256(json.dumps(CFG, sort_keys=True, default=str).encode()).hexdigest(), inputs=DATA["input_sha256"],
    modules={n: dict(defined=MODULES[n].defined, n_features=len(MODULES[n].feature_names()), selftest=SELFTESTS.get(n)) for n in active_modules()},
    definitions=DEFINITIONS, m7_funnel=M7_FUNNEL, leakage=LEAK, ablation=ABL.to_dict("records"), module_gain=GAIN.to_dict("records"), target=TARGET,
    untested=UNTESTED, pending_modules=[n for n in MODULES if not MODULES[n].defined], outputs=outputs)
(WORK / "audit.json").write_text(json.dumps(audit, indent=1, default=str))
LOGGER.log(params=dict(final="written"), artifacts=[dev_path, WORK / "audit.json", WORK / "source_policy_report.json"]); LOGGER.close()
print(json.dumps(dict(outputs=outputs, pending=audit["pending_modules"], target=TARGET["verdict"], scope=SCOPE), indent=1))
""")
