# Cells 1-5 (platform) and 6-13 (M1, M2). Each entry: (kind, source)
CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# ---------------------------------------------------------------- 1
md(r"""
# CASMI26 unified architecture: M1-M9 + BIO lane (60 cells)

One notebook, nine separately testable model domains, one candidate-generation and ranking architecture. **Real data only: there is no synthetic mode.**
Without the competition inputs the notebook stops in cell 5 with a message naming the missing files.

| Cells | Block |
|---|---|
| 1-5 | Platform, configuration, data contracts, source/licence gate, real-data loader |
| 6-29 | M1 Spectral, M2 Molecular, M3 Taxonomic, M4 Embeddings, M5 Fragmentation, M6 Thermo/3D (4 cells each) |
| 30-37 | M7 constraint-driven generative engine |
| 38-45 | M8 analogue support (spectral neighbours), M9 slot |
| 46-49 | Cross-module integration (BIO lane, feature matrix, status aggregation) |
| 50-53 | Atlas Fusion / LambdaRank |
| 54-55 | GPU batching and memory management |
| 56-58 | Independent validation and ablation |
| 59-60 | MLflow, submission, audit |

## Ground rules taken from the project repository
* Ranking unit = **query** (`molecule_id`); a query may hold several spectra. Chemical identity = **`metric_key`**: IK14 after RemoveStereochemistry -> canonical tautomer -> InChIKey, RDKit pinned to 2026.03.3.
* Official metric **MRR@25**; submission = `molecule_id` + up to 25 SMILES joined by `;`, unique per `metric_key`.
* Tune only on grouped dev data; every spectrum and alias of a held-out identity is excluded from libraries and training (molecule-split).
* Track tags: `A` own, `B` sanpier stack (at most one final submission), `S` UltraMS-Search exception, `R` research-only.

## Two lines that meet in the ranker
* **Computational MS/MS line** (M1-M7). * **Biological line** `BIO1`-`BIO5` (taxonomy, enzymes, AlphaFold, metabolic network, cross-scale). `BIO1` = M3 (alias). V39 runs `BIO5-11100` (BIO1-3 on); BIO4/BIO5 stay pending.

## M8 and M9
* **M8 = analogue support through spectral neighbours in the training library** (monograph ch. 120 section 4, features `snas_w`, `snas_max`, `snas_rule`). The repository also uses "M8" for the later *automatic decision layer* (routing/abstention, `experiments/decision_layer_20261201`). That is a policy over the ranking, not a feature module, and is **not** implemented here; it needs the owner's confirmation which meaning governs.
* **M9: no definition exists** in the notebooks or the repository. It stays a pending slot with a hot-swap (`define_module`).

## Profiles
`own_only` (default): any third-party source raises `PermissionError`. `trackb_public`: Track B enters only as the ranked-list output of the verbatim public notebooks (never copied code). Several Track B components are CC BY-NC-SA 4.0 / NC.
""")

# ---------------------------------------------------------------- 2
code(r"""
# Cell 2: configuration and profile. Real data only.
import os, sys, json, hashlib, time, math, random, warnings, copy, enum, itertools, collections, re, shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable
import numpy as np, pandas as pd
from scipy import sparse

PROFILE = os.environ.get("CASMI_PROFILE", "own_only")          # own_only | trackb_public
assert PROFILE in ("own_only", "trackb_public"), PROFILE
INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
SEED = 26; random.seed(SEED); np.random.seed(SEED)
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working" if Path("/kaggle/working").exists() else "./casmi_work")); WORK.mkdir(parents=True, exist_ok=True)

CFG = dict(
    ppm_tol=10.0, ppm_hard=20.0, frag_ppm=20.0, topn_peaks=50, min_rel_int=0.005,
    fp_bits=2048, fp_radius=2, n_conf=5, ridge_lambda=1.0,
    vec_frag_width=0.5, vec_frag_max=1500.0, vec_loss_width=0.5, vec_loss_max=500.0,   # monograph ch.120 section 4.1 (M8) vector layout
    snas_k=20, snas_rule_top=200, snas_rule_tani=0.4,
    neutral_losses={"H2O": 18.010565, "NH3": 17.026549, "CO": 27.994915, "CO2": 43.989830,
                    "CH3OH": 32.026215, "HCOOH": 46.005479, "C6H10O5": 162.052824},
    soft_penalty_weight=1.0, primary_metric="mrr25", target_score=0.70,
    n_dev_queries=int(os.environ.get("CASMI_N_QUERIES", 2000)), max_candidates=200, library_max_identities=None,
    qm_method="GFN2-xTB", qm_min_gap_ev=0.5, qm_max_heavy=60, qm_budget_per_call=2000,   # QM-1: budgeted single points (expensive evidence, top-K style)
    use_trackb=False, trackb_dir=None, bio_flags="11100", cv_folds=4, inner_folds=3, pinned_rdkit="2026.03.3",
)
try:
    import rdkit
    from rdkit import Chem, RDLogger, DataStructs
    from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator, AllChem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*"); HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False
# The chemical metric is pinned. CASMI_ALLOW_RDKIT_MISMATCH=1 exists for code/unit checks only; such a run may not write a submission (cell 60).
RDKIT_PINNED_OK = HAVE_RDKIT and rdkit.__version__ == CFG["pinned_rdkit"]
assert RDKIT_PINNED_OK or os.environ.get("CASMI_ALLOW_RDKIT_MISMATCH") == "1", f"RDKit {getattr(rdkit, '__version__', None)} != pinned {CFG['pinned_rdkit']}"
print(json.dumps(dict(profile=PROFILE, rdkit=getattr(rdkit, "__version__", None), rdkit_pinned_ok=RDKIT_PINNED_OK, input=str(INPUT), work=str(WORK))))
""")

# ---------------------------------------------------------------- 3
code(r"""
# Cell 3: data contracts shared by every module. NOTE: `spec_id` in PairTable/SPECTRA is the QUERY id (molecule_id): one list per query.
class Status(enum.IntEnum):
    UNKNOWN = 0; HARD_PASS = 1; SOFT_PENALTY = 2; HARD_FAIL = 3; NOT_APPLICABLE = 4

def combine_status(stack):
    # Worst wins: HARD_FAIL > SOFT_PENALTY > HARD_PASS > UNKNOWN. UNKNOWN and NOT_APPLICABLE never fail a candidate
    # (only an applicable, justified hard FAIL removes one; missing data, uncertain adducts or failed calculations stay UNKNOWN).
    s = np.atleast_2d(np.asarray(stack)); out = np.zeros(s.shape[1], np.int8)
    for st in (Status.HARD_PASS, Status.SOFT_PENALTY, Status.HARD_FAIL): out[(s == int(st)).any(0)] = int(st)
    return out

@dataclass
class SpectrumRec:                                   # one QUERY: its spectra merged (see merge_query)
    spec_id: str; precursor_mz: float; adduct: str; mz: np.ndarray; inten: np.ndarray
    meta: dict = field(default_factory=dict)

@dataclass
class PairTable:
    spec_id: np.ndarray; mol_key: np.ndarray                      # query id, metric_key
    label: Optional[np.ndarray] = None; truth_key: Optional[np.ndarray] = None
    def __len__(self): return len(self.spec_id)
    def take(self, idx):
        idx = np.asarray(idx); g = lambda a: None if a is None else a[idx]
        return PairTable(g(self.spec_id), g(self.mol_key), g(self.label), g(self.truth_key))
    def spectra(self): return list(dict.fromkeys(self.spec_id.tolist()))

@dataclass
class ModuleResult:
    module: str; X: sparse.csr_matrix; names: List[str]
    status: np.ndarray; penalty: np.ndarray; provenance: dict = field(default_factory=dict)
    def validate(self, P):
        assert self.X.shape == (P, len(self.names)), (self.module, self.X.shape, len(self.names))
        assert self.status.shape == (P,) and self.penalty.shape == (P,)
        assert np.isfinite(self.X.data).all(), self.module + ": non-finite feature"
        assert set(np.unique(self.status)).issubset({int(s) for s in Status})
        return self

def make_result(module, dense, names, status=None, penalty=None, **prov):
    dense = np.asarray(dense, np.float32).reshape(len(dense), -1); P = dense.shape[0]
    status = np.zeros(P, np.int8) if status is None else np.asarray(status, np.int8)
    penalty = np.zeros(P, np.float32) if penalty is None else np.asarray(penalty, np.float32)
    return ModuleResult(module, sparse.csr_matrix(dense), list(names), status, penalty, prov).validate(P)

class Module:
    name = "BASE"; sources: tuple = (); defined = True
    def fit(self, pairs): return self
    def transform(self, pairs, upstream=None): raise NotImplementedError
    def feature_names(self): raise NotImplementedError
    def ablate(self, pairs):                      # neutral result with identical column layout
        return make_result(self.name, np.zeros((len(pairs), len(self.feature_names()))), self.feature_names(), ablated=True)

MODULES: Dict[str, Module] = {}
def register(mod: Module): MODULES[mod.name] = mod; return mod

PROTON = 1.007276466622; H_ATOM = 1.00782503223; ELECTRON = 0.000548579909
ADDUCTS = {"[M+H]+": (PROTON, +1), "[M+Na]+": (22.98921677, +1), "[M+K]+": (38.9631579, +1),
           "[M+NH4]+": (18.033823, +1), "[M-H]-": (-PROTON, -1), "[M+Cl]-": (34.969402 + ELECTRON, -1)}
def neutral_mass(precursor_mz, adduct): return precursor_mz - ADDUCTS[adduct][0]
def polarity(adduct): return ADDUCTS[adduct][1]
def ppm(a, b): return 1e6 * (a - b) / b
""")

# ---------------------------------------------------------------- 4
code(r"""
# Cell 4: source registry, track tags and licence gate. verified=False means "owner must confirm", not "known bad".
SOURCES = {
 "own:v39_assets":   dict(kind="own", tag="A", profiles=("own_only", "trackb_public"), license="own (zero-trust, SHA-256 manifests)", verified=True),
 "own:competition":  dict(kind="own", tag="A", profiles=("own_only", "trackb_public"), license="competition data (train.parquet, test.parquet)", verified=True),
 "public:coconut":   dict(kind="data", tag="A", profiles=("own_only", "trackb_public"), license="CC0 (source tag 'coconut_cc0_2026_11' in V39)", verified=False),
 "public:lotus":     dict(kind="data", tag="A", profiles=("own_only", "trackb_public"), license="verify (believed CC0)", verified=False),
 "public:npatlas":   dict(kind="data", tag="A", profiles=("own_only", "trackb_public"), license="verify (believed CC BY 4.0)", verified=False),
 "model:dreams":     dict(kind="model", tag="B?", profiles=("trackb_public",), license="source/weights review open (datamodel v1 section 8)", verified=False),
 "model:ultrams":    dict(kind="model", tag="S", profiles=("trackb_public",), license="UltraMS-Search exception: at most one final submission", verified=False),
 "model:fpnet":      dict(kind="model", tag="B?", profiles=("trackb_public",), license="verify", verified=False),
 "model:iceberg_glacier": dict(kind="model", tag="B?", profiles=("trackb_public",), license="verify (public inputs in Track B)", verified=False),
 "software:tblite":  dict(kind="software", tag="A", profiles=("own_only", "trackb_public"), license="tblite (GFN2-xTB), LGPL-3.0-or-later: verify; offline wheel must be attached on Kaggle", verified=False),
 "thirdparty:trackb_v66ag_stack": dict(kind="code-output", tag="B", profiles=("trackb_public",),
        license="mixed; several components CC BY-NC-SA 4.0 / NC (see Track B source registry)", verified=True,
        note="sanpier stack allowed in at most 1 of 2 final submissions (owner exception)"),
}
USED_SOURCES: set = set()
def require_source(sid):
    s = SOURCES[sid]
    if PROFILE not in s["profiles"]: raise PermissionError(f"source {sid!r} ({s['license']}) is not allowed in profile {PROFILE!r}")
    USED_SOURCES.add(sid); return s

def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()

def verify_manifest(directory, manifest_name="library_manifest.json"):
    d = Path(directory); man = json.loads((d / manifest_name).read_text())
    for name, item in man["files"].items(): assert sha256_file(d / name) == item["sha256"], f"hash mismatch: {d / name}"
    return man

require_source("own:competition")
print("allowed sources:", sorted(k for k, v in SOURCES.items() if PROFILE in v["profiles"]))
""")

# ---------------------------------------------------------------- 5
code(r"""
# Cell 5: chemistry utilities (metric identity), module test harness, REAL data loader (train.parquet + candidate catalog)
assert HAVE_RDKIT, "RDKit is required"
_TAUT = rdMolStandardize.TautomerEnumerator()
KNOWN_IDENTITIES: Dict[str, Optional[Tuple[str, str]]] = {}      # smiles -> (metric_key, canonical smiles); filled from the structure cache when present
def metric_identity(smiles):
    # Same order as the competition metric: RemoveStereochemistry -> canonical tautomer -> InChIKey[:14]
    if smiles in KNOWN_IDENTITIES: return KNOWN_IDENTITIES[smiles]
    out = None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            Chem.RemoveStereochemistry(m); m = _TAUT.Canonicalize(m); k = Chem.MolToInchiKey(m)
            if k: out = (k[:14], Chem.MolToSmiles(m, isomericSmiles=False))
    except (RuntimeError, ValueError, TypeError): out = None
    KNOWN_IDENTITIES[smiles] = out; return out

MOL: Dict[str, dict] = {}                      # metric_key -> record
def register_molecule(smiles):
    ident = metric_identity(smiles)
    if ident is None: return None
    key, canon = ident
    if key not in MOL:
        m = Chem.MolFromSmiles(canon)
        MOL[key] = dict(key=key, smiles=canon, export_smiles=smiles, mol=m, formula=rdMolDescriptors.CalcMolFormula(m), mass=Descriptors.ExactMolWt(m))
    return key

_FRAG_CACHE: Dict[str, np.ndarray] = {}
def frag_ions(key, pol):
    # Heuristic single-bond-cleavage ions (acyclic bonds): a cheap baseline, not a CFM-ID/ICEBERG replacement.
    ck = f"{key}|{pol}"
    if ck in _FRAG_CACHE: return _FRAG_CACHE[ck]
    m = MOL[key]["mol"]; masses = set()
    for b in m.GetBonds():
        if b.IsInRing(): continue
        em = Chem.RWMol(m); em.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        try:
            for f in Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True): masses.add(round(Descriptors.ExactMolWt(f), 5))
        except Exception: continue
    offs = (PROTON, -(H_ATOM + ELECTRON), -ELECTRON) if pol > 0 else (-PROTON, ELECTRON)
    arr = np.unique(np.array([f + o for f in masses for o in offs if f + o > 20.0])); _FRAG_CACHE[ck] = arr; return arr

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=CFG["fp_radius"], fpSize=CFG["fp_bits"]); _FP_CACHE: Dict[str, sparse.csr_matrix] = {}
def fp_counts(key):
    if key not in _FP_CACHE: _FP_CACHE[key] = sparse.csr_matrix(_FP_GEN.GetCountFingerprintAsNumPy(MOL[key]["mol"]).astype(np.uint16).reshape(1, -1))
    return _FP_CACHE[key]
def fp_matrix(keys): return sparse.vstack([fp_counts(k) for k in keys]).tocsr()
def tanimoto_csr(A, B):
    A = (A > 0).astype(np.float32); B = (B > 0).astype(np.float32)
    inter = (A @ B.T).toarray(); na = np.asarray(A.sum(1)); nb = np.asarray(B.sum(1)).T
    return inter / np.maximum(na + nb - inter, 1e-9)

# ---- shared spectral vector (monograph ch.120 section 4.1): sqrt-intensity fragment bins + neutral-loss bins, L2 normalised
_NF = int(CFG["vec_frag_max"] / CFG["vec_frag_width"]); _NL = int(CFG["vec_loss_max"] / CFG["vec_loss_width"]); VEC_DIM = _NF + _NL
def spec_vec_dense(mz, inten, precursor_mz):
    v = np.zeros(VEC_DIM, np.float32)
    if len(mz) == 0: return v
    it = np.sqrt(np.asarray(inten, float) / max(float(np.max(inten)), 1e-12)); mz = np.asarray(mz, float)
    fb = (mz / CFG["vec_frag_width"]).astype(int); ok = (fb < _NF) & (mz <= precursor_mz + 0.5); np.add.at(v, fb[ok], it[ok])
    lb = ((precursor_mz - mz) / CFG["vec_loss_width"]).astype(int); ok = (lb >= 0) & (lb < _NL) & (mz <= precursor_mz + 0.5); np.add.at(v, _NF + lb[ok], it[ok])
    return v

# ---- generic module self-test: shape, finiteness, determinism, ablation layout
SELFTESTS: Dict[str, dict] = {}
def run_selftest(mod, fit_pairs, test_pairs, upstream=None):
    mod = copy.deepcopy(mod).fit(fit_pairs)
    r1 = mod.transform(test_pairs, upstream); r2 = mod.transform(test_pairs, upstream); r1.validate(len(test_pairs))
    assert (r1.X != r2.X).nnz == 0, mod.name + ": non-deterministic transform"
    ab = mod.ablate(test_pairs); ab.validate(len(test_pairs)); assert ab.names == r1.names and abs(ab.X).sum() == 0
    rep = dict(module=mod.name, n_features=len(r1.names), nnz_frac=round(r1.X.nnz / max(1, r1.X.shape[0] * max(1, r1.X.shape[1])), 3),
               status_counts={Status(k).name: int(v) for k, v in zip(*np.unique(r1.status, return_counts=True))}, real_assets=r1.provenance.get("real_assets", False))
    SELFTESTS[mod.name] = rep; return rep, r1

# ---- REAL data: queries from train.parquet (grouped by metric identity) and candidate lists from the mass-window catalogue
def _find(name, required=True):
    hits = sorted(INPUT.rglob(name))
    if required and not hits: raise FileNotFoundError(f"{name!r} not found under {INPUT}. Attach the competition/own datasets (or set CASMI_INPUT); there is no synthetic fallback.")
    return hits[0] if hits else None

TRAIN_COLS = ["normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
def merge_query(qid, rows):
    # rows: spectra of one query. Neutral mass = median over spectra (as the production pipeline does); peaks max-normalised per spectrum, concatenated.
    ok = [r for r in rows if r["adduct"] in ADDUCTS]
    if not ok: return None
    nm = float(np.median([neutral_mass(r["precursor_mz"], r["adduct"]) for r in ok]))
    ad = collections.Counter(r["adduct"] for r in ok).most_common(1)[0][0]
    mz = np.concatenate([np.asarray(r["ms2_mzs"], float) for r in ok])
    it = np.concatenate([np.asarray(r["ms2_normalized_intensities"], float) / max(float(np.max(r["ms2_normalized_intensities"])), 1e-12) for r in ok])
    o = np.argsort(mz, kind="stable"); return SpectrumRec(qid, nm + ADDUCTS[ad][0], ad, mz[o], it[o], dict(n_spectra=len(ok)))

def load_real_data():
    require_source("own:competition"); train_p = _find("train.parquet"); cat_p = _find("training_candidate_catalog.parquet")
    cache = _find("*structure_cache*.parquet", required=False)
    if cache is not None:
        c = pd.read_parquet(cache, columns=["smiles", "metric_key", "canonical_smiles"])
        KNOWN_IDENTITIES.update({s: (k, cs) for s, k, cs in zip(c.smiles, c.metric_key, c.canonical_smiles)})
    df = pd.read_parquet(train_p); miss = set(TRAIN_COLS) - set(df.columns)
    if miss: raise ValueError(f"train.parquet lacks {sorted(miss)}; present: {sorted(df.columns)}")
    ids = {s: metric_identity(s) for s in df.normalized_smiles.unique()}; df["metric_key"] = df.normalized_smiles.map(lambda s: (ids[s] or (None,))[0])
    df = df[df.metric_key.notna()].reset_index(drop=True)
    rng = np.random.default_rng(SEED); keys = sorted(df.metric_key.unique()); sel = list(rng.choice(keys, size=min(CFG["n_dev_queries"], len(keys)), replace=False))
    cat = pd.read_parquet(cat_p, columns=["smiles", "mass"]).sort_values("mass").reset_index(drop=True); cm = cat.mass.to_numpy()
    spectra, rows = {}, []
    for k in sel:
        g = df[df.metric_key == k]; truth_smiles = g.normalized_smiles.iloc[0]; register_molecule(truth_smiles)
        q = merge_query(k, g.to_dict("records"))
        if q is None: continue
        spectra[k] = q; nm = neutral_mass(q.precursor_mz, q.adduct); w = nm * CFG["ppm_hard"] * 1e-6
        lo, hi = np.searchsorted(cm, nm - w), np.searchsorted(cm, nm + w); cand = {k}
        near = np.argsort(np.abs(cm[lo:hi] - nm), kind="stable")[: CFG["max_candidates"] * 3] + lo
        for sm in cat.smiles.iloc[near]:
            ck = register_molecule(sm)
            if ck is not None: cand.add(ck)
            if len(cand) >= CFG["max_candidates"]: break
        rows += [(k, c, int(c == k), k) for c in sorted(cand)]
    pdf = pd.DataFrame(rows, columns=["spec_id", "mol_key", "label", "truth_key"])
    pairs = PairTable(pdf.spec_id.values.astype(object), pdf.mol_key.values.astype(object), pdf.label.values, pdf.truth_key.values.astype(object))
    return dict(spectra=spectra, pairs=pairs, train=df, input_sha256=dict(train=sha256_file(train_p), catalog=sha256_file(cat_p)))

DATA = load_real_data()
print(f"real data: {len(DATA['spectra'])} dev queries, {len(DATA['pairs'])} candidate pairs, {len(MOL)} molecules, train rows {len(DATA['train'])}")
""")
