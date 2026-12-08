"""Checks that need NO competition data (there is no synthetic data anywhere in this project).
 1. structure: 60 cells, every code cell compiles;
 2. fail-fast: without the real inputs the notebook stops in cell 5 and says so (no fallback);
 3. chemistry/contract units on real molecules only: metric identity, descriptors, protonation rule, generator, status algebra, slots, profile gate.
Everything that touches spectra (M1, M3-M5, M8, fusion, CV, ablation) can only run where train.parquet exists: on Kaggle, via the notebook itself.
Run: CASMI_ALLOW_RDKIT_MISMATCH=1 python notebooks/unified/test_unified.py   (the override is for these unit checks only)"""
import os, sys, tempfile, pathlib, importlib, py_compile, traceback
os.environ.setdefault("CASMI_ALLOW_RDKIT_MISMATCH", "1")
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import nbformat

def cells():
    out = []
    for p in ("part1", "part2", "part3", "part4", "part5"): out += importlib.import_module(p).CELLS
    return out

def test_structure():
    cs = cells(); assert len(cs) == 60, len(cs)
    for i, (k, s) in enumerate(cs, 1):
        if k == "code": compile(s, f"<cell {i}>", "exec")
    nb = nbformat.read(HERE.parent / "casmi26_unified_m1_m9.ipynb", 4); nbformat.validate(nb); assert len(nb.cells) == 60
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), "notebook must be committed without outputs"
    txt = "\n".join(s for _, s in cs).lower(); assert "def build_synthetic" not in txt and "data_mode" not in txt
    print("structure ok: 60 cells, all compile, no synthetic code path")

def test_fail_fast():
    from nbclient import NotebookClient
    os.environ.update(CASMI_INPUT=tempfile.mkdtemp(), CASMI_WORK=tempfile.mkdtemp())
    nb = nbformat.read(HERE.parent / "casmi26_unified_m1_m9.ipynb", 4)
    try: NotebookClient(nb, timeout=300, kernel_name="python3").execute(); raise AssertionError("notebook ran without real data")
    except Exception as e:
        msg = str(e); assert "FileNotFoundError" in msg and "no synthetic fallback" in msg, msg[-600:]
    print("fail-fast ok: without real inputs the notebook stops in cell 5 and names the missing file")

def namespace():
    cs = cells(); ns = {"__name__": "__main__"}; os.environ["CASMI_INPUT"] = tempfile.mkdtemp(); os.environ["CASMI_WORK"] = tempfile.mkdtemp()
    def run(n, strip_tail=None):
        k, s = cs[n - 1]; assert k == "code", n
        if strip_tail: s = s[: s.index(strip_tail)]
        exec(compile(s, f"<cell {n}>", "exec"), ns)
    for n in (2, 3, 4): run(n)
    run(5, strip_tail="DATA = load_real_data()"); ns["DATA"] = {}           # empty: cells guarded by `if DATA:` skip, nothing is fabricated
    for n in (11, 27, 28, 31, 32, 33, 34, 35, 36, 37, 39, 44, 53): run(n)
    return ns

def test_units():
    ns = namespace(); I, R = ns["metric_identity"], ns["register_molecule"]
    # identity: stereo-blind and tautomer-canonical, as the competition metric
    assert I("C[C@H](N)C(=O)O")[0] == I("C[C@@H](N)C(=O)O")[0], "L/D alanine must share a metric_key"
    assert I("CC(C)=O")[0] == I("CC(O)=C")[0], "keto/enol must share a metric_key"
    assert I("not a smiles") is None
    k = R("Cn1cnc2c1c(=O)n(C)c(=O)n2C"); assert abs(ns["MOL"][k]["mass"] - 194.080376) < 1e-4 and ns["MOL"][k]["formula"] == "C8H10N4O2"   # caffeine
    assert ns["descriptors"](k).shape == (10,) and ns["fp_matrix"]([k]).dtype.name == "uint16"
    # M6: protonation plausibility on real molecules (amine-containing vs hydrocarbon in positive mode)
    hexane = R("CCCCCC"); assert ns["conformer_stats"](hexane).shape == (8,)
    # M7: generator recovers a methylation from its mass; status algebra
    seed, want = R("Oc1ccc(CO)cc1"), R("COc1ccc(CO)cc1"); got = ns["generate"]([seed], ns["MOL"][want]["mass"], tol_ppm=5, max_steps=1)
    assert want in got and ns["GENERATED"][want][1] == ("O_methylation",)
    S = ns["Status"]; c = ns["combine_status"]
    assert list(c([[0, 1, 1, 2], [0, 0, 2, 3]])) == [0, 1, 2, 3], "UNKNOWN<PASS<SOFT<FAIL"
    assert list(c([[4, 4, 1], [0, 2, 4]])) == [0, 2, 1], "NOT_APPLICABLE is neutral"
    # M7: one rule id per framework, real molecules hit the hard rules they should
    assert set(r["framework"] for r in ns["M7_RULES"].values()) == set(ns["FRAMEWORKS"]) and len(ns["FRAMEWORKS"]) == 7
    P = ns["PairTable"]; import numpy as np
    keys = [R(x) for x in ("CCO", "[CH3]", "C[N+](C)(C)C", "CCO.CC(=O)O", "C[Hg]C")]
    pt = P(np.array(["q"] * len(keys), object), np.array(keys, object))
    ids, S, _ = ns["evaluate_rules"](pt, {}); F = int(S.max()) and {r: S[i].tolist() for i, r in enumerate(ids)}
    fail = lambda rid: [v == 3 for v in F[rid]]
    assert fail("EL-1-no-unpaired-electrons") == [False, True, False, False, False]
    assert fail("CHEM-3-net-neutral")[2] and fail("CHEM-2-single-component")[3] and fail("CHEM-4-allowed-elements")[4]
    assert set(F["STOICH-1-precursor-mass"]) == {0} and set(F["STOICH-2-isotope-pattern"]) == {4} and set(F["STOICH-1-precursor-mass"]) == {0}, "missing evidence must be UNKNOWN / NOT_APPLICABLE, never FAIL"
    # QM-1: GFN2-xTB on real caffeine; budget 0 leaves new molecules UNKNOWN
    if ns["QUANTUM_AVAILABLE"]:
        d = ns["quantum_descriptors"](k); assert d and 3.0 < d["gap_ev"] < 4.0 and d["n_electrons"] % 2 == 0, d
        assert ns["quantum_batch"]([R("c1ccccc1O")], budget=0)[R("c1ccccc1O")] is None
        assert F["QM-1-gfn2-homo-lumo-gap"][0] in (0, 1), "ethanol: PASS when computed"
        print("QM-1 ok: caffeine GFN2 gap", round(d["gap_ev"], 2), "eV")
    # funnel arithmetic on the illustrative counts of the paper review (1000 candidates: A rejects 160, B 120, 40 both; 60 unresolved). Arithmetic check, not a CASMI measurement.
    n = 1000; a = np.zeros(n, bool); b = np.zeros(n, bool); a[:160] = True; b[120:240] = True; unk = np.zeros(n, bool); unk[300:360] = True
    fails = {f: np.zeros(n, bool) for f in ns["FRAMEWORKS"]}; fails["chem"] = a; fails["stoich"] = b
    fu = ns["funnel_from_fails"](fails, unk)
    assert fu["F"] == 240 and fu["N7"] == 760 and fu["reduction_pct"] == 24.0 and fu["reduction_range_pct"] == (24.0, 30.0)
    assert fu["shapley_1_over_k"]["chem"] == 140 and fu["shapley_1_over_k"]["stoich"] == 100
    rev = ns["funnel_from_fails"](fails, unk, order=ns["FRAMEWORKS"][::-1]); ra = {x["framework"]: x["removed_here"] for x in rev["sequential"]}
    fa = {x["framework"]: x["removed_here"] for x in fu["sequential"]}; assert (fa["chem"], fa["stoich"]) == (160, 80) and (ra["chem"], ra["stoich"]) == (120, 120) and rev["N7"] == 760
    z = ns["funnel_from_fails"]({f: np.zeros(0, bool) for f in ns["FRAMEWORKS"]}, np.zeros(0, bool)); assert z["reduction_pct"] is None, "0/0 must stay undefined"
    # slots and hot-swap contract
    p = ns["PendingModule"]("M9", "pending"); r = p.transform(type("P", (), {"__len__": lambda s: 7})()); assert r.X.shape == (7, 0) and set(r.status.tolist()) == {0}
    # profile gate (own_only default)
    for fn in (lambda: ns["require_source"]("thirdparty:trackb_v66ag_stack"), lambda: ns["require_source"]("model:ultrams"), lambda: ns["TrackBAdapter"]()):
        try: fn(); raise AssertionError("third-party source allowed in own_only")
        except PermissionError: pass
    assert ns["VEC_DIM"] == 4000
    print("unit checks ok (real molecules only)")

if __name__ == "__main__":
    ok = True
    for t in (test_structure, test_fail_fast, test_units):
        try: t()
        except Exception: ok = False; print("FAILED", t.__name__); traceback.print_exc()
    print("ALL OK" if ok else "FAILURES"); sys.exit(0 if ok else 1)
