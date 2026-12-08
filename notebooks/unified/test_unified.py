"""End-to-end checks for the unified notebook (synthetic mode). Run: python notebooks/unified/test_unified.py
Executes the real .ipynb (nbclient) under both profiles, then probes the profile gate, Track B adapter and M8/M9 slots."""
import os, sys, json, tempfile, pathlib, importlib, numpy as np
import nbformat
from nbclient import NotebookClient
HERE = pathlib.Path(__file__).resolve().parent; NB = HERE.parent / "casmi26_unified_m1_m9.ipynb"; sys.path.insert(0, str(HERE))

def execute(profile, work):
    os.environ.update(CASMI_PROFILE=profile, CASMI_WORK=str(work), MLFLOW_DISABLE_AGENT_HINT="1")
    nb = nbformat.read(NB, 4); assert len(nb.cells) == 60
    NotebookClient(nb, timeout=900, kernel_name="python3").execute()
    errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errs, errs[:1]
    return json.loads((pathlib.Path(work) / "synthetic_audit.json").read_text()), json.loads((pathlib.Path(work) / "synthetic_source_policy_report.json").read_text())

def main():
    for prof in ("own_only", "trackb_public"):
        with tempfile.TemporaryDirectory() as w:
            a, pol = execute(prof, w)
            assert a["profile"] == prof and a["scope"].startswith("SYNTHETIC") and a["target"]["verdict"] == "NOT_PROVEN"
            assert set(a["pending_modules"]) == {"M8", "M9", "BIO4", "BIO5"}, a["pending_modules"]
            assert not pol["violations"] and (prof != "own_only" or not any(k.startswith("thirdparty:") for k in pol["used"]))
            assert a["leakage"]["truth_hard_fail_fraction"] == 0.0
            print(f"[{prof}] notebook executed: 60 cells, modules={list(a['modules'])}, label_shuffle_top1={a['leakage']['label_shuffle_top1']}")
    # probes in a shared namespace (cells 1-55, no CV)
    import run_cells
    for prof in ("own_only", "trackb_public"):
        os.environ.update(CASMI_PROFILE=prof, CASMI_WORK=tempfile.mkdtemp())
        cells = run_cells.load_cells(["part1", "part2", "part3", "part4", "part5"]); stop = [i for i, (k, s) in enumerate(cells) if "LEAK = {}" in s][0]
        ns, bad = run_cells.run(cells[:stop]); assert bad is None
        if prof == "own_only":
            for fn in (lambda: ns["TrackBAdapter"](), lambda: ns["register_external_scorer"]("x", lambda s, k: 0, "model:iceberg_glacier")):
                try: fn(); raise AssertionError("third-party source allowed in own_only")
                except PermissionError: pass
            ns["CFG"]["enable_provisional_m8"] = True
            try: ns["require_source"]("public:gnps"); raise AssertionError("gnps allowed in own_only")
            except PermissionError: pass
            print("[own_only] profile gate blocks Track B, ICEBERG/GLACIER scorer and provisional GNPS adapter")
        else:   # Track B adapter with a RANDOM table (plumbing only; no truth in it)
            P = ns["DATA"]["pairs"]; rng = np.random.default_rng(0)
            import pandas as pd; df = pd.DataFrame(dict(spec_id=P.spec_id, mol_key=P.mol_key, rank=rng.integers(1, 26, len(P)))); f = pathlib.Path(tempfile.mkdtemp()) / "tb.csv"; df.to_csv(f, index=False)
            tb = ns["TrackBAdapter"].from_csv(f); ns["register"](tb); rep, _ = ns["run_selftest"](ns["MODULES"]["TB"], *ns["SPLIT"]); assert rep["n_features"] == 2
            tr, te = ns["build_fold"](*ns["SPLIT"]); assert "TB" in te.module_cols and te.module_cols["TB"]
            ns["register"](ns["M8P"]); tr, te = ns["build_fold"](*ns["SPLIT"]); assert te.module_cols["M8P"]
            assert "thirdparty:trackb_v66ag_stack" in ns["USED_SOURCES"]; print("[trackb_public] Track B adapter + provisional M8P flow through the feature matrix")
    print("ALL OK")
if __name__ == "__main__": main()
