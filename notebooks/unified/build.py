"""Assemble casmi26_unified_m1_m9.ipynb from part1..part5 (60 cells). Usage: python build.py"""
import importlib, re, sys, json, os
import nbformat
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
cells = []
for p in ("part1", "part2", "part3", "part4", "part5"): cells += importlib.import_module(p).CELLS
assert len(cells) == 60, f"expected 60 cells, got {len(cells)}"
nb = nbformat.v4.new_notebook(); nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
nb.metadata["casmi26"] = dict(architecture="M1-M9 + BIO lane", cells=60, default_profile="own_only")
for i, (kind, src) in enumerate(cells, 1):
    if kind == "code": src = re.sub(r"^# Cell \d+:", f"# Cell {i}:", src, count=1)      # keep the cell numbers truthful
    nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
nbformat.validate(nb)
out = os.path.join(here, "..", "casmi26_unified_m1_m9.ipynb"); nbformat.write(nb, out); print("wrote", os.path.normpath(out), len(nb.cells), "cells")
