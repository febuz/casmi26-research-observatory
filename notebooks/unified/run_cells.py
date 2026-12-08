import sys, importlib, traceback, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def load_cells(parts):
    cells = []
    for p in parts: cells += importlib.import_module(p).CELLS
    return cells
def run(cells, upto=None):
    ns = {"__name__": "__main__"}
    for i, (k, s) in enumerate(cells, 1):
        if k != "code": continue
        t = time.time()
        try: exec(compile(s, f"<cell {i}>", "exec"), ns)
        except Exception:
            print(f"--- cell {i} FAILED"); traceback.print_exc(); return ns, i
        print(f"[cell {i} ok {time.time()-t:.1f}s]")
    return ns, None
if __name__ == "__main__":
    parts = sys.argv[1:] or ["part1"]
    ns, bad = run(load_cells(parts)); sys.exit(1 if bad else 0)
