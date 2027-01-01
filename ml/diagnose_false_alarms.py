"""Where do the false alarms come from?  (diagnostic only: trains nothing, writes nothing)

For every false-alert episode on the test set (a service that raised an alert but never failed in that run),
record how that service is related to the service where the fault was injected:

  normal      - the run had no fault at all
  blip        - the run had a short fault that recovers and never reaches the failure line
  target      - the injected service itself (its fault never reached the failure line)
  caller      - the service calls the faulty one, directly or through others (the fault spreads UP to it)
  callee      - the faulty service calls it, directly or through others (the fault does NOT spread down)
  sibling     - shares a caller with the faulty service, but is neither above nor below it
  unrelated   - everything else

Part 2: for each model, how detection and false alarms change if the alert threshold is raised
(the training code only ever tried thresholds up to 0.9).

Run from the repo root:  python -m ml.diagnose_false_alarms
"""
import argparse, json, pathlib, sys
from collections import Counter
import numpy as np, joblib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ml.data import gen_runs, chrono_split, windows, flat, CFG, SERVICES, N
from simulator.sim import CALLS
from ml.train import early_warning

ART = pathlib.Path(__file__).parent / "artifacts"


def reachable(start, edges):
    """All services reachable from `start` by following `edges` (a dict: service -> list of services)."""
    seen, todo = set(), [start]
    while todo:
        for nxt in edges.get(todo.pop(), []):
            if nxt not in seen:
                seen.add(nxt); todo.append(nxt)
    return seen


CALLED_BY = {}                                   # reverse graph: service -> services that call it
for caller, callees in CALLS.items():
    for c in callees:
        CALLED_BY.setdefault(c, []).append(caller)


def relation(node, plan):
    if plan["kind"] in ("normal", "blip"):
        return plan["kind"]
    tgt = plan["target"]
    if node == tgt:
        return "target"
    if node in reachable(tgt, CALLED_BY):
        return "caller"
    if node in reachable(tgt, CALLS):
        return "callee"
    parents = set(CALLED_BY.get(tgt, []))
    if any(node in CALLS.get(p, []) for p in parents):
        return "sibling"
    return "unrelated"


def false_alert_episodes(runs, meta, P, V, thr):
    """List of (run index, service) that alerted at least once but never failed - same rule as ml.train.early_warning."""
    P = P.reshape(len(meta), N); alerted = set()
    for k, (ri, t) in enumerate(meta):
        for n in range(N):
            if V[k, n] and P[k, n] >= thr:
                alerted.add((ri, n))
    return [(ri, n) for (ri, n) in alerted if runs[ri]["fail_t"][n] is None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default=str(ART), help="folder with the trained models to check (default: the deployed ml/artifacts)")
    art = pathlib.Path(ap.parse_args().art)
    cfg = CFG["training"]
    runs = gen_runs(cfg["n_runs"], cfg["seed"])              # same seed as ml.train, so the same data
    _, _, te = chrono_split(runs)
    sc = json.load(open(art / "scaler.json"))                 # the scaler that was saved with the models
    Xte, Yte, Vte, mte = windows(te, sc)
    ev = json.load(open(art / "evaluation.json"))["models"]

    probs = {"random_forest": joblib.load(art / "random_forest.joblib").predict_proba(flat(Xte))[:, 1]}
    try:
        import torch
        from ml.torch_models import Net, VARIANTS, predict_torch
        for name in ("gcn", "gcn_lstm"):
            m = Net(**VARIANTS[name]); m.load_state_dict(torch.load(art / f"{name}.pt")); probs[name] = predict_torch(m, Xte).reshape(-1)
    except ImportError:
        print("PyTorch not installed: only random_forest is checked.\n")

    order = ["normal", "blip", "target", "caller", "callee", "sibling", "unrelated"]
    print(f"{'model':15s} {'total':>5s}  " + "  ".join(f"{k:>9s}" for k in order) + "   (saved total)")
    for name, p in probs.items():
        eps = false_alert_episodes(te, mte, p, Vte, ev[name]["threshold"])
        c = Counter(relation(SERVICES[n], te[ri]["plan"]) for ri, n in eps)
        print(f"{name:15s} {len(eps):5d}  " + "  ".join(f"{c[k]:9d}" for k in order) + f"   ({ev[name]['early_warning']['false_alert_episodes']})")

    print("\nThreshold sweep on the TEST set (diagnostic only - a real threshold must be chosen on validation)")
    print("detected / false-alert episodes at each threshold")
    thrs = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99]
    print(f"{'model':15s} " + " ".join(f"{t:>9.2f}" for t in thrs))
    for name, p in probs.items():
        cells = []
        for t in thrs:
            r = early_warning(te, mte, p, Yte, Vte, t)
            cells.append(f"{r['detected']:>4d}/{r['false_alert_episodes']:<4d}")
        print(f"{name:15s} " + " ".join(f"{c:>9s}" for c in cells))


if __name__ == "__main__":
    main()