"""Fair comparison WITHOUT retraining: every model gets the same false-alarm budget.

For each model saved in a run folder:
  1. choose its threshold on VALIDATION = the lowest threshold with at most `--budget` false-alert episodes
     (lowest, so it catches as many incidents as it can while staying inside the same budget as every other model);
  2. apply that threshold to the TEST set and report detections, false alarms, precision and PR-AUC.

Also reports the v1 rule (best validation F1), on a grid that is no longer capped at 0.9.

Run from the repo root:  python -m ml.evaluate_budget --art runs/pw_sqrt --budget 15
"""
import argparse, json, pathlib, sys
import numpy as np, joblib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from ml.data import gen_runs, chrono_split, windows, flat, CFG
from ml.train import early_warning

CANDIDATES = np.round(np.concatenate([np.linspace(.02, .95, 94), np.linspace(.955, .995, 9)]), 3)


def best_f1_threshold(y, p):
    return float(max(CANDIDATES, key=lambda t: precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)[2]))


def budget_threshold(runs, meta, P, Y, V, budget):
    for t in CANDIDATES:                                   # from low to high: first one inside the budget
        if early_warning(runs, meta, P, Y, V, t)["false_alert_episodes"] <= budget:
            return float(t)
    return float(CANDIDATES[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True, help="run folder with trained models, e.g. runs/pw_sqrt")
    ap.add_argument("--budget", type=int, default=15, help="max false-alert episodes allowed on validation (54 runs)")
    a = ap.parse_args(); art = pathlib.Path(a.art)

    cfg = CFG["training"]; runs = gen_runs(cfg["n_runs"], cfg["seed"]); _, va, te = chrono_split(runs)
    sc = json.load(open(art / "scaler.json"))
    Xva, Yva, Vva, mva = windows(va, sc); Xte, Yte, Vte, mte = windows(te, sc)

    preds = {}
    for name in ("logistic_regression", "random_forest"):
        m = joblib.load(art / f"{name}.joblib")
        preds[name] = (m.predict_proba(flat(Xva))[:, 1], m.predict_proba(flat(Xte))[:, 1])
    try:
        import torch
        from ml.torch_models import Net, VARIANTS, predict_torch
        for name in ("lstm", "gcn", "gcn_lstm"):
            m = Net(**VARIANTS[name]); m.load_state_dict(torch.load(art / f"{name}.pt"))
            preds[name] = (predict_torch(m, Xva).reshape(-1), predict_torch(m, Xte).reshape(-1))
    except ImportError:
        print("PyTorch not installed: neural models skipped.\n")

    yva, yte, kva, kte = Yva.reshape(-1), Yte.reshape(-1), Vva.reshape(-1), Vte.reshape(-1)
    print(f"run: {art}   budget: {a.budget} false-alert episodes on validation\n")
    print("val_false = false-alert episodes on validation (where the threshold was chosen); the rest is the TEST set")
    print(f"{'model':20s} {'rule':8s} {'thr':>6s} {'val_false':>9s} {'detected':>9s} {'false':>6s} {'prec':>6s} {'PR-AUC':>7s}")
    for name, (pv, pt) in preds.items():
        for rule, thr in (("best-F1", best_f1_threshold(yva[kva], pv[kva])),
                          ("budget", budget_threshold(va, mva, pv, Yva, Vva, a.budget))):
            ew = early_warning(te, mte, pt, Yte, Vte, thr); vf = early_warning(va, mva, pv, Yva, Vva, thr)["false_alert_episodes"]
            prec = precision_recall_fscore_support(yte[kte], pt[kte] >= thr, average="binary", zero_division=0)[0]
            print(f"{name:20s} {rule:8s} {thr:6.3f} {vf:9d} {ew['detected']:>5d}/{ew['incidents']:<3d} {ew['false_alert_episodes']:6d} "
                  f"{prec:6.3f} {average_precision_score(yte[kte], pt[kte]):7.3f}")


if __name__ == "__main__":
    main()