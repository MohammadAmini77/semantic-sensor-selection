"""Closed-loop test of the trained RL selector against reading all sensors in every window.

For every delta the greedy history-only policy (checkpoints/.../delta_x/fold_k/best_policy.pt) is replayed on the test
participants of every fold (pooled over folds), and so is the all-on policy. Reported per delta:
  accuracy      selector, all-on, and the paired difference (pp) with a participant bootstrap interval
  saving        1 - (sensors read) / (sensors read by all-on), i.e. the share of sensor readings saved
  audit loss    mean log2 q_all(y) - log2 q_agent(y) per audited window (unclipped), where q_all is the true all-on
                trajectory (every sensor read in every window)
  above delta   share of audited windows whose audit loss exceeds delta
  read rate     share of windows in which each sensor is read
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
import train as base
from train_rl import (BatchReplay, StackedClassifier, Actor, load_classifier, class_prior, sha256, extract,
                      BITS, COST, POWERS, ALL)

ROOT = base.ROOT


def replay(model, cp, records, prior, device, policy=None, allow_idle=False, sample=False):
    """Replay the participants `records` together (one classifier). policy=None -> read all sensors every window."""
    B = len(records)
    stack = StackedClassifier([model], device)
    env = BatchReplay(stack, [cp], np.zeros(B, np.int64), records, [prior] * B, device)
    tally = [dict(audited=0, correct=0, paid=0, windows=0, reads=np.zeros(10), q=np.zeros((len(r["starts"]), 4))) for r in records]
    for t in range(env.T):
        idx = env.active(t)
        if policy is None:
            codes = np.full(len(idx), ALL, np.int64)
        else:
            x = env.features(t, idx)
            with torch.no_grad():
                logits = policy(torch.from_numpy(x).to(device))
            bits = torch.bernoulli(torch.sigmoid(logits)) if sample else (logits > 0).float()
            off = (bits.sum(1) == 0).nonzero(as_tuple=True)[0]      # never all-off, as in training
            if not allow_idle:
                bits[off, logits[off].argmax(1)] = 1.
            codes = (bits.cpu().numpy().astype(np.int64) * POWERS).sum(1)
        out = env.step(t, idx, codes, need_all=False)
        valid = env.valid[idx, t]
        label = np.where(valid, env.label[idx, t], 0)
        for a, b in enumerate(idx):
            r = tally[b]
            r["paid"] += COST[codes[a]]
            r["windows"] += 1
            r["reads"] += BITS[codes[a]]
            r["q"][t] = out["current"][a]
            if valid[a]:
                r["audited"] += 1
                r["correct"] += int(out["current"][a].argmax() == label[a])
    return tally


def bootstrap(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classifiers", type=Path, default=ROOT / "checkpoints/wesad_features_cv30_causal")
    p.add_argument("--policies", type=Path, default=ROOT / "checkpoints/wesad_rl")
    p.add_argument("--features", type=Path, default=ROOT / "results/wesad_predictor_dataset_fixed_reference")
    p.add_argument("--out", type=Path, default=ROOT / "results/wesad_rl_eval")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--deltas", type=float, nargs="+", default=[.05, .1, .15, .2])
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--eval-mode", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--samples", type=int, default=5, help="replays averaged in sample mode")
    args = p.parse_args()
    device = torch.device("cuda" if args.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    records = extract(args.features)
    rows, reference = [], {}
    for k in args.folds:
        path = args.classifiers / f"fold_{k}/best_model.pt"
        cp, model = load_classifier(path)
        model.to(device)
        digest = sha256(path)
        prior = class_prior(records, cp["splits"]["train"])
        subjects = cp["splits"][args.split]
        recs = [records[s] for s in subjects]
        reference[k] = replay(model, cp, recs, prior, device)
        for delta in args.deltas:
            saved = torch.load(args.policies / f"delta_{delta:g}/fold_{k}/best_policy.pt", weights_only=False, map_location="cpu")
            if saved["splits"] != cp["splits"] or saved["classifier_sha256"] != digest:
                raise ValueError("Policy was trained against a different classifier or split")
            net = Actor(saved["feature_dim"], saved["hidden"])
            net.load_state_dict(saved["model"])
            net.to(device).eval().requires_grad_(False)
            sample = args.eval_mode == "sample"
            allow_idle = saved.get("allow_idle", False)
            tallies = [replay(model, cp, recs, prior, device, net, allow_idle, sample) for _ in range(args.samples if sample else 1)]
            for i, (s, rec, ref) in enumerate(zip(subjects, recs, reference[k])):
                valid = rec["valid"].astype(bool)
                y = (rec["label"] - 1)[valid]
                w = np.flatnonzero(valid)
                parts = []
                for tally in tallies:
                    r = tally[i]
                    gap = np.log2(np.maximum(ref["q"][w, y], 1e-7)) - np.log2(np.maximum(r["q"][w, y], 1e-7))
                    parts.append(dict(correct=r["correct"], paid=float(r["paid"]), loss=float(gap.sum()),
                                      above=int((gap > delta + 1e-6).sum()), reads=r["reads"]))
                mean = lambda key: np.mean([q[key] for q in parts], 0)
                rows.append(dict(subject=s, fold=k, delta=delta, audited=tallies[0][i]["audited"], correct=float(mean("correct")),
                                 correct_all_on=ref["correct"], paid=float(mean("paid")), paid_all_on=float(ref["paid"]),
                                 loss=float(mean("loss")), above=float(mean("above")), reads=mean("reads").tolist(),
                                 windows=tallies[0][i]["windows"]))
        print(f"fold {k} done", flush=True)
    (args.out / "rows.json").write_text(json.dumps(rows, indent=2))
    n = len({r["subject"] for r in rows})
    print(f"\nSelector against all-on, {n} {args.split} participants")
    print(f"{'delta':>6} {'accuracy':>9} {'all-on':>8} {'diff pp [95% CI]':>24} {'saving':>8} {'audit loss':>11} {'above delta':>12}")
    for delta in args.deltas:
        sel = sorted([r for r in rows if r["delta"] == delta], key=lambda r: (r["fold"], r["subject"]))
        V = sum(r["audited"] for r in sel)
        acc = sum(r["correct"] for r in sel) / V
        acc_all = sum(r["correct_all_on"] for r in sel) / V
        d = np.array([(r["correct"] - r["correct_all_on"]) / r["audited"] for r in sel]) * 100
        lo, hi = bootstrap(d)
        saving = 1 - sum(r["paid"] for r in sel) / sum(r["paid_all_on"] for r in sel)
        loss = sum(r["loss"] for r in sel) / V
        above = sum(r["above"] for r in sel) / V
        print(f"{delta:>6g} {acc:>9.4f} {acc_all:>8.4f} {d.mean():>+8.2f} [{lo:+.2f}, {hi:+.2f}] {100 * saving:>7.1f}% "
              f"{loss:>11.3f} {100 * above:>11.1f}%")
    for delta in args.deltas:
        sel = [r for r in rows if r["delta"] == delta]
        rate = np.sum([r["reads"] for r in sel], 0) / sum(r["windows"] for r in sel)
        print(f"read rate per sensor at delta {delta:g}: " + ", ".join(f"{n_} {100 * v:.0f}%" for n_, v in zip(base.NATIVE, rate)))


if __name__ == "__main__":
    main()
