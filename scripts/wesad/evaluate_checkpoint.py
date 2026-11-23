from math import gcd
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.signal import resample_poly

from train import ROOT, NATIVE, Model, Windows, evaluate, features


def extract(seconds, sensors, norm):
    original = {}
    folder = ROOT / "data" / "WESAD" / f"windows{seconds}"
    for path in sorted(folder.glob("S*.npz"), key=lambda p: int(p.stem[1:])):
        extracted = []
        with np.load(path) as data:
            for name, rate in sensors.items():
                native = NATIVE[name]
                signal = data[name]
                if signal.shape[1] != seconds * native or not np.isfinite(signal).all():
                    raise ValueError(f"Invalid signal: {path.stem}/{name}")
                parts = []
                for i in range(0, len(signal), 16):
                    x = signal[i:i + 16]
                    if native != rate:
                        divisor = gcd(native, rate)
                        x = resample_poly(x, rate // divisor, native // divisor, axis=1)
                    parts.append(features(x, name, rate))
                values = np.concatenate(parts)
                if norm == "causal":
                    mean = np.cumsum(values, axis=0, dtype=np.float64)
                    mean /= np.arange(1, len(values) + 1)[:, None]
                    values = (values - mean).astype(np.float32)
                extracted.append(values)
            original[path.stem] = {
                "x": extracted, "y": data["label"].copy(),
                "valid": data["label_valid"].copy(),
            }
        print(f"Loaded {path.stem}", flush=True)
    return original


def run(model, loader, device, mask):
    if mask is None:
        return evaluate(model, loader, device)
    model.eval()
    matrix = np.zeros((4, 4), dtype=int)
    with torch.no_grad():
        for x, y in loader:
            batch_mask = mask.expand(len(y), -1).to(device)
            logits = model([a.to(device) for a in x], batch_mask)
            np.add.at(matrix, (y.numpy(), logits.argmax(1).cpu().numpy()), 1)
    tp = matrix.diagonal()
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "balanced_accuracy": float((tp / np.maximum(matrix.sum(1), 1)).mean()),
        "macro_f1": float(
            (2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)).mean()
        ),
        "confusion_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir", default="wesad_features_cv30_causal",
        help="checkpoint folder name inside checkpoints/",
    )
    parser.add_argument("--split", choices=["test", "validation", "train"], default="test")
    parser.add_argument(
        "--keep", nargs="*", default=None, metavar="SENSOR",
        help="only keep these sensors on (e.g. chest_ECG wrist_BVP); default all on",
    )
    args = parser.parse_args()
    folder = ROOT / "checkpoints" / args.dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = [
        torch.load(folder / f"fold_{k}" / "best_model.pt", map_location=device,
                   weights_only=True)
        for k in range(1, 6)
    ]
    first = checkpoints[0]
    for c in checkpoints:
        if (c["sensors"], c["rates"], c["window_seconds"], c["normalization"]) != (
            first["sensors"], first["rates"], first["window_seconds"],
            first["normalization"],
        ):
            raise ValueError("Folds were trained with different settings")
    sensors = dict(zip(first["sensors"], first["rates"]))
    seconds, norm = first["window_seconds"], first["normalization"]
    print(f"Window {seconds} s, normalization {norm}, rates {sensors}")

    mask = None
    if args.keep is not None:
        unknown = set(args.keep) - set(sensors)
        if unknown:
            raise ValueError(f"Unknown sensors: {sorted(unknown)}")
        mask = torch.tensor([[s in args.keep for s in sensors]])
        print(f"Sensors on: {args.keep}")

    original = extract(seconds, sensors, norm)
    participants = []
    for fold, ckpt in enumerate(checkpoints, 1):
        records = {s: {"x": [], "y": r["y"], "valid": r["valid"]} for s, r in original.items()}
        for j, scaler in enumerate(ckpt["scalers"]):
            center = np.asarray(scaler["center"])
            scale = np.asarray(scaler["scale"])
            for s, r in original.items():
                values = np.clip((r["x"][j] - center) / scale, -5, 5).astype(np.float32)
                records[s]["x"].append(torch.from_numpy(values))
        model = Model(ckpt["dimensions"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        subjects = ckpt["splits"][args.split]
        for subject in subjects:
            loader = DataLoader(Windows(records, [subject]), batch_size=64)
            participants.append({
                "subject": subject, "fold": fold, **run(model, loader, device, mask),
            })
        print(f"Fold {fold} done: {subjects}", flush=True)

    matrix = np.sum([r["confusion_matrix"] for r in participants], axis=0)
    tp = matrix.diagonal()
    pooled = {
        "accuracy": float(tp.sum() / matrix.sum()),
        "balanced_accuracy": float((tp / np.maximum(matrix.sum(1), 1)).mean()),
        "macro_f1": float((2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)).mean()),
        "confusion_matrix": matrix.tolist(),
    }
    for r in participants:
        print(f"{r['subject']:>4} fold {r['fold']}  accuracy {r['accuracy']:.3f}")
    print(json.dumps({"split": args.split, "pooled_metrics": pooled}, indent=2))

    saved = folder / "metrics.json"
    if mask is None and args.split == "test" and saved.exists():
        reference = json.loads(saved.read_text())["pooled_metrics"]["accuracy"]
        status = "matches" if abs(reference - pooled["accuracy"]) < 1e-9 else "DIFFERS from"
        print(f"Pooled accuracy {pooled['accuracy']:.4f} {status} saved metrics.json ({reference:.4f})")


if __name__ == "__main__":
    main()
