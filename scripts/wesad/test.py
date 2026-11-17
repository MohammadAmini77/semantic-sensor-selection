from pathlib import Path
from math import gcd
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.signal import resample_poly
import train as base

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "checkpoints" / "wesad_features_cv30_causal"


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    participants = []

    for fold in range(1, 6):
        checkpoint = torch.load(
            SOURCE / f"fold_{fold}" / "best_model.pt",
            map_location="cpu", weights_only=True,
        )
        if checkpoint["sensors"] != list(base.SENSORS):
            raise ValueError("Sensor order does not match the checkpoint")
        model = base.Model(checkpoint["dimensions"]).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        model.requires_grad_(False)
        seconds = checkpoint["window_seconds"]

        for subject in checkpoint["splits"]["test"]:
            inputs = []
            path = ROOT / "data" / "WESAD" / f"windows{seconds}" / f"{subject}.npz"
            with np.load(path) as data:
                if not np.all(np.diff(data["start_seconds"]) == seconds):
                    raise ValueError(f"Nonconsecutive windows: {subject}")

                for (name, (native, rate)), scaler in zip(
                    base.SENSORS.items(), checkpoint["scalers"]
                ):
                    signal = data[name]
                    if signal.shape[1] != seconds * native or not np.isfinite(signal).all():
                        raise ValueError(f"Invalid signal: {subject}/{name}")
                    parts = []
                    for i in range(0, len(signal), 16):
                        x = signal[i:i + 16]
                        if native != rate:
                            divisor = gcd(native, rate)
                            x = resample_poly(
                                x, rate // divisor, native // divisor, axis=1
                            )
                        parts.append(base.features(x, name, rate))
                    values = np.concatenate(parts)
                    if checkpoint["normalization"] == "causal":
                        mean = np.cumsum(values, axis=0, dtype=np.float64)
                        mean /= np.arange(1, len(values) + 1)[:, None]
                        values = (values - mean).astype(np.float32)
                    values = np.clip(
                        (values - np.asarray(scaler["center"]))
                        / np.asarray(scaler["scale"]), -5, 5,
                    ).astype(np.float32)
                    inputs.append(torch.from_numpy(values))

                records = {
                    subject: {
                        "x": inputs,
                        "y": data["label"].copy(),
                        "valid": data["label_valid"].copy(),
                    }
                }

            loader = DataLoader(base.Windows(records, [subject]), batch_size=64)
            result = {
                "subject": subject, "fold": fold,
                **base.evaluate(model, loader, device),
            }
            participants.append(result)
            print(
                f"{subject}: accuracy={result['accuracy']:.3f}, "
                f"balanced accuracy={result['balanced_accuracy']:.3f}, "
                f"macro F1={result['macro_f1']:.3f}",
                flush=True,
            )

    matrix = np.sum([r["confusion_matrix"] for r in participants], axis=0)
    tp = matrix.diagonal()
    results = {
        "participant_metrics": {
            key: {
                "mean": float(np.mean([r[key] for r in participants])),
                "std": float(np.std([r[key] for r in participants], ddof=1)),
            } for key in ["accuracy", "balanced_accuracy", "macro_f1"]
        },
        "pooled_metrics": {
            "accuracy": float(tp.sum() / matrix.sum()),
            "balanced_accuracy": float((tp / np.maximum(matrix.sum(1), 1)).mean()),
            "macro_f1": float(
                (2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)).mean()
            ),
            "confusion_matrix": matrix.tolist(),
        },
        "participants": participants,
    }
    out = ROOT / "results" / "wesad_test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()