from pathlib import Path
from math import gcd
from time import perf_counter
import json
import numpy as np
import torch
from scipy.signal import resample_poly
import train as base

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "checkpoints" / "wesad_features_cv30_causal"
OUT = ROOT / "results" / "wesad_latency"


def statistics(values):
    return {
        "windows": len(values),
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    with torch.inference_mode():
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
            warmed = False

            for subject in checkpoint["splits"]["test"]:
                inputs = []
                with np.load(
                    ROOT / "data" / "WESAD" / "windows30" / f"{subject}.npz"
                ) as data:
                    starts = data["start_seconds"]
                    if not np.all(np.diff(starts) == 30):
                        raise ValueError(f"Nonconsecutive windows: {subject}")
                    valid = data["label_valid"].copy()

                    for (name, (native, rate)), scaler in zip(
                        base.SENSORS.items(), checkpoint["scalers"]
                    ):
                        signal = data[name]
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

                for i in np.flatnonzero(valid):
                    context = np.maximum(np.arange(i - 3, i + 1), 0)
                    x = [a[context].unsqueeze(0).to(device) for a in inputs]

                    if not warmed:
                        for _ in range(20):
                            model(x)
                        warmed = True

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed = (perf_counter() - start) * 1000

                    rows.append({
                        "fold": fold,
                        "subject": subject,
                        "start_seconds": int(starts[i]),
                        "latency_ms": elapsed,
                    })

                values = [
                    r["latency_ms"] for r in rows
                    if r["fold"] == fold and r["subject"] == subject
                ]
                print(f"{subject}: {json.dumps(statistics(values))}", flush=True)

    result = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "threads": torch.get_num_threads(),
        "batch_size": 1,
        "window_seconds": 30,
        "context_windows": 4,
        "all_sensors_on": True,
        "scope": "Model forward pass; excludes preprocessing, loading and transfers",
        "summary": statistics([r["latency_ms"] for r in rows]),
        "measurements": rows,
    }
    (OUT / "latency.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()