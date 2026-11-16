from pathlib import Path
import pickle
import numpy as np

root = Path(__file__).resolve().parents[2] / "data" / "WESAD"
out = root / "windows30"
out.mkdir(exist_ok=True)
rates = {
    "chest": dict.fromkeys(["ACC", "ECG", "EMG", "EDA", "Temp", "Resp"], 700),
    "wrist": {"ACC": 32, "BVP": 64, "EDA": 4, "TEMP": 4},
}

for path in sorted(root.glob("S*/S*.pkl"), key=lambda p: int(p.stem[1:])):
    with path.open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    n = len(data["label"]) // 21000
    y = np.asarray(data["label"]).ravel()[:n * 21000].reshape(n, 21000)
    counts = np.stack([(y == i).sum(1) for i in range(8)], axis=1)
    labels = counts.argmax(1)
    labels[(counts == counts.max(1, keepdims=True)).sum(1) != 1] = -1
    windows = {
        "index": np.arange(n),
        "start_seconds": np.arange(n) * 30,
        "label": labels,
        "label_valid": np.isin(labels, [1, 2, 3, 4]),
    }
    for location, streams in rates.items():
        for sensor, rate in streams.items():
            x = np.asarray(data["signal"][location][sensor], dtype=np.float32)
            windows[f"{location}_{sensor}"] = x[:n * 30 * rate].reshape(n, 30 * rate, -1)
    np.savez(out / f"{path.stem}.npz", **windows)
    print(f"{path.stem}: {n} windows, {windows['label_valid'].sum()} valid labels")