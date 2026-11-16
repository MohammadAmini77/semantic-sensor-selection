from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[2] / "data" / "WESAD" / "windows"
subject = sys.argv[1] if len(sys.argv) > 1 else "S2"
window = int(sys.argv[2]) if len(sys.argv) > 2 else 0

with np.load(root / f"{subject}.npz") as data:
    start = data["start_seconds"][window]
    print(f"Subject: {subject}")
    print(f"Saved window: {window}, original index: {data['index'][window]}")
    print(f"Time: {start}–{start + 15} seconds")
    print(f"Majority label: {data['label'][window]}")

    for key in data.files:
        if not key.startswith(("chest_", "wrist_")):
            continue
        x = data[key][window]
        print(f"\n{key}: shape={x.shape}, dtype={x.dtype}")
        print("Min:", x.min(axis=0))
        print("Max:", x.max(axis=0))
        print("Mean:", x.mean(axis=0))
        print("Std:", x.std(axis=0))
        print("First five samples:\n", x[:5])