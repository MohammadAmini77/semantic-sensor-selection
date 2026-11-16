from pathlib import Path
from collections import Counter
import pickle
import numpy as np

root = Path(__file__).resolve().parents[2] / "data" / "WESAD"
labels = {
    0: "undefined / transition",
    1: "baseline",
    2: "stress",
    3: "amusement",
    4: "meditation",
    5: "ignore",
    6: "ignore",
    7: "ignore",
}
rates = {
    "chest": {"ACC": 700, "ECG": 700, "EDA": 700, "EMG": 700, "Resp": 700, "Temp": 700},
    "wrist": {"ACC": 32, "BVP": 64, "EDA": 4, "TEMP": 4},
}
files = sorted(root.glob("S*/S*.pkl"), key=lambda p: int(p.parent.name[1:]))
totals = Counter()

if not files:
    raise SystemExit(f"No participant files found in {root}")

print(f"Subjects: {len(files)}")
print("Participants:", ", ".join(p.parent.name for p in files))
print("Task: classification of protocol conditions, not clinical diagnoses")
print("Classification labels: 1 baseline, 2 stress, 3 amusement, 4 meditation")

for path in files:
    with path.open("rb") as f:
        data = pickle.load(f, encoding="latin1")

    y = np.asarray(data["label"]).ravel()
    counts = Counter(map(int, y))
    totals.update(counts)

    print(f"\n{path.parent.name}: {len(y) / 700 / 60:.2f} minutes")
    print("Stored keys:", ", ".join(data))
    print(f"Label segments: {1 + np.count_nonzero(y[1:] != y[:-1]) if y.size else 0}")

    for label, count in sorted(counts.items()):
        print(f"  Label {label}: {labels.get(label, 'unknown')}, {count / 700 / 60:.2f} min")

    for location, streams in data["signal"].items():
        for sensor, values in streams.items():
            x = np.asarray(values)
            hz = rates.get(location, {}).get(sensor)
            duration = f"{len(x) / hz / 60:.2f} min" if hz else "unknown duration"
            print(
                f"  {location}/{sensor}: shape={x.shape}, dtype={x.dtype}, "
                f"rate={hz} Hz, {duration}, "
                f"nonfinite={np.count_nonzero(~np.isfinite(x))}"
            )

total = sum(totals.values())
print(f"\nTotal duration: {total / 700 / 3600:.2f} hours")
print("Overall label distribution:")

for label, count in sorted(totals.items()):
    print(
        f"  {label}: {labels.get(label, 'unknown')}, "
        f"{count / 700 / 60:.2f} min, {100 * count / total:.2f}%"
    )

print("\nRates are documented acquisition rates; durations do not verify synchronization.")
print("Array dtype does not establish ADC resolution.")
print("Sensor energy consumption is not provided by these signal arrays.")