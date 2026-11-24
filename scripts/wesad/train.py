from pathlib import Path
from math import gcd
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
NATIVE = {
    "chest_ACC": 700, "chest_ECG": 700, "chest_EDA": 700,
    "chest_EMG": 700, "chest_Resp": 700, "chest_Temp": 700,
    "wrist_ACC": 32, "wrist_BVP": 64, "wrist_EDA": 4, "wrist_TEMP": 4,
}
REDUCED = {
    "chest_ACC": 50, "chest_ECG": 200, "chest_EDA": 10,
    "chest_EMG": 200, "chest_Resp": 25, "chest_Temp": 4,
}
CLASSES = ["baseline", "stress", "amusement", "meditation"]


def channel_features(x, rate, band=None):
    x = x.astype(np.float64)
    length = x.shape[1]
    t = (np.arange(length) - (length - 1) / 2) / rate
    mean, std = x.mean(1), x.std(1)
    z = x - mean[:, None]
    safe = np.maximum(std, 1e-8)
    diff = np.diff(x, axis=1) * rate
    columns = [
        mean, std, x.min(1), x.max(1), np.ptp(x, axis=1),
        *np.percentile(x, [10, 25, 50, 75, 90], axis=1),
        (z * t).sum(1) / (t ** 2).sum(),
        np.abs(diff).mean(1), diff.std(1),
        np.clip((z ** 3).mean(1) / safe ** 3, -20, 20),
        np.clip((z ** 4).mean(1) / safe ** 4 - 3, -20, 20),
    ]
    power = np.abs(np.fft.rfft(
        z * np.hanning(length), n=4 * length, axis=1
    )) ** 2
    freq = np.fft.rfftfreq(4 * length, 1 / rate)
    power[:, 0] = 0
    total = power.sum(1) + 1e-8
    edges = np.geomspace(.05, rate / 2, 7)
    for i in range(6):
        upper = freq <= edges[i + 1] if i == 5 else freq < edges[i + 1]
        columns.append(power[:, (freq >= edges[i]) & upper].sum(1) / total)
    share = power / total[:, None]
    columns.extend([
        np.log(total),
        -(share * np.log(share + 1e-8)).sum(1) / np.log(len(freq)),
        (share * freq).sum(1) / (rate / 2),
        freq[power.argmax(1)] / (rate / 2),
    ])
    if band:
        selected = (freq >= band[0]) & (freq <= band[1])
        p = power[:, selected]
        columns.extend([
            freq[selected][p.argmax(1)] * 60,
            p.max(1) / (p.sum(1) + 1e-8),
        ])
    return np.stack(columns, axis=1)


def features(x, name, rate):
    channels = [x[:, :, i] for i in range(x.shape[2])]
    kind = name.split("_")[1].lower()
    if kind == "acc":
        channels.append(np.linalg.norm(x.astype(np.float64), axis=2))
    if kind == "eda":
        signal = channels[0]
        width = min(round(5 * rate), signal.shape[1])
        padded = np.pad(
            signal, ((0, 0), (width // 2, width - 1 - width // 2)),
            mode="edge",
        )
        cumulative = np.pad(
            np.cumsum(padded, axis=1, dtype=np.float64), ((0, 0), (1, 0))
        )
        average = (cumulative[:, width:] - cumulative[:, :-width]) / width
        channels.append(signal - average)
    band = {"ecg": (.7, 3), "bvp": (.7, 3), "resp": (.1, .7)}.get(kind)
    values = np.concatenate([
        channel_features(signal, rate, band if i == 0 else None)
        for i, signal in enumerate(channels)
    ], axis=1)
    return np.nan_to_num(values, nan=0, posinf=0, neginf=0).astype(np.float32)


class Windows(Dataset):
    def __init__(self, records, subjects):
        self.records = records
        self.items = [
            (s, i) for s in subjects for i in np.flatnonzero(records[s]["valid"])
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        subject, i = self.items[index]
        record = self.records[subject]
        context = np.maximum(np.arange(i - 3, i + 1), 0)
        return [x[context] for x in record["x"]], int(record["y"][i] - 1)


class SensorEncoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(.2), nn.Linear(size, 64), nn.GELU(),
            nn.Dropout(.3), nn.Linear(64, 32), nn.LayerNorm(32),
        )

    def forward(self, x):
        if self.training:
            x = x + .1 * torch.randn_like(x)
        return self.net(x)


class MaskedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity = nn.Parameter(torch.randn(10, 32) * .02)
        self.score = nn.Sequential(nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1))
        self.mask_embedding = nn.Linear(10, 32)
        self.mix = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.LayerNorm(32))

    def forward(self, x, mask):
        x = x + self.identity
        scores = self.score(x).squeeze(-1).masked_fill(~mask[:, None], -torch.inf)
        attended = (scores.softmax(-1)[..., None] * x).sum(2)
        keep = mask[:, None, :, None].to(x.dtype)
        mean = (x * keep).sum(2) / keep.sum(2).clamp_min(1)
        fused = self.mix(torch.cat([attended, mean], -1))
        return fused + self.mask_embedding(mask.float())[:, None]


class TemporalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.dropout = nn.Dropout(.3)
        self.out = nn.Sequential(
            nn.Linear(96, 64), nn.GELU(), nn.Dropout(.3), nn.Linear(64, 4)
        )

    def forward(self, sequence):
        _, hidden = self.gru(self.dropout(sequence))
        x = torch.cat([sequence[:, -1], hidden[-1]], -1)
        return self.out(self.dropout(x))


class Model(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.encoders = nn.ModuleList([SensorEncoder(d) for d in dimensions])
        self.fusion = MaskedFusion()
        self.head = TemporalHead()

    def forward(self, inputs, mask=None):
        x = torch.stack([
            encoder(a) for encoder, a in zip(self.encoders, inputs)
        ], dim=2)
        if mask is None:
            mask = torch.ones(len(x), 10, dtype=torch.bool, device=x.device)
        return self.head(self.fusion(x, mask))


def evaluate(model, loader, device):
    model.eval()
    matrix = np.zeros((4, 4), dtype=int)
    loss = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model([a.to(device) for a in x])
            loss += nn.functional.cross_entropy(
                logits, y.to(device), reduction="sum"
            ).item()
            np.add.at(matrix, (y.numpy(), logits.argmax(1).cpu().numpy()), 1)
    tp = matrix.diagonal()
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "balanced_accuracy": float((tp / np.maximum(matrix.sum(1), 1)).mean()),
        "macro_f1": float(
            (2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)).mean()
        ),
        "log_loss": loss / int(matrix.sum()),
        "confusion_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--norm", choices=["absolute", "causal"], default="causal")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--rate", choices=["reduced", "full"], default="reduced")
    parser.add_argument("--override", nargs="*", default=[], metavar="SENSOR=HZ")
    parser.add_argument("--inner", type=int, default=0, help="cross-fitting: also train this many inner classifiers per fold")
    parser.add_argument("--inner-only", action="store_true", help="train only the inner classifiers")
    args = parser.parse_args()
    seconds = args.seconds
    rates = {} if args.rate == "full" else dict(REDUCED)
    rates.update({k: int(v) for k, v in (o.split("=") for o in args.override)})
    sensors = {n: (hz, rates.get(n, hz)) for n, hz in NATIVE.items()}
    tag = ("" if args.rate == "reduced" else "_full") + "".join(
        "_" + o.replace("_", "").replace("=", "").lower() for o in args.override
    )
    out = ROOT / "checkpoints" / f"wesad_features_cv{seconds}{tag}_{args.norm}"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    files = sorted(
        (ROOT / "data" / "WESAD" / f"windows{seconds}").glob("S*.npz"),
        key=lambda p: int(p.stem[1:]),
    )
    if len(files) != 15:
        raise ValueError("Expected 15 participant files")
    original = {}

    for path in files:
        extracted = []
        with np.load(path) as data:
            if not np.all(np.diff(data["start_seconds"]) == seconds):
                raise ValueError(f"Nonconsecutive windows: {path.stem}")
            for name, (native, rate) in sensors.items():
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
                if args.norm == "causal":
                    mean = np.cumsum(values, axis=0, dtype=np.float64)
                    mean /= np.arange(1, len(values) + 1)[:, None]
                    values = (values - mean).astype(np.float32)
                extracted.append(values)
            original[path.stem] = {
                "x": extracted, "y": data["label"].copy(),
                "valid": data["label_valid"].copy(),
            }
        print(f"Loaded {path.stem}", flush=True)

    subjects = np.random.default_rng(42).permutation(list(original))
    groups = [group.tolist() for group in np.array_split(subjects, 5)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    participants = []

    jobs = [] if args.inner_only else [(fold, None) for fold in range(5)]
    jobs += [(fold, j) for fold in range(5) for j in range(args.inner)]

    for fold, inner in jobs:
        seed = 42 + fold + (0 if inner is None else 100 * (inner + 1))
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed + 1)
        folder = out / f"fold_{fold + 1}" / ("" if inner is None else f"inner_{inner}")
        folder.mkdir(parents=True, exist_ok=True)
        splits = {
            "test": groups[fold],
            "validation": groups[(fold + 1) % 5],
            "train": [
                s for j, group in enumerate(groups)
                if j not in {fold, (fold + 1) % 5} for s in group
            ],
        }
        if inner is not None:
            held = np.array_split(splits["train"], args.inner)[inner].tolist()
            splits = {"test": held, "validation": splits["validation"],
                      "train": [s for s in splits["train"] if s not in held]}
        print(f"\nFold {fold + 1}\n{json.dumps(splits, indent=2)}", flush=True)
        records = {
            s: {"x": [], "y": r["y"], "valid": r["valid"]}
            for s, r in original.items()
        }
        scalers = []

        for j in range(10):
            x = np.concatenate([
                original[s]["x"][j][original[s]["valid"]]
                for s in splits["train"]
            ])
            center = np.median(x, axis=0)
            scale = np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)
            scale = np.where(scale < 1e-8, x.std(0), scale)
            scale = np.where(scale < 1e-8, 1, scale)
            scalers.append({"center": center.tolist(), "scale": scale.tolist()})
            for s, r in original.items():
                values = np.clip((r["x"][j] - center) / scale, -5, 5).astype(np.float32)
                records[s]["x"].append(torch.from_numpy(values))

        loaders = {
            split: DataLoader(
                Windows(records, group), batch_size=64, shuffle=split == "train"
            ) for split, group in splits.items()
        }
        dimensions = [x.shape[1] for x in next(iter(records.values()))["x"]]
        model = Model(dimensions).to(device)
        y = np.concatenate([
            records[s]["y"][records[s]["valid"]] - 1 for s in splits["train"]
        ])
        counts = np.bincount(y, minlength=4)
        if np.any(counts == 0):
            raise ValueError("Training split is missing a class")
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(
                counts.sum() / (4 * counts), dtype=torch.float32, device=device
            ),
            label_smoothing=.1,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=.5, patience=6
        )
        best, stale = (-np.inf, -np.inf), 0

        for epoch in range(1, 151):
            model.train()
            for x, y in loaders["train"]:
                mask = rng.random((len(y), 10)) >= .3
                mask[rng.random(len(y)) < .3] = True
                empty = np.flatnonzero(~mask.any(1))
                mask[empty, rng.integers(10, size=len(empty))] = True
                logits = model(
                    [a.to(device) for a in x],
                    torch.tensor(mask, device=device),
                )
                loss = criterion(logits, y.to(device))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()

            result = evaluate(model, loaders["validation"], device)
            scheduler.step(result["macro_f1"])
            score = result["macro_f1"], -result["log_loss"]
            print(
                f"Fold {fold + 1}, epoch {epoch}: "
                f"validation accuracy={result['accuracy']:.3f}, "
                f"macro F1={result['macro_f1']:.3f}", flush=True,
            )
            if score > best:
                best, stale = score, 0
                torch.save({
                    "model": model.state_dict(),
                    "dimensions": dimensions,
                    "scalers": scalers,
                    "splits": splits,
                    "sensors": list(sensors),
                    "rates": [rate for _, rate in sensors.values()],
                    "classes": CLASSES,
                    "epoch": epoch,
                    "seed": seed,
                    "window_seconds": seconds,
                    "context_windows": 4,
                    "normalization": args.norm,
                }, folder / "best_model.pt")
            else:
                stale += 1
                if stale == 25:
                    break

        checkpoint = torch.load(
            folder / "best_model.pt", map_location=device, weights_only=True
        )
        model.load_state_dict(checkpoint["model"])
        results = {
            split: evaluate(model, loader, device)
            for split, loader in loaders.items()
        }
        (folder / "metrics.json").write_text(json.dumps(results, indent=2))
        for subject in (splits["test"] if inner is None else []):
            loader = DataLoader(Windows(records, [subject]), batch_size=64)
            participants.append({
                "subject": subject, "fold": fold + 1,
                **evaluate(model, loader, device),
            })
        print(f"Fold {fold + 1} test: {json.dumps(results['test'])}", flush=True)

    if not participants:
        return
    matrix = np.sum([r["confusion_matrix"] for r in participants], axis=0)
    tp = matrix.diagonal()
    summary = {
        "normalization": args.norm,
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
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()