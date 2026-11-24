
from math import gcd
from pathlib import Path
from scipy.signal import resample_poly
from torch import nn
from torch.distributions import Bernoulli
from torch.nn import functional as F
import argparse
import hashlib
import json
import math
import numpy as np
import torch
import train as base   


ROOT = base.ROOT
SECONDS = 30     
CONTEXT = 4       
SENSORS = {n: (hz, base.REDUCED.get(n, hz)) for n, hz in base.NATIVE.items()}


def load_classifier(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = base.Model(checkpoint["dimensions"])
    model.load_state_dict(checkpoint["model"])
    model.eval().requires_grad_(False)
    return checkpoint, model


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def class_prior(records, subjects):
    labels = np.concatenate([records[s]["label"][records[s]["valid"]] - 1 for s in subjects])
    prior = np.bincount(labels, minlength=4).astype(np.float32)
    return prior / prior.sum()


def extract(out):
    folder = out / "features"
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    paths = sorted((ROOT / "data/WESAD" / f"windows{SECONDS}").glob("S*.npz"), key=lambda p: int(p.stem[1:]))
    if not paths:
        raise FileNotFoundError("No participant windows found")
    for path in paths:
        cache = folder / path.name
        if not cache.exists():
            with np.load(path) as data:
                starts = data["start_seconds"].copy()
                if not np.all(np.diff(starts) == SECONDS):
                    raise ValueError(f"Nonconsecutive windows: {path.stem}")
                values = {"label": data["label"].copy(), "valid": data["label_valid"].copy(), "starts": starts}
                for name, (native, rate) in SENSORS.items():
                    parts = []
                    for i in range(0, len(starts), 16):
                        x = data[name][i:i + 16]
                        if native != rate:
                            divisor = gcd(native, rate)
                            x = resample_poly(x, rate // divisor, native // divisor, axis=1)
                        parts.append(base.features(x, name, rate))
                    values[name] = np.concatenate(parts)
                np.savez_compressed(cache, **values)
        with np.load(cache) as data:
            records[path.stem] = {key: data[key].copy() for key in data.files}
        print(f"Loaded {path.stem}", flush=True)
    return records


# ---- RL ----
BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(bool)


def _linear(x, w, b):
    if x.dim() == 2:
        return torch.einsum("ni,noi->no", x, w) + b
    return torch.einsum("nsi,noi->nso", x, w) + b[:, None]


def _layer_norm(x, weight, bias, eps=1e-5):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    y = (x - mean) / torch.sqrt(var + eps)
    shape = (weight.shape[0],) + (1,) * (x.dim() - 2) + (weight.shape[-1],)
    return y * weight.view(shape) + bias.view(shape)


class StackedClassifier:
    def __init__(self, models, device):
        self.device = torch.device(device)
        self.size = len(models)

        def stack(fn):
            return torch.stack([fn(m).detach().cpu() for m in models]).to(self.device)

        self.encoders = []
        for j in range(10):
            self.encoders.append({
                "w1": stack(lambda m: m.encoders[j].net[1].weight), "b1": stack(lambda m: m.encoders[j].net[1].bias),
                "w2": stack(lambda m: m.encoders[j].net[4].weight), "b2": stack(lambda m: m.encoders[j].net[4].bias),
                "lw": stack(lambda m: m.encoders[j].net[5].weight), "lb": stack(lambda m: m.encoders[j].net[5].bias),
            })
        f = lambda m: m.fusion
        self.identity = stack(lambda m: f(m).identity)
        self.sw1, self.sb1 = stack(lambda m: f(m).score[0].weight), stack(lambda m: f(m).score[0].bias)
        self.sw2, self.sb2 = stack(lambda m: f(m).score[2].weight), stack(lambda m: f(m).score[2].bias)
        self.ew, self.eb = stack(lambda m: f(m).mask_embedding.weight), stack(lambda m: f(m).mask_embedding.bias)
        self.mw, self.mb = stack(lambda m: f(m).mix[0].weight), stack(lambda m: f(m).mix[0].bias)
        self.mlw, self.mlb = stack(lambda m: f(m).mix[2].weight), stack(lambda m: f(m).mix[2].bias)
        h = lambda m: m.head
        self.wih, self.whh = stack(lambda m: h(m).gru.weight_ih_l0), stack(lambda m: h(m).gru.weight_hh_l0)
        self.bih, self.bhh = stack(lambda m: h(m).gru.bias_ih_l0), stack(lambda m: h(m).gru.bias_hh_l0)
        self.ow1, self.ob1 = stack(lambda m: h(m).out[0].weight), stack(lambda m: h(m).out[0].bias)
        self.ow2, self.ob2 = stack(lambda m: h(m).out[3].weight), stack(lambda m: h(m).out[3].bias)

    def encode(self, j, x, midx):
        p = self.encoders[j]
        h = F.gelu(_linear(x, p["w1"][midx], p["b1"][midx]))
        h = _linear(h, p["w2"][midx], p["b2"][midx])
        return _layer_norm(h, p["lw"][midx], p["lb"][midx])

    def fuse(self, enc, mask, midx):
        x = enc + self.identity[midx]
        s = _linear(torch.tanh(_linear(x, self.sw1[midx], self.sb1[midx])), self.sw2[midx], self.sb2[midx]).squeeze(-1)
        s = s.masked_fill(~mask, -torch.inf).softmax(-1)
        attended = (s[..., None] * x).sum(1)
        keep = mask[..., None].to(x.dtype)
        mean = (x * keep).sum(1) / keep.sum(1).clamp_min(1)
        mixed = F.gelu(_linear(torch.cat([attended, mean], -1), self.mw[midx], self.mb[midx]))
        mixed = _layer_norm(mixed, self.mlw[midx], self.mlb[midx])
        return mixed + _linear(mask.float(), self.ew[midx], self.eb[midx])

    def head(self, sequence, midx, ages=None):

        wih, whh, bih, bhh = self.wih[midx], self.whh[midx], self.bih[midx], self.bhh[midx]
        skip = wih.shape[-1] == sequence.shape[-1] + 1
        if skip and ages is None:
            raise ValueError("Skip-aware classifier needs frame ages")
        agef = torch.log1p(ages.clamp(0, 60)) / math.log(61) if skip else None
        hidden = torch.zeros(sequence.shape[0], whh.shape[-1], device=sequence.device)
        n = hidden.shape[-1]
        for t in range(sequence.shape[1]):
            step = torch.cat([sequence[:, t], agef[:, t, None]], -1) if skip else sequence[:, t]
            gi = _linear(step, wih, bih)
            gh = _linear(hidden, whh, bhh)
            r = torch.sigmoid(gi[:, :n] + gh[:, :n])
            z = torch.sigmoid(gi[:, n:2 * n] + gh[:, n:2 * n])
            c = torch.tanh(gi[:, 2 * n:] + r * gh[:, 2 * n:])
            hidden = (1 - z) * c + z * hidden
        x = F.gelu(_linear(torch.cat([sequence[:, -1], hidden], -1), self.ow1[midx], self.ob1[midx]))
        return _linear(x, self.ow2[midx], self.ob2[midx])


class StackedPolicy(nn.Module):

    def __init__(self, policies, device):
        super().__init__()
        self.size = len(policies)
        for name in policies[0].state_dict():
            tensor = torch.stack([p.state_dict()[name] for p in policies]).to(device)
            self.register_parameter(name.replace(".", "_"), nn.Parameter(tensor))
        self.names = list(policies[0].state_dict())

    def get(self, name, ridx):
        return getattr(self, name.replace(".", "_"))[ridx]

    def forward(self, x, ridx):
        def mlp(prefix, out):
            h = torch.tanh(_linear(x, self.get(f"{prefix}.body.0.weight", ridx), self.get(f"{prefix}.body.0.bias", ridx)))
            h = torch.tanh(_linear(h, self.get(f"{prefix}.body.2.weight", ridx), self.get(f"{prefix}.body.2.bias", ridx)))
            return _linear(h, self.get(f"{prefix}.head.weight", ridx), self.get(f"{prefix}.head.bias", ridx))
        return mlp("actor", 10), mlp("critic", 1).squeeze(-1)

    def group(self, prefix):
        return [getattr(self, n.replace(".", "_")) for n in self.names if n.startswith(prefix + ".")]

    def state(self, r, prefix="actor"):
        return {name[len(prefix) + 1:]: getattr(self, name.replace(".", "_"))[r].detach().cpu().clone()
                for name in self.names if name.startswith(prefix + ".")}


ALL = 1023
MAX_AGE = 256     # age features are log1p(age in windows) / log1p(MAX_AGE)


class BatchReplay:
    def __init__(self, stack, cps, model_index, records, priors, device="cpu"):
        self.device = torch.device(device)
        self.stack = stack
        self.records = records
        self.names = cps[0]["sensors"]
        dims = cps[0]["dimensions"]
        B = len(records)
        self.B = B
        self.model_index = np.asarray(model_index, np.int64)
        self.midx = torch.from_numpy(self.model_index).to(self.device)
        self.lengths = np.array([len(r["starts"]) for r in records])
        self.T = int(self.lengths.max())
        self.belief = np.stack(priors).astype(np.float32)
        self.previous = np.zeros((B, 10), bool)
        self.seen = np.zeros((B, 10), bool)
        self.last = np.zeros((B, 10), np.int64)     # window index of the last read of each sensor
        self.sums = [np.zeros((B, d), np.float64) for d in dims]
        self.counts = np.zeros((B, 10), np.int64)
        self.ctx = torch.zeros(B, CONTEXT - 1, 32, device=self.device)
        self.ctx_idx = np.zeros((B, CONTEXT - 1), np.int64)   # window index at which each stored frame was read
        self.has = np.zeros(B, bool)
        causal = {cp["normalization"] == "causal" for cp in cps}
        if len(causal) != 1:
            raise ValueError("Mixed normalization across classifiers")
        self.causal = causal.pop()
        self.center = [np.stack([np.asarray(cps[m]["scalers"][j]["center"], np.float64) for m in self.model_index])
                       for j in range(10)]
        self.scale = [np.stack([np.asarray(cps[m]["scalers"][j]["scale"], np.float64) for m in self.model_index])
                      for j in range(10)]
        self.raw = []
        for j, name in enumerate(self.names):
            array = np.zeros((B, self.T, dims[j]), np.float64)
            for i, r in enumerate(records):
                array[i, :len(r[name])] = r[name]
            self.raw.append(array)
        self.starts = np.zeros((B, self.T))
        self.valid = np.zeros((B, self.T), bool)
        self.label = np.zeros((B, self.T), np.int64)
        for i, r in enumerate(records):
            n = len(r["starts"])
            self.starts[i, :n] = r["starts"]
            self.valid[i, :n] = r["valid"]
            self.label[i, :n] = r["label"] - 1
        self.bits = torch.from_numpy(BITS).to(self.device)

    def active(self, t):
        return np.flatnonzero(self.lengths > t)

    def features(self, t, idx):
        ages = np.where(self.seen[idx], t - self.last[idx], t + 1)     # age = t - u(t), never read: u = -1
        belief = self.belief[idx]
        entropy = -(belief * np.log(np.maximum(belief, 1e-6))).sum(1) / np.log(4)
        return np.concatenate([
            belief, entropy[:, None], self.previous[idx].astype(np.float32),
            (np.log1p(ages) / np.log1p(MAX_AGE)).astype(np.float32),
        ], 1).astype(np.float32)

    @torch.inference_mode()
    def step(self, t, idx, codes, need_all=True):

        A = len(idx)
        codes = np.asarray(codes, np.int64)
        raw, encoded = [], []
        idx_t = torch.from_numpy(idx).to(self.device)
        midx = self.midx[idx_t]
        for j in range(10):
            x = self.raw[j][idx, t]
            raw.append(x)
            if self.causal:
                x = x - (self.sums[j][idx] + x) / (self.counts[idx, j][:, None] + 1)
            x = np.clip((x - self.center[j][idx]) / self.scale[j][idx], -5, 5).astype(np.float32)
            encoded.append(self.stack.encode(j, torch.from_numpy(x).to(self.device), midx))
        enc = torch.stack(encoded, 1)
        rows = np.concatenate([np.where(codes > 0, codes, ALL), np.full(A, ALL)]) if need_all \
            else np.where(codes > 0, codes, ALL)
        reps = 2 if need_all else 1
        masks = self.bits[torch.from_numpy(rows).to(self.device)]
        mrows = midx.repeat(reps)
        fused = self.stack.fuse(enc.repeat(reps, 1, 1), masks, mrows)
        ctx = self.ctx[idx_t]
        has = torch.from_numpy(self.has[idx]).to(self.device).repeat(reps)
        sequence = torch.cat([ctx.repeat(reps, 1, 1), fused[:, None]], 1)
        sequence = torch.where(has[:, None, None], sequence, fused[:, None].expand(-1, CONTEXT, -1))
        ages = np.concatenate([t - self.ctx_idx[idx], np.zeros((A, 1), np.int64)], 1).astype(np.float32)
        ages[~self.has[idx]] = 0
        ages = torch.from_numpy(ages).to(self.device).repeat(reps, 1)
        q = self.stack.head(sequence, mrows, ages).softmax(-1).cpu().numpy()
        update = codes > 0
        current = np.where(update[:, None], q[:A], self.belief[idx])

        bits = BITS[codes]
        for j in range(10):
            sel = update & bits[:, j]
            if sel.any():
                self.sums[j][idx[sel]] += raw[j][sel]
                self.counts[idx[sel], j] += 1
        self.last[idx] = np.where(bits & update[:, None], t, self.last[idx])
        self.seen[idx] = self.seen[idx] | (bits & update[:, None])
        self.belief[idx] = current
        fresh_frame = fused[:A]
        first = torch.from_numpy(~self.has[idx] & update).to(self.device)
        moved = torch.cat([ctx[:, 1:], fresh_frame[:, None]], 1)
        moved = torch.where(first[:, None, None], fresh_frame[:, None].expand(-1, CONTEXT - 1, -1), moved)
        moved = torch.where(torch.from_numpy(update).to(self.device)[:, None, None], moved, ctx)
        self.ctx[idx_t] = moved
        shifted = np.concatenate([self.ctx_idx[idx][:, 1:], np.full((A, 1), t)], 1)
        shifted = np.where((~self.has[idx] & update)[:, None], t, shifted)
        self.ctx_idx[idx] = np.where(update[:, None], shifted, self.ctx_idx[idx])
        self.has[idx] = self.has[idx] | update
        self.previous[idx] = bits
        return dict(current=current, full=q[A:] if need_all else None)


POWERS = 1 << np.arange(10)
COST = 10. * (BITS @ np.full(10, .1))       


FEATURES = 25


class Actor(nn.Module):

    def __init__(self, dim=FEATURES, hidden=64, initial_on=2.):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, 10)
        with torch.no_grad():
            self.head.weight.mul_(.01)
            self.head.bias.fill_(initial_on)  

    def forward(self, x):
        return self.head(self.body(x))


class Critic(nn.Module):

    def __init__(self, dim=FEATURES, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


class Policy(nn.Module):

    def __init__(self, dim=FEATURES, hidden=64, initial_on=2.):
        super().__init__()
        self.actor = Actor(dim, hidden, initial_on)
        self.critic = Critic(dim, hidden)

    def forward(self, x):
        return self.actor(x), self.critic(x)


def classifiers(args, records, fold):
    path = args.classifiers / f"fold_{fold}/best_model.pt"
    checkpoint, model = load_classifier(path)
    splits = checkpoint["splits"]
    if [len(splits[s]) for s in ["train", "validation", "test"]] != [9, 3, 3]:
        raise ValueError("Expected 9/3/3 participant split")
    prior = class_prior(records, splits["train"])
    inner = {}
    if args.crossfit:
        for j in range(3):
            cp_j, model_j = load_classifier(args.classifiers / f"fold_{fold}/inner_{j}/best_model.pt")
            prior_j = class_prior(records, cp_j["splits"]["train"])
            for s in cp_j["splits"]["test"]:
                inner[s] = (cp_j, model_j, prior_j)
        if set(inner) != set(splits["train"]):
            raise ValueError("Inner classifiers do not cover the training participants of this fold")
    return checkpoint, path, lambda subject: inner.get(subject, (checkpoint, model, prior))


class Registry:

    def __init__(self):
        self.models, self.cps, self.index = [], [], {}

    def add(self, cp, model):
        if id(model) not in self.index:
            self.index[id(model)] = len(self.models)
            self.models.append(model)
            self.cps.append(cp)
        return self.index[id(model)]


def make_spec(runs, folds_info, split, records, registry):
    run, midx, recs, priors = [], [], [], []
    for r, (fold, _) in enumerate(runs):
        info = folds_info[fold]
        for subject in info["splits"][split]:
            cp, model, prior = info["get"](subject)
            run.append(r)
            midx.append(registry.add(cp, model))
            recs.append(records[subject])
            priors.append(prior)
    return dict(run=np.array(run), midx=np.array(midx), records=recs, priors=priors)


def sufficiency_loss(current, full, label):
    rows = np.arange(len(current))
    return np.log2(np.maximum(full[rows, label], 1e-7)) - np.log2(np.maximum(current[rows, label], 1e-7))


def trajectory_reference(stack, registry, spec, device):
    env = BatchReplay(stack, registry.cps, spec["midx"], spec["records"], spec["priors"], device)
    ref = np.zeros((env.B, env.T, 4), np.float32)
    for t in range(env.T):
        idx = env.active(t)
        ref[idx, t] = env.step(t, idx, np.full(len(idx), ALL, np.int64), need_all=False)["current"]
    return ref


def rollout(policies, stack, registry, spec, greedy, args, device, fixed=None):
    env = BatchReplay(stack, registry.cps, spec["midx"], spec["records"], spec["priors"], device)
    E, T = env.B, env.T
    run_t = torch.from_numpy(spec["run"]).to(device)
    buf = dict(obs=np.zeros((T, E, FEATURES), np.float32), act=np.zeros((T, E, 10), np.float32),
               logp=np.zeros((T, E), np.float32), val=np.zeros((T, E), np.float32),
               cost=np.zeros((T, E), np.float32), loss=np.zeros((T, E), np.float32), alive=np.zeros((T, E), bool),
               audited=np.zeros(E), correct=np.zeros(E), correct_all=np.zeros(E))
    for t in range(T):
        idx = env.active(t)
        x = env.features(t, idx)
        with torch.no_grad():
            logits, value = policies(torch.from_numpy(x).to(device), run_t[torch.from_numpy(idx).to(device)])
            if fixed is not None:
                rr = spec["run"][idx]
                c = np.where(t % fixed["period"][rr] == 0, fixed["code"][rr], 0)
                bits = torch.from_numpy(BITS[c].astype(np.float32)).to(device)
            elif greedy:
                bits = (logits > 0).float()
            else:
                bits = torch.bernoulli(torch.sigmoid(logits))
            off = (bits.sum(1) == 0).nonzero(as_tuple=True)[0]  
            if not args.allow_idle:
                bits[off, logits[off].argmax(1)] = 1.
            logp = Bernoulli(logits=logits).log_prob(bits).sum(-1)
        bits_np = bits.cpu().numpy()
        codes = (bits_np.astype(np.int64) * POWERS).sum(1)
        out = env.step(t, idx, codes, need_all=False)
        valid = env.valid[idx, t]
        label = np.where(valid, env.label[idx, t], 0)
        current, full = out["current"], spec["ref"][idx, t]
        l = np.clip(sufficiency_loss(current, full, label), 0., args.loss_clip) * valid
        buf["obs"][t, idx] = x
        buf["act"][t, idx] = bits_np
        buf["logp"][t, idx] = logp.cpu().numpy()
        buf["val"][t, idx] = value.cpu().numpy()
        buf["cost"][t, idx] = COST[codes]
        buf["loss"][t, idx] = l
        buf["alive"][t, idx] = True
        buf["audited"][idx] += valid
        buf["correct"][idx] += (current.argmax(1) == label) & valid
        buf["correct_all"][idx] += (full.argmax(1) == label) & valid
    return buf


def run_stats(buf, spec, R):
    def total(v):
        return np.bincount(spec["run"], weights=v, minlength=R)
    n = np.maximum(total(buf["audited"]), 1)
    return dict(accuracy=total(buf["correct"]) / n, accuracy_all_on=total(buf["correct_all"]) / n,
                cost_fraction=total(buf["cost"].sum(0)) / (10 * total(buf["alive"].sum(0))),
                mean_loss=total(buf["loss"].sum(0)) / n)


def gae(buf, lam_env, gamma, lam_gae):
    reward = -buf["cost"] / 10. - lam_env[None] * buf["loss"]
    alive, val = buf["alive"], buf["val"]
    T, B = reward.shape
    advantage = np.zeros_like(reward)
    running = np.zeros(B, np.float32)
    for t in reversed(range(T)):
        following = alive[t + 1] if t + 1 < T else np.zeros(B, bool)
        next_value = np.where(following, val[t + 1], 0.) if t + 1 < T else np.zeros(B)
        running = reward[t] + gamma * next_value - val[t] + gamma * lam_gae * running * following
        advantage[t] = running * alive[t]
    return advantage, advantage + val


def ppo_update(policies, optimizers, buf, spec, lam, args, device, train_actor=True):
    R = policies.size
    if not train_actor:
        optimizers = optimizers[1:]
    adv, ret = gae(buf, lam[spec["run"]], args.gamma, args.gae)
    keep = buf["alive"]
    rid_np = np.broadcast_to(spec["run"][None], keep.shape)[keep]
    adv_np, ret_np = adv[keep].astype(np.float32), ret[keep].astype(np.float32)
    for r in range(R):
        m = rid_np == r
        adv_np[m] = (adv_np[m] - adv_np[m].mean()) / (adv_np[m].std() + 1e-8)
    obs, act, old, adv_t, ret_t, rid = [torch.from_numpy(np.ascontiguousarray(v)).to(device) for v in
                                        (buf["obs"][keep], buf["act"][keep], buf["logp"][keep], adv_np, ret_np, rid_np)]
    members = [torch.from_numpy(np.flatnonzero(rid_np == r)).to(device) for r in range(R)]
    chunks = [max(1, -(-len(m) // args.minibatch)) for m in members]
    for _ in range(args.ppo_epochs):
        orders = [m[torch.randperm(len(m), device=device)] for m in members]
        for k in range(max(chunks)):
            ix = torch.cat([orders[r][(k % chunks[r]) * args.minibatch:((k % chunks[r]) + 1) * args.minibatch]
                            for r in range(R)])
            logits, value = policies(obs[ix], rid[ix])
            dist = Bernoulli(logits=logits)
            ratio = (dist.log_prob(act[ix]).sum(-1) - old[ix]).exp()
            a = adv_t[ix]
            surrogate = torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
            actor_loss = -surrogate - args.entropy * dist.entropy().sum(-1)       
            if not train_actor:
                actor_loss = actor_loss.detach()
            critic_loss = .5 * (value - ret_t[ix]).square()
            counts = torch.bincount(rid[ix], minlength=R).clamp_min(1)
            loss = (torch.zeros(R, device=device).index_add_(0, rid[ix], actor_loss) / counts).sum() \
                + (torch.zeros(R, device=device).index_add_(0, rid[ix], critic_loss) / counts).sum()
            for optimizer in optimizers:
                optimizer.zero_grad()
            loss.backward()
            for group in ((policies.group("actor"),) if train_actor else ()) + (policies.group("critic"),):     
                squares = torch.zeros(R, device=device)
                for p in group:
                    squares += p.grad.pow(2).flatten(1).sum(1)
                scale = (.5 / (squares.sqrt() + 1e-6)).clamp(max=1.)
                for p in group:
                    p.grad.mul_(scale.view(-1, *([1] * (p.dim() - 1))))
            for optimizer in optimizers:
                optimizer.step()


def evaluate_policy(policies, stack, registry, spec, R, args, device):
    n = args.eval_samples if args.eval_mode == "sample" else 1
    stats = [run_stats(rollout(policies, stack, registry, spec, args.eval_mode == "greedy", args, device), spec, R)
             for _ in range(n)]
    return {k: np.mean([s[k] for s in stats], 0) for k in stats[0]}


def fixed_policies(path, runs):
    picks = {(p["fold"], round(s["delta"], 6)): p for s in json.loads(Path(path).read_text()) for p in s["picks"]}
    missing = [(f, d) for f, d in runs if (f, round(d, 6)) not in picks]
    if missing:
        raise ValueError(f"No fixed policy in {path} for (fold, delta) {missing}")
    chosen = [picks[f, round(d, 6)] for f, d in runs]
    return dict(code=np.array([p["code"] for p in chosen], np.int64), period=np.array([p["period"] for p in chosen], np.int64))


def warm_start(policies, stack, registry, spec, fixed, args, device):
    """Behaviour-clone the actor of every run from its fixed (offline-sweep) policy on the training episodes."""
    buf = rollout(policies, stack, registry, spec, True, args, device, fixed)
    keep = buf["alive"]
    rid_np = np.broadcast_to(spec["run"][None], keep.shape)[keep]
    obs = torch.from_numpy(buf["obs"][keep]).to(device)
    act = torch.from_numpy(buf["act"][keep]).to(device)
    target = act * (1 - 2 * args.warm_soft) + args.warm_soft
    rid = torch.from_numpy(rid_np).to(device)
    R = policies.size
    members = [torch.from_numpy(np.flatnonzero(rid_np == r)).to(device) for r in range(R)]
    chunks = [max(1, -(-len(m) // args.minibatch)) for m in members]
    optimizer = torch.optim.Adam(policies.group("actor"), lr=1e-3)
    for _ in range(args.warm_epochs):
        orders = [m[torch.randperm(len(m), device=device)] for m in members]
        for k in range(max(chunks)):
            ix = torch.cat([orders[r][(k % chunks[r]) * args.minibatch:((k % chunks[r]) + 1) * args.minibatch]
                            for r in range(R)])
            logits, _ = policies(obs[ix], rid[ix])
            bce = F.binary_cross_entropy_with_logits(logits, target[ix], reduction="none").sum(-1)
            counts = torch.bincount(rid[ix], minlength=R).clamp_min(1)
            loss = (torch.zeros(R, device=device).index_add_(0, rid[ix], bce) / counts).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    agree = np.zeros(len(rid_np))
    with torch.no_grad():
        for i in range(0, len(rid_np), 4096):
            logits, _ = policies(obs[i:i + 4096], rid[i:i + 4096])
            agree[i:i + 4096] = ((logits > 0).float() == act[i:i + 4096]).float().mean(1).cpu().numpy()
    per_run = np.bincount(rid_np, weights=agree, minlength=R) / np.maximum(np.bincount(rid_np, minlength=R), 1)
    print("warm start: agreement with the fixed policy per run " + " ".join(f"{a:.3f}" for a in per_run), flush=True)


def train_all(args, records, device):
    runs = [(fold, delta) for fold in args.folds for delta in args.deltas]
    R = len(runs)
    deltas = np.array([d for _, d in runs])
    folds_info = {}
    for fold in args.folds:
        outer, outer_path, get = classifiers(args, records, fold)
        folds_info[fold] = dict(splits=outer["splits"], get=get, sha=sha256(outer_path))
    registry = Registry()
    train_spec = make_spec(runs, folds_info, "train", records, registry)
    val_spec = make_spec(runs, folds_info, "validation", records, registry)
    stack = StackedClassifier(registry.models, device)
    for spec in (train_spec, val_spec):
        spec["ref"] = trajectory_reference(stack, registry, spec, device)
    torch.manual_seed(args.seed)
    policies = StackedPolicy([(torch.manual_seed(args.seed + f), Policy(hidden=args.hidden))[1] for f, _ in runs], device)
    fixed = None
    if args.warm_start:
        fixed = fixed_policies(args.warm_start, runs)
        warm_start(policies, stack, registry, train_spec, fixed, args, device)
    optimizers = [torch.optim.Adam(policies.group("actor"), lr=args.lr),
                  torch.optim.Adam(policies.group("critic"), lr=args.critic_lr)]
    lam = np.full(R, args.lambda0)
    best, history = [None] * R, [[] for _ in range(R)]
    folders = [args.out / f"delta_{d:g}" / f"fold_{f}" for f, d in runs]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    print(f"{R} runs {[(f, d) for f, d in runs]} | {len(registry.models)} classifiers | {len(train_spec['run'])} training "
          f"episodes in lockstep | device {device}", flush=True)

    for iteration in range(0 if fixed is not None else 1, args.iterations + 1):
        buf = rollout(policies, stack, registry, train_spec, False, args, device)
        stats = run_stats(buf, train_spec, R)
        if iteration > 0:
            ppo_update(policies, optimizers, buf, train_spec, lam, args, device, fixed is None or iteration > args.critic_warmup)
            lam = np.clip(lam + args.dual_lr * (stats["mean_loss"] - deltas / args.train_margin), 0., args.lambda_max)
        rows = [dict(iteration=iteration, lam=float(lam[r]), **{f"train_{k}": float(v[r]) for k, v in stats.items()})
                for r in range(R)]
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            vstats = evaluate_policy(policies, stack, registry, val_spec, R, args, device)
            for r, (fold, delta) in enumerate(runs):
                val = {k: float(v[r]) for k, v in vstats.items()}
                rows[r].update({f"val_{k}": v for k, v in val.items()})
                feasible = val["mean_loss"] <= delta * args.tolerance
                key = (0, val["cost_fraction"]) if feasible else (1, val["mean_loss"])
                improved = best[r] is None or key < best[r]
                if improved:
                    best[r] = key
                    torch.save(dict(model=policies.state(r), delta=delta, lam=float(lam[r]), iteration=iteration,
                                    hidden=args.hidden, feature_dim=FEATURES, loss_clip=args.loss_clip,
                                    splits=folds_info[fold]["splits"], classifier_sha256=folds_info[fold]["sha"],
                                    validation=val, history_only=True, allow_idle=args.allow_idle,
                                    crossfit=args.crossfit), folders[r] / "best_policy.pt")
                print(f"  it {iteration} fold {fold} delta {delta:g}: lambda {lam[r]:.2f} | train acc {stats['accuracy'][r]:.3f} "
                      f"cost {stats['cost_fraction'][r]:.2f} loss {stats['mean_loss'][r]:.3f} | val ({args.eval_mode}) acc {val['accuracy']:.3f} "
                      f"cost {val['cost_fraction']:.2f} loss {val['mean_loss']:.3f}{'  *' if improved else ''}", flush=True)
        for r in range(R):
            history[r].append(rows[r])
    for r in range(R):
        (folders[r] / "training_history.json").write_text(json.dumps(history[r], indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classifiers", type=Path, default=ROOT / "checkpoints/wesad_features_cv30_causal")
    p.add_argument("--features", type=Path, default=ROOT / "results/wesad_predictor_dataset_fixed_reference")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints/wesad_rl")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--deltas", type=float, nargs="+", default=[.05])
    p.add_argument("--loss-clip", type=float, default=6.)
    p.add_argument("--iterations", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4, help="actor learning rate")
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=.95)
    p.add_argument("--gae", type=float, default=.9)
    p.add_argument("--clip", type=float, default=.2)
    p.add_argument("--entropy", type=float, default=.001)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lambda0", type=float, default=1.)
    p.add_argument("--lambda-max", type=float, default=50.)
    p.add_argument("--dual-lr", type=float, default=1.)
    p.add_argument("--tolerance", type=float, default=1.,
                   help="validation loss may reach tolerance x delta for a checkpoint to count as feasible")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="all folds and deltas run as one large batch, which is where the GPU pays off")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-margin", type=float, default=1., help="g: the dual update drives the training loss to delta / g")
    p.add_argument("--allow-idle", action="store_true", help="a window may read no sensor (default: one is always forced on)")
    p.add_argument("--eval-mode", choices=["greedy", "sample"], default="greedy", help="how validation picks actions")
    p.add_argument("--eval-samples", type=int, default=5, help="validation rollouts averaged in sample mode")
    p.add_argument("--warm-start", type=Path, default=None, help="summary.json of offline_sweep.py; clone its fixed policy first")
    p.add_argument("--warm-epochs", type=int, default=100)
    p.add_argument("--warm-soft", type=float, default=.02, help="label softening of the cloned actions")
    p.add_argument("--critic-warmup", type=int, default=5, help="iterations that train only the critic after a warm start")
    p.add_argument("--crossfit", action="store_true", help="serve each training participant by an inner classifier that never saw it")
    args = p.parse_args()
    if args.warm_start:
        args.allow_idle = True
    torch.set_num_threads(4)
    device = torch.device("cuda" if args.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    records = extract(args.features)
    train_all(args, records, device)


if __name__ == "__main__":
    main()
