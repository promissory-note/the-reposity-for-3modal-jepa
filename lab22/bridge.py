"""V23. Train a gated cross-attention soft prefix and optional late Q/V LoRA.
The JEPA model is unloaded before loading Qwen. No future token enters the prefix.
"""

import argparse, random
from pathlib import Path
from statistics import mean
import torch
from torch import nn
from torch.nn import functional as F
from v20.common import save, seed, sha, load, read
from v20.train import cleanup, safety
from v21.cache import Data
from v21.assets import qwen, QFILES
from v21.language import Speaker, words
from .config import config
from .run import device, finish, open_model, room, code_id


class Bridge(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c["hidden"]
        self.query = nn.Parameter(0.02 * torch.randn(1, c["tokens"], w))
        self.position = nn.Parameter(0.02 * torch.randn(1, 35, w))
        self.norm = nn.LayerNorm(w)
        self.cross = nn.MultiheadAttention(w, c["heads"], batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.05))
        self.mlp = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, c["mlp"]), nn.GELU(), nn.Linear(c["mlp"], w)
        )

    def forward(self, x):
        if x.shape[1] != 35:
            raise ValueError("16 h + 16 q + 3 contexts")
        null = x.abs().sum(-1) == 0
        query = self.query.expand(len(x), -1, -1)
        memory = self.norm(x) + self.position
        h = self.cross(
            query, memory, memory, key_padding_mask=null, need_weights=False
        )[0]
        z = query + self.gate.tanh() * h
        return z + self.mlp(z)


class LowRank(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(
            base.in_features, r, bias=False, device=base.weight.device
        )
        self.up = nn.Linear(r, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + self.up(self.down(x.float())).to(x.dtype)


def attach(lm, c):
    if not c["lora"]:
        return
    for block in lm.model.layers[-c["layers"] :]:
        for name in ("q_proj", "v_proj"):
            layer = getattr(block.self_attn, name)
            setattr(block.self_attn, name, LowRank(layer, c["lora"]))


@torch.no_grad()
def features(net, data, ids, dev):
    rows = {}
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        # history_only also avoids accidentally using a future mask.
        x = tuple(
            torch.stack(col).to(dev)
            for col in zip(*(data.sample(i, history_only=True) for i in group))
        )
        out = net(x)
        z = torch.cat(
            [out["world_state"], out["latent"], torch.stack(out["context"], 1)], 1
        )
        for j, i in enumerate(group):
            rows[i] = z[j : j + 1].bfloat16().cpu().clone()
    return rows


def choose(data, labels, fold, limit, rng):
    ids = [i for group in data.pools[fold].values() for i in group if labels.get(i)]
    rng.shuffle(ids)
    ids = ids[:limit]
    if len({labels[i] for i in ids}) < 2:
        raise ValueError("need distinct labels")
    return ids


def history(z):
    x = z.clone()
    x[:, 16:32] = 0
    return x


@torch.no_grad()
def review(sp, rows, labels, ids, generate):
    stats = []
    for i in ids:
        z = rows[i]
        j = next(j for j in ids if labels[i] != labels[j])
        gold = labels[i]
        good = float(sp.ce(z, gold))
        item = dict(
            ce=good,
            wrong=float(sp.ce(rows[j], gold)),
            blank=float(sp.ce(z, gold, blank=True)),
            history=float(sp.ce(history(z), gold)),
        )
        prompt = sp.task
        target = sp.tok.encode(
            gold, add_special_tokens=False, truncation=True, max_length=32
        )
        y = torch.tensor([target + [sp.tok.eos_token_id]], device=sp.device)
        x = torch.cat([prompt, sp.emb(y[:, :-1])], 1)
        logits = sp.lm(
            inputs_embeds=x, use_cache=False, logits_to_keep=y.size(1)
        ).logits
        item["language_only"] = float(F.cross_entropy(logits[0].float(), y[0]))
        if generate:
            a, b = words(sp.describe(z)), words(gold)
            item["word_f1"] = 2 * len(a & b) / max(1, len(a) + len(b))
        stats.append(item)
    metrics = {k: mean(d[k] for d in stats) for k in stats[0]}
    metrics["n"] = len(stats)
    metrics["grounded"] = metrics["ce"] < min(
        metrics[k] for k in ("wrong", "blank", "history", "language_only")
    )
    return metrics


def retrieve(rows, labels, train, test, dev):
    # Linear ridge readout from h or q to frozen future text semantics.
    result = {}
    for name, s in (("history", slice(0, 16)), ("predicted", slice(16, 32))):

        def pool(ids):
            return F.normalize(
                torch.cat([rows[i][:, s] for i in ids]).float().mean(1).to(dev), dim=-1
            )

        x = pool(train)
        y = F.normalize(torch.stack([labels[i] for i in train]).to(dev), dim=-1)
        w = torch.linalg.solve(
            x.T @ x + 0.1 * torch.eye(x.size(1), device=dev), x.T @ y
        )
        z = F.normalize(pool(test) @ w, dim=-1)
        target = F.normalize(torch.stack([labels[i] for i in test]).to(dev), dim=-1)
        scores = z @ target.T
        good = (target @ target.T) > 0.99999
        result[name] = float(
            good.gather(1, scores.argmax(1, keepdim=True)).float().mean()
        )
    return result


def action_probe(rows, data, train, test, annotations, dev):
    """Optional explicit labels by window id. No guesses from strings."""
    result = {}
    for key in ("verb", "noun", "action"):

        def label(i):
            return annotations.get(str(data.rows[i]["id"]), {}).get(key)

        fit = [i for i in train if label(i) is not None]
        check = [i for i in test if label(i) is not None]
        if not fit or not check:
            raise ValueError("missing " + key + " window labels")
        classes = {name: j for j, name in enumerate(sorted(set(map(label, fit))))}
        if len(classes) < 2:
            raise ValueError("need 2+ classes")
        y = F.one_hot(
            torch.tensor([classes[label(i)] for i in fit], device=dev), len(classes)
        ).float()
        gold = torch.tensor([classes.get(label(i), -1) for i in check], device=dev)
        metrics = dict(fit=len(fit), evaluated=len(check), unseen=int((gold < 0).sum()))
        for name, s in (("history", slice(0, 16)), ("predicted", slice(16, 32))):

            def pool(ids):
                return F.normalize(
                    torch.cat([rows[i][:, s] for i in ids]).float().mean(1).to(dev),
                    dim=-1,
                )

            x = pool(fit)
            w = torch.linalg.solve(
                x.T @ x + 0.1 * torch.eye(x.size(1), device=dev), x.T @ y
            )
            metrics[name] = float(((pool(check) @ w).argmax(1) == gold).float().mean())
        result[key] = metrics
    return result


def run(a):
    if a.out.resolve().is_relative_to(a.cache.resolve()):
        raise ValueError("unsafe out")
    if min(a.fit, a.limit) < 2 or a.steps < 1:
        raise ValueError("limits")
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError("use fresh out")
    a.out.mkdir(parents=True, exist_ok=True)
    dev = device()
    seed(a.seed)
    rng = random.Random(a.seed)
    data = Data(a.cache)
    labels = data.captions()
    train = choose(data, labels, "fit", a.fit, rng)
    test = choose(data, labels, a.fold, a.limit, rng)
    if set(train) & set(test):
        raise ValueError("overlap")
    room(a.out, 1)
    net = open_model(a.world, data, dev)
    rows = features(net, data, train + test, dev)
    del net
    cleanup()
    targets = {}
    for i in train + test:
        y = data.sample(i)[1]
        targets[i] = y[2][y[3][:, 2]].mean(0)
    probe = retrieve(rows, targets, train, test, dev)
    info = dict(
        mode="v23",
        seed=a.seed,
        steps=a.steps,
        cache=data.key,
        source=code_id(),
        world=sha(a.world / "model.pt"),
        fold=a.fold,
        fit=len(train),
        retrieval=probe,
    )
    if a.actions:
        info["action_top1"] = action_probe(
            rows, data, train, test, read(a.actions), dev
        )
        info["annotations_sha"] = sha(a.actions)
    if a.probe_only:
        info["mode"] = "probe"
        finish(a.out, info)
        return
    for file, key in QFILES.items():
        if sha(a.assets / "qwen" / file) != key:
            raise ValueError("Qwen file mismatch")
    cfg = config("v23")
    if a.no_lora:
        cfg["lora"] = 0
    tok, lm = qwen(a.assets, dev)
    head = Bridge(cfg).to(dev)
    sp = Speaker(head, tok, lm)
    attach(lm, cfg)
    trainable = {
        k: p
        for k, p in nn.ModuleDict(dict(head=head, lm=lm)).named_parameters()
        if p.requires_grad
    }
    info.update(
        config=cfg,
        trainable=sum(p.numel() for p in trainable.values()),
        base_lora=bool(cfg["lora"]),
    )
    if a.adapter:
        origin = read(a.adapter / "summary.json")
        if (
            any(
                info[k] != origin[k]
                for k in ("cache", "world", "source", "config", "seed")
            )
            or origin["fold"] != "search"
        ):
            raise ValueError("load a matching search adapter")
        if sha(a.adapter / "adapter.pt") != origin["adapter_sha"]:
            raise ValueError("adapter checksum")
        state = load(a.adapter / "adapter.pt")
        if set(state) != set(trainable):
            raise ValueError("wrong adapter")
        with torch.no_grad():
            for k, p in trainable.items():
                p.copy_(state[k])
        info.update(steps=0, adapter_sha=origin["adapter_sha"])
        head.eval()
    else:
        if a.fold != "search":
            raise ValueError("holdout evaluation requires --adapter")
        opt = torch.optim.AdamW(trainable.values(), lr=cfg["lr"], foreach=False)
        for step in range(a.steps):
            if step % len(train) == 0:
                rng.shuffle(train)
            i = train[step % len(train)]
            opt.zero_grad(set_to_none=True)
            loss = sp.ce(rows[i], labels[i])
            if not torch.isfinite(loss):
                raise FloatingPointError("CE")
            loss.backward()
            if head.query.grad is None:
                raise ValueError("prefix disconnected")
            torch.nn.utils.clip_grad_norm_(
                list(trainable.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            safety(dev)
            if step % 50 == 0:
                print(step, float(loss.detach()), flush=True)
        head.eval()
        save(a.out / "adapter.pt", {k: p.detach().cpu() for k, p in trainable.items()})
        info["adapter_sha"] = sha(a.out / "adapter.pt")

    info["review"] = review(sp, rows, labels, test, a.generate)
    info["peak"] = safety(dev)
    finish(a.out, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "world", "out", "assets"):
        p.add_argument("--" + k, type=Path, required=k != "assets")
    for k, v in dict(seed=43, limit=64, fit=2048, steps=200).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument(
        "--fold", choices=["search", "guard", "validation"], default="search"
    )
    for k in ("probe-only", "no-lora", "generate"):
        p.add_argument("--" + k, action="store_true")
    p.add_argument(
        "--adapter", type=Path, help="evaluate a previously fitted bridge directory"
    )
    p.add_argument(
        "--actions", type=Path, help="optional window id to verb/noun/action JSON"
    )
    args = p.parse_args()
    if not args.probe_only and not args.assets:
        p.error("--assets required")
    run(args)
