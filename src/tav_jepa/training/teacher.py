"""Offline text teacher. Store labels separately from all predictor inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..data.causal import eligible
from ..data.manifest import assert_training_eligible, load_manifest
from ..data.text_tokenizer import load_text_tokenizer
from ..models import JepaCore
from .checkpoint import file_sha256

KNOWN = {
    # Pinned v3 screen exports from ea85396, full checkpoints with NumPy RNG.
    "9c90d871f20bcec5450b2204421e5a2f3aa9f076cd4802b2257c80b0197b5eca",
    "604278a951737edc87a97be99b28f4414ad9ca947f91f67a968503632bf491d8",
    "1b5b64eadd33db0fb5492aaf0a1f8d0c26e5a768dc680306251773b0e628f34b",
    "794c43882e266351c37062eb310b7aefc5db0fd1dc497f1ec2f46aad758face7",
    "3b5e53f9dba210a81411ab7f1b9500d4b9e5f0c32beaa3d45eaa5e24e9b4df43",
}


def read_weights(path):
    path = Path(path)
    if path.stat().st_size < 1024:
        raise ValueError("LFS pointer, fetch the actual checkpoint first")
    digest = file_sha256(path)
    allow = []
    if digest in KNOWN:
        # Pinned training checkpoints contain NumPy RNG state.
        allow = [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
        ]
    with torch.serialization.safe_globals(allow):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "optimizer" in payload and digest not in KNOWN:
        raise ValueError("use a weights-only model.pt export")
    return payload, digest


def native(path):
    payload, digest = read_weights(path)
    net = JepaCore(payload["config"])
    net.load_state_dict(payload["model"], strict=True)
    tokenizer = load_text_tokenizer(net.config)
    sha = file_sha256(tokenizer.model_path)
    if payload.get("tokenizer_sha256") not in (None, sha):
        raise ValueError("teacher tokenizer mismatch")
    return net.eval(), tokenizer, sha, digest


def whitener(history, ridge):
    """Regularized ZCA. Never fit on future events, validation or microbatches."""
    if not len(history) >= 2 or not ridge > 0:
        raise ValueError(
            "whitening needs at least two training events and positive ridge"
        )
    x = history.double()
    mu = x.mean(0)
    cov = (x - mu).T @ (x - mu) / (len(x) - 1)
    ev, u = torch.linalg.eigh(cov)
    reg = ridge * cov.diag().mean().clamp_min(1e-8)
    w = (u * (ev.clamp_min(0) + reg).rsqrt()) @ u.T
    return mu.float(), w.float()


def events(rows, policy):
    for r in rows:
        side = "context" if r["side"] == "past" else "future"
        bounds = (r[side + "_start"], r[side + "_end"])
        filtered = [
            e
            for e in r[side + "_text_segments"]
            if eligible(e, *bounds, policy if side == "context" else "completed")
            and e["text"].strip()
        ]
        yield bounds, sorted(filtered, key=lambda e: e["start"])


def local_llm(directory, strings, dim):
    """Cache independent event embeddings. No Hub traffic or custom remote code."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    net = AutoModel.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    features = {}
    for text in sorted(strings):
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
        v = net(**inputs).last_hidden_state[0].float().mean(0)
        features[text] = v
    width = v.numel()
    proj = (
        torch.randn(width, dim, generator=torch.Generator().manual_seed(42)) / dim**0.5
    )
    return {text: v @ proj for text, v in features.items()}


@torch.no_grad()
def build(manifest, policy, teacher=None, llm=None, tie=True, white=True, ridge=0.1):
    records = load_manifest(manifest)
    assert_training_eligible(records)
    rows = [r.to_dict() for r in records]
    if {r["split"] for r in rows} != {"train", "validation"} or len(
        {r["sample_id"] for r in rows}
    ) != len(rows):
        raise ValueError("need unique train and validation records only")
    # Retain zero-event rows and the two sides independently.
    both = [dict(r, side=side) for r in rows for side in ("past", "future")]
    groups = list(events(both, policy))
    if llm:
        table = local_llm(llm, {e["text"] for _, group in groups for e in group}, 192)
        dim, sha, digest, limit = 192, None, str(llm), None
    else:
        net, tok, sha, digest = native(teacher)
        dim = net.d_shared
        limit = net.config["data"]["max_text_tokens"]
        bank = net.target_encoder
    event_rows = []
    for start in range(0, len(both), 32):
        chunk = groups[start : start + 32]
        if not llm:
            inputs = vars(
                tok.encode_batch(
                    [g for _, g in chunk], [w for w, _ in chunk], max_length=limit
                )
            )
            if tie:
                ids = inputs["type_ids"]
                inputs["type_ids"] = torch.where((ids == 6) | (ids == 7), ids - 4, ids)
            x = bank.projections["text"](bank.encoders["text"](**inputs)).shared
        for i, ((lo, hi), group) in enumerate(chunk):
            row = both[start + i]
            bins = 16 if row["side"] == "past" else 4
            offset = 0
            for e in group:
                if llm:
                    v = table[e["text"]]
                else:
                    n = len(tok.sp.encode(e["text"], out_type=int))
                    if offset + n > limit:
                        break
                    if not n:
                        continue
                    v = x[i, offset : offset + n].mean(0)
                    offset += n
                t = ((e["start"] + e["end"]) / 2 - lo) / (hi - lo)
                event_rows.append((row, min(bins - 1, int(t * bins)), v, e["text"]))
    if not any(
        r["split"] == "train" and r["side"] == "past" for r, _, _, _ in event_rows
    ):
        raise ValueError("no eligible past training text for this policy")
    hist = torch.stack(
        [
            v
            for r, _, v, _ in event_rows
            if r["split"] == "train" and r["side"] == "past"
        ]
    )
    mu, w = whitener(hist, ridge) if white else (torch.zeros(dim), torch.eye(dim))
    gallery = defaultdict(list)
    labels = {
        r["sample_id"]: dict(
            split=r["split"],
            past=torch.zeros(16, dim),
            future=torch.zeros(4, dim),
            past_ok=torch.zeros(16, dtype=torch.bool),
            future_ok=torch.zeros(4, dtype=torch.bool),
            classes=[[] for _ in range(4)],
        )
        for r in rows
    }
    for r, k, v, name in event_rows:
        z = F.normalize((v - mu) @ w, dim=0)
        side = r["side"]
        entry = labels[r["sample_id"]]
        entry[side][k] += z
        entry[side + "_ok"][k] = True
        if side == "future":
            entry["classes"][k].append(name)
        elif r["split"] == "train":
            gallery[name].append(z)
    names = sorted(gallery)
    prototypes = F.normalize(
        torch.stack([torch.stack(gallery[name]).mean(0) for name in names]), dim=-1
    )
    if not torch.isfinite(prototypes).all():
        raise ValueError("nonfinite gallery")
    return dict(
        meta=dict(
            manifest=file_sha256(manifest),
            policy=policy,
            dim=dim,
            teacher=digest,
            tokenizer=sha,
            max_tokens=limit,
            white=white,
            tie=tie and not llm,
            ridge=ridge,
            history_events=len(hist),
            classes=len(names),
        ),
        labels=labels,
        mean=mu,
        transform=w,
        names=names,
        prototypes=prototypes,
    )


def load_cache(path, manifest, cfg, tok):
    pack = torch.load(path, weights_only=True, map_location="cpu")
    meta = pack["meta"]
    if (
        meta["manifest"] != file_sha256(manifest)
        or meta["policy"] != cfg["data"]["annotation_policy"]
        or meta["tokenizer"] not in (None, file_sha256(tok.model_path))
        or meta["max_tokens"] not in (None, cfg["data"]["max_text_tokens"])
    ):
        raise ValueError("teacher cache does not match this experiment")
    cfg.setdefault("hades", {}).update(
        teacher_dim=meta["dim"], teacher_sha256=file_sha256(path)
    )
    return pack


def training_labels(pack, ids, device):
    rows = [pack["labels"][key] for key in ids]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("non-training teacher targets")
    return {
        k: torch.stack([r[k] for r in rows]).to(device)
        for k in ("past", "past_ok", "future", "future_ok")
    }


def retrieval(pack, predictions):
    """Single-class bins with known labels only. No true text as query."""
    by_class = defaultdict(list)
    total = 0
    for key, pred in predictions.items():
        row = pack["labels"][key]
        if row["split"] != "validation":
            raise ValueError("validation predictions only")
        indices = (F.normalize(pred.float(), dim=-1) @ pack["prototypes"].T).argmax(1)
        for i, labels in enumerate(row["classes"]):
            if len(labels) != 1:
                continue
            total += 1
            y = labels[0]
            if y in pack["names"]:
                by_class[y].append(float(pack["names"][indices[i]] == y))
    return dict(
        single_labels=total,
        seen=sum(map(len, by_class.values())),
        classes=len(by_class),
        macro_recall=float(np.mean([np.mean(v) for v in by_class.values()]))
        if by_class
        else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", choices=("completed", "verified"), default="verified")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--teacher", type=Path)
    group.add_argument("--llm", type=Path)
    p.add_argument("--untied", action="store_true")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--ridge", type=float, default=0.1)
    a = p.parse_args()
    cache = build(
        a.manifest, a.policy, a.teacher, a.llm, not a.untied, not a.raw, a.ridge
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        torch.save(cache, f)
    print(json.dumps(cache["meta"]))


if __name__ == "__main__":
    main()
