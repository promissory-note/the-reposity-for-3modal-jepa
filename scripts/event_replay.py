"""CPU evaluation of already fitted readers. Only the training split fits the count baseline."""

import argparse
import json
from pathlib import Path

import torch
from train_events import summarize

from tav_jepa.models.event_memory import EventReader
from tav_jepa.training.distill_events import distilled
from tav_jepa.training.event_stream import replay_prior
from tav_jepa.training.event_windows import load_windows


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--readers", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ref = torch.load(a.native, map_location="cpu", weights_only=True)
    rows = load_windows(a.csv, ref)
    held = [w for w in rows if ref["people"][w.person] == "validation"]
    counts = torch.zeros(len(ref["texts"]), 13)
    for w in rows:
        if ref["people"][w.person] == "train":
            counts[w.past[-1], w.action] += 1
    marginal = counts.sum(0) + 1
    counts += 10 * marginal / marginal.sum()
    ix = torch.tensor([w.past for w in held])
    dt = torch.tensor([w.elapsed for w in held])
    people = [w.person for w in held]
    videos = [w.video for w in held]
    labels = torch.tensor([w.action for w in held])

    def score(logits):
        return summarize(logits, labels, people, videos)

    result = {"phrase_counts": score(counts[ix[:, -1]].log()), "n": len(held)}
    probs = []
    for path in a.readers:
        pack = torch.load(path, map_location="cpu", weights_only=True)
        if (
            pack["metadata"] != {"j": ref["metadata"]}
            or pack["sources"] != "d"
            or pack["length"] != ix.size(1)
        ):
            raise ValueError("wrong backbone or reader")
        x = distilled(ref["vectors"][:, : ref["metadata"]["shared"]], pack["student"])
        reader = EventReader(x.size(-1), pack["mode"])
        reader.load_state_dict(pack["state"])
        reader.eval()
        z = torch.cat(
            [
                reader(x[ix[k]], dt[k], ix[k] >= 0)[0]
                for k in torch.arange(len(held)).split(512)
            ]
        )
        result[str(len(probs))] = score(z)
        probs.append(z.softmax(-1))
    fixed = torch.stack(probs).mean(0).log()
    result["ensemble"] = score(fixed)
    for delay in (0.0, 5.0, 30.0):
        adaptive, n = replay_prior(held, fixed, delay)
        result[f"delay_{delay:g}"] = {"updates": n, **score(adaptive)}
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, v in result.items():
        if isinstance(v, dict):
            print(
                k, round(v["macro_acc"], 5), round(v["macro_nll"], 5), v.get("updates")
            )


if __name__ == "__main__":
    main()
