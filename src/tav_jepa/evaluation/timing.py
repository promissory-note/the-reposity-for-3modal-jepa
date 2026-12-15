"""Read-only audit of the supplied EPIC windows. Never decode or train on test."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ..data.causal import eligible


def audit(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    ids = set()
    participants = set()
    stats = Counter()
    examples = []
    for r in rows:
        start, t = r["context_start"], r["context_end"]
        text = [s for s in r["context_text_segments"] if s.get("validity_mask", True)]
        actions = [
            s
            for s in text
            if all(
                s.get("extra", {}).get(k) is not None
                for k in ("verb_class", "noun_class")
            )
        ]
        extra = r.get("extra") or {}
        participants.add(extra.get("participant_id", r["source_id"]))
        ids.add((extra.get("video_id", r["video_path"]), t))
        for key, items in (("text", text), ("actions", actions)):

            def keep(s, policy, start=start, t=t, key=key):
                return eligible(s, start, t, policy, action=key == "actions")

            crossing = [
                s
                for s in items
                if (s.get("extra") or {}).get("original_stop", s["end"]) > t
            ]
            stats[key + "_present"] += bool(items)
            stats[key + "_crossing"] += bool(crossing)
            stats[key + "_completed"] += any(keep(s, "completed") for s in items)
            stats[key + "_verified"] += any(keep(s, "verified") for s in items)
            if crossing and key == "actions" and len(examples) < 3:
                examples.append(
                    {
                        "sample": r["sample_id"],
                        "t": t,
                        "stop": crossing[0]["extra"]["original_stop"],
                    }
                )
        has_future = any(
            eligible(s, t, r["future_end"], "completed")
            for s in r["future_text_segments"]
        )
        stats["future_completed"] += has_future
        for policy in ("completed", "verified"):
            past_ok = any(eligible(s, start, t, policy) for s in text)
            stats["paired_text_" + policy] += has_future and past_ok
        stats["future_beyond_horizon"] += any(
            (s.get("extra") or {}).get("original_stop", s["end"]) > r["future_end"]
            for s in r["future_text_segments"]
        )
    return dict(
        windows=len(rows),
        participants=len(participants),
        unique=len(ids),
        **stats,
        action_examples=examples,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    print(
        json.dumps(
            {
                str(path.relative_to(root)): audit(path)
                for path in sorted(root.rglob("*.jsonl"))
            },
            indent=2,
        )
    )
