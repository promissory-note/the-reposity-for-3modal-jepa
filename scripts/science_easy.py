"""Build the second-stage ARC-Easy validation set. No fitting or use of its answers."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from tav_jepa.training.science_data import arc_rows, corpus, key

URL = "https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Easy&split={split}&offset={offset}&length=100"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--blind",
        action="store_true",
        help="Reserve the unused ARC-Easy train split for a final replication",
    )
    a = p.parse_args()
    split, prefix, total, name = (
        ("train", "blind", 2251, "Blind.jsonl")
        if a.blind
        else ("validation", "easy", 570, "Easy.jsonl")
    )
    fit, dev, _ = corpus(a.root)
    seen = {key(r.question) for r in fit + dev}
    if a.blind:
        seen.update(
            key(r.question)
            for r in arc_rows((a.root / "Easy.jsonl").read_bytes(), "arc")
        )
    rows = []
    for offset in range(0, total, 100):
        path = a.root / f"{prefix}{offset}.json"
        if a.download and not path.exists():
            with urlopen(URL.format(split=split, offset=offset), timeout=45) as h:
                path.write_bytes(h.read())
        obj = json.loads(path.read_text())
        if obj["num_rows_total"] != total or obj["partial"]:
            raise ValueError("unexpected ARC-Easy version")
        for item in obj["rows"]:
            if len(rows) != item["row_idx"] or item["truncated_cells"]:
                raise ValueError("truncated or incomplete page")
            r = item["row"]
            options = [
                {"text": s, "label": c}
                for s, c in zip(
                    r["choices"]["text"], r["choices"]["label"], strict=True
                )
            ]
            rows.append(
                {
                    "id": r["id"],
                    "question": {"stem": r["question"], "choices": options},
                    "answerKey": r["answerKey"],
                }
            )
    if len(rows) != total:
        raise ValueError("missing rows")
    output = []
    for r in rows:
        k = key(r["question"]["stem"])
        if k not in seen:
            output.append(json.dumps(r, ensure_ascii=False, sort_keys=True))
            seen.add(k)
    print(f"retained {len(output)} / {len(rows)} after normalized prompt deduplication")
    data = ("\n".join(output) + "\n").encode()
    path = a.root / name
    if path.exists() and path.read_bytes() != data:
        raise ValueError("changed split, choose a clean root")
    if not path.exists():
        path.write_bytes(data)


if __name__ == "__main__":
    main()
