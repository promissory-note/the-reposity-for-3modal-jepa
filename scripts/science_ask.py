"""Choose one of the supplied English options using the local science head."""

import argparse
import json
from pathlib import Path

from tav_jepa.science_qa import ScienceQA
from tav_jepa.science_recall import ConceptQA
from tav_jepa.science_stream import ScienceEnsemble

CONCEPT = ("concept", "fact", "grounded", "lex_fact", "lookup")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("weights/hades_v8"))
    p.add_argument(
        "--world",
        type=Path,
        default=Path(
            "results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"
        ),
    )
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--mini", type=Path)
    p.add_argument(
        "--mode",
        default="portable",
        choices=[
            *CONCEPT,
            "uniform",
            "strict_lookup",
            "strict_lex_fact",
            "strict_all",
            "native",
            "student",
            "memory",
            "mini",
            "local",
            "external",
            "joint",
            "lex",
            "portable",
            "lex_memory",
            "portable_memory",
        ],
    )
    p.add_argument("--question", required=True)
    p.add_argument("--choice", action="append", required=True)
    a = p.parse_args()
    if a.mode == "uniform":
        qa = ScienceEnsemble(a.directory, a.world, a.root)
    elif a.mode in CONCEPT:
        qa = ConceptQA(a.directory, a.root, [a.mode])
    else:
        qa = ScienceQA(
            a.directory, a.world, a.root, a.mini or a.root / "mini", [a.mode]
        )
    z = qa.predict([(a.question, a.choice)])[a.mode][0, : len(a.choice)]
    if float(z.max() - z.min()) <= 1e-7:
        print(
            json.dumps(
                {
                    "mode": a.mode,
                    "choice": None,
                    "answer": None,
                    "reason": "indistinguishable options",
                    "scores": z.tolist(),
                },
                indent=2,
            )
        )
        return
    idx = int(z.argmax())
    print(
        json.dumps(
            {
                "mode": a.mode,
                "choice": chr(65 + idx),
                "answer": a.choice[idx],
                "scores": z.tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
