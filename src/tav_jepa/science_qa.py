"""Local multiple-choice inference. Never requires a correct answer at prediction time."""

from pathlib import Path

import torch
from torch.nn import functional as F

from .models.science import combine, context_stats, restore_experts, routed
from .models.science_text import jepa_encode, mini_encode
from .training.checkpoint import file_sha256
from .training.science_data import corpus, signature
from .training.science_fit import project
from .training.science_lexicon import encode_lexicon
from .training.science_memory import Evidence
from .training.teacher import native


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def layout(strings):
    if not strings:
        raise ValueError("empty batch")
    for q, options in strings:
        if (
            not q.strip()
            or not 2 <= len(options) <= 5
            or any(not s.strip() for s in options)
        ):
            raise ValueError("need a question and two to five nonempty choices")
    texts = sorted({t for q, c in strings for t in (q, *c)})
    ids = {s: i for i, s in enumerate(texts)}
    rows = [
        [ids[q], *[ids[s] for s in c], *([ids[c[0]]] * (5 - len(c)))]
        for q, c in strings
    ]
    valid = torch.arange(5) < torch.tensor([len(c) for _, c in strings])[:, None]
    return texts, torch.tensor(rows), valid


class ScienceQA:
    def __init__(
        self, directory, world=None, root=None, mini=None, modes=("portable",)
    ):
        self.modes = modes
        self.packs = [
            read(Path(directory) / f"science_{seed}.pt") for seed in (42, 43, 44)
        ]
        ref = self.packs[0]
        for seed, pack in zip((42, 43, 44), self.packs, strict=True):
            if (
                pack["meta"] != ref["meta"]
                or pack["seed"] != seed
                or pack["version"] != 1
            ):
                raise ValueError("wrong ensemble")
        self.sources = set()
        self.strict = {}
        if any(k.startswith("strict_") for k in modes):
            extra = read(Path(directory) / "strict.pt")
            for seed in (42, 43, 44):
                file = Path(directory) / f"science_{seed}.pt"
                if file_sha256(file) != extra["sha"][file.name]:
                    raise ValueError("wrong calibration for these readers")
            self.strict = extra["routers"]
        for key in modes:
            if key in self.strict:
                params = self.strict[key]
            elif key in ref["routers"]:
                params = ref["routers"][key]
            elif key in ref["weights"] and key != "legacy":
                params = ref["weights"][key]
            else:
                raise ValueError("unsupported mode")
            self.sources.update(params["sources"])
        if self.sources & {"distilled", "jepa"}:
            if world is None:
                raise ValueError("local JEPA checkpoint required")
            self.world, self.tok, tokenizer, digest = native(world)
            if ref["meta"]["jepa"] != {"tokenizer": tokenizer, "world": digest}:
                raise ValueError("wrong JEPA checkpoint or tokenizer")
        if "lex" in self.sources:
            path = Path(directory) / "lexicon.pt"
            digest = file_sha256(path)
            if any(p["lex_sha"] != digest for p in self.packs):
                raise ValueError("wrong lexicon")
            self.lex = read(path)
        if "mini" in self.sources:
            if mini is None:
                raise ValueError("local MiniLM directory required")
            from transformers import AutoModel, AutoTokenizer

            for f, h in ref["meta"]["mini"].items():
                if file_sha256(Path(mini) / f) != h:
                    raise ValueError("wrong MiniLM files")
            opts = {"local_files_only": True, "trust_remote_code": False}
            self.mini_tok = AutoTokenizer.from_pretrained(mini, **opts)
            self.mini = AutoModel.from_pretrained(
                mini, use_safetensors=True, **opts
            ).eval()
        if "evidence" in self.sources:
            if root is None:
                raise ValueError("memory mode requires the local fact index")
            _, _, facts = corpus(Path(root))
            if signature(facts) != ref["meta"]["facts"]:
                raise ValueError("fact index fingerprint mismatch")
            self.index = Evidence(facts)

    @torch.inference_mode()
    def predict(self, strings):
        texts, ids, valid = layout(strings)
        raw = {}
        evidence = stats = None
        if self.sources & {"distilled", "jepa"}:
            raw["jepa"] = jepa_encode(self.world, self.tok, texts).half().float()
        if "lex" in self.sources:
            raw["lex"] = encode_lexicon(self.lex, texts)
        if "mini" in self.sources:
            raw["mini"] = F.normalize(
                mini_encode(self.mini, self.mini_tok, texts).half().float(), dim=-1
            )
        if "evidence" in self.sources:
            evidence = torch.cat(
                [
                    torch.from_numpy(self.index.query(strings[i : i + 48]))
                    for i in range(0, len(strings), 48)
                ]
            )
            stats = context_stats(strings, evidence, valid)
        results = {k: [] for k in self.modes}
        pooled = []
        for pack in self.packs:
            tables = {
                k: project(x, pack["frames"][k]) if k == "jepa" else x
                for k, x in raw.items()
            }
            experts = restore_experts(pack, tables, ids, self.sources)
            if evidence is not None:
                experts["evidence"] = evidence
            if self.strict:
                pooled.append(experts)
            for name in self.modes:
                if name in self.strict:
                    continue
                if name in pack["routers"]:
                    z = routed(experts, valid, stats, pack["routers"][name])
                else:
                    z = combine(experts, valid, pack["weights"][name])
                results[name].append(z)
        if pooled:
            features = {
                k: torch.stack([x[k] for x in pooled]).mean(0) for k in pooled[0]
            }
            for name in self.modes:
                if name in self.strict:
                    results[name].append(
                        routed(features, valid, stats, self.strict[name])
                    )
        return {k: torch.stack(z).mean(0) for k, z in results.items()}
