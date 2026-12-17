"""Concept prediction from a compact table of JEPA target codes, no encoder at runtime."""

from pathlib import Path

import torch

from .models.science import combine, context_stats, restore_experts, routed
from .science_qa import layout, read
from .training.checkpoint import file_sha256
from .training.science_concepts import concept_scores, concept_vectors
from .training.science_data import corpus, signature
from .training.science_lexicon import encode_lexicon
from .training.science_memory import Evidence


class ConceptQA:
    def __init__(self, directory, root=None, modes=("concept",)):
        self.pack = read(Path(directory) / "concept.pt")
        self.modes = modes
        self.sources = set()
        for name in modes:
            params = self.pack["routers"].get(name, self.pack["weights"].get(name))
            if params is None:
                raise ValueError("unknown concept mode")
            self.sources.update(params["sources"])
        if "evidence" in self.sources:
            facts = corpus(Path(root))[2]
            if signature(facts) != self.pack["meta"]["facts"]:
                raise ValueError("wrong memory")
            self.index = Evidence(facts)
        if "lex" in self.sources:
            self.heads = []
            path = Path(directory) / "lexicon.pt"
            for seed in (42, 43, 44):
                file = Path(directory) / f"science_{seed}.pt"
                if file_sha256(file) != self.pack["sha"][file.name]:
                    raise ValueError("wrong reader")
                h = read(file)
                if h["lex_sha"] != file_sha256(path):
                    raise ValueError("wrong vocabulary")
                self.heads.append(h)
            self.lexicon = read(path)

    @torch.inference_mode()
    def predict(self, items):
        texts, ix, mask = layout(items)
        feats = {}
        if "concept" in self.sources:
            feats["concept"] = concept_scores(
                concept_vectors(self.pack["table"], texts), ix
            )
        if "lex" in self.sources:
            z = encode_lexicon(self.lexicon, texts)
            feats["lex"] = torch.stack(
                [
                    restore_experts(head, {"lex": z}, ix, ["lex"])["lex"]
                    for head in self.heads
                ]
            ).mean(0)
        if "evidence" in self.sources:
            evidence = torch.cat(
                [
                    torch.from_numpy(self.index.query(items[i : i + 48]))
                    for i in range(0, len(items), 48)
                ]
            )
            feats["evidence"] = evidence
            stats = context_stats(items, evidence, mask)
        out = {}
        for name in self.modes:
            if name in self.pack["routers"]:
                out[name] = routed(feats, mask, stats, self.pack["routers"][name])
            else:
                out[name] = combine(feats, mask, self.pack["weights"][name])
        return out
