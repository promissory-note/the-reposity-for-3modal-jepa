"""Optional English paraphrase probes. Scores are not calibrated truth probabilities."""

from pathlib import Path

import torch

from .models.alignment import alignment_table, columns
from .models.claims import claim_table
from .models.continual_pairs import FrozenProbe, mix, protected
from .models.relations import jepa_pairs, tokens
from .training.checkpoint import file_sha256
from .training.teacher import native

PROBES = ("bag", "average", "moments", "alignment", "combined", "spectrum")
OPTIONS = (
    *PROBES,
    "curriculum",
    "learned",
    "hybrid",
    "news",
    "news_native",
    "adaptive",
    "adaptive_native",
    "protected",
    "protected_native",
)
NATIVE = {
    "average",
    "moments",
    "combined",
    "spectrum",
    "learned",
    "hybrid",
    "news_native",
    "adaptive_native",
    "protected_native",
}


class SentencePairs:
    def __init__(self, root, world=None, modes=("alignment",)):
        self.modes = tuple(modes)
        if not self.modes:
            raise ValueError("empty modes")
        keys = set(self.modes)
        if not keys or keys - set(OPTIONS):
            raise ValueError("unknown sentence pair mode")
        for mode in ("protected", "protected_native"):
            if mode in keys:
                keys.add(mode.replace("protected", "adaptive"))
                keys.remove(mode)
        root = Path(root)

        def read(name):
            return torch.load(root / name, map_location="cpu", weights_only=True)

        pack = read("order.pt")
        params = pack["readers"]
        self.encode = bool(keys & NATIVE)
        self.claims = bool(keys - set(PROBES) - {"learned"})
        self.align = bool(keys & {"alignment", "bag", "combined"} or self.claims)
        if self.encode:
            if world is None:
                raise ValueError("JEPA weights required")
            self.world, self.tok, h, d = native(world)
            if h != pack["meta"]["tokenizer"] or d != pack["meta"]["world"]:
                raise ValueError("wrong JEPA checkpoint or tokenizer")
        if "spectrum" in keys:
            other = read("spectrum.pt")
            if other["meta"] != {**pack["meta"], "reset": None}:
                raise ValueError("incompatible spectrum reader")
            params["spectrum"] = other["readers"]["spectrum"]
        if keys & {"curriculum", "adaptive"}:
            claim = read("claim.pt")
            if claim["data"] != pack["meta"]["data"]:
                raise ValueError("different PAWS version")
            params["curriculum"] = claim["reader"]
        if keys & {"learned", "hybrid", "adaptive_native"}:
            new = read("native.pt")
            if new["meta"] != pack["meta"]:
                raise ValueError("wrong JEPA parent")
            params.update(new["readers"])
        if keys & {"adaptive", "adaptive_native", "news", "news_native"}:
            update = read("adapt.pt")
            if update["meta"] != pack["meta"]:
                raise ValueError("wrong domain update")
            for mode, file in (
                ("adaptive", "claim.pt"),
                ("adaptive_native", "native.pt"),
            ):
                if mode in keys and file_sha256(root / file) != update["parents"][file]:
                    raise ValueError("wrong previous reader")
            self.limit = update["limit"]
            params["news"] = update["readers"]["adaptive"]
            params["news_native"] = update["readers"]["adaptive_native"]
            params["gate"] = update["gate"]
        needed = keys - {"adaptive", "adaptive_native"}
        if "adaptive" in keys:
            needed.update(("curriculum", "gate", "news"))
        if "adaptive_native" in keys:
            needed.update(("hybrid", "gate", "news_native"))
        self.probes = {k: FrozenProbe(params[k]) for k in needed}

    @torch.inference_mode()
    def predict(self, pairs):
        if not pairs or any(not tokens(s) for a, b in pairs for s in (a, b)):
            raise ValueError("two nonempty English sentences required per pair")
        aligned = alignment_table(pairs) if self.align else None
        z = (
            jepa_pairs(self.world, self.tok, pairs, spectrum="spectrum" in self.modes)
            if self.encode
            else None
        )
        basis = z[:, :32] if z is not None else None
        lex = torch.cat([aligned, claim_table(pairs)], 1) if self.claims else None
        out = {}
        for name, net in self.probes.items():
            if name == "spectrum":
                x = z
            elif name == "learned":
                x = basis
            elif name in {"curriculum", "news", "gate"}:
                x = lex
            elif name in {"hybrid", "news_native"}:
                x = torch.cat([lex, basis], 1)
            else:
                x = columns(aligned, basis, name)
            out[name] = net(x)
        if "adaptive" in self.modes:
            out["adaptive"] = mix(out["curriculum"], out["news"], out["gate"])
        if "adaptive_native" in self.modes:
            out["adaptive_native"] = mix(out["hybrid"], out["news_native"], out["gate"])
        if "protected" in self.modes:
            out["protected"] = protected(
                out["curriculum"], out["news"], out["gate"], self.limit
            )
        if "protected_native" in self.modes:
            out["protected_native"] = protected(
                out["hybrid"], out["news_native"], out["gate"], self.limit
            )
        return {k: out[k] for k in self.modes}
