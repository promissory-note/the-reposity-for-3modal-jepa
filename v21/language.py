"""A frozen decoder sees only a continuous prefix, a constant task and causal answer tokens."""

import math
import re
from statistics import mean

import torch
from torch.nn import functional as F

from .assets import semantic


class Speaker:
    def __init__(self, head, tok, lm):
        self.head = head
        self.tok = tok
        self.lm = lm.eval().requires_grad_(False)
        self.device = lm.device
        self.emb = lm.get_input_embeddings()
        msg = [
            {
                "role": "user",
                "content": "Describe the next kitchen action in one short English phrase.",
            }
        ]
        ids = tok.apply_chat_template(
            msg, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        self.task = self.emb(torch.tensor([ids], device=self.device)).detach()
        self.scale = self.task.float().square().mean().sqrt().detach()

    def prefix(self, z):
        soft = self.head(z.to(self.device).float())
        soft = F.normalize(soft, dim=-1) * math.sqrt(soft.shape[-1]) * self.scale
        return torch.cat(
            [soft.to(self.task.dtype), self.task.expand(len(z), -1, -1)], dim=1
        )

    def ce(self, z, label, blank=False):
        ids = self.tok.encode(
            label, add_special_tokens=False, truncation=True, max_length=32
        )
        if not ids:
            raise ValueError("empty caption")
        target = torch.tensor([ids + [self.tok.eos_token_id]], device=self.device)
        prompt = self.prefix(z)
        if blank:
            prompt = torch.cat([torch.zeros_like(prompt[:, : len(z[0])]), self.task], 1)
        x = torch.cat([prompt, self.emb(target[:, :-1])], dim=1)
        # No no_grad here. Frozen decoder weights must pass gradients back to the prefix.
        logits = self.lm(
            inputs_embeds=x, use_cache=False, logits_to_keep=target.size(1)
        ).logits
        return F.cross_entropy(logits[0].float(), target[0])

    @torch.no_grad()
    def describe(self, z, tokens=24):
        prompt = self.prefix(z)
        generated = self.lm.generate(
            inputs_embeds=prompt,
            attention_mask=torch.ones(
                prompt.shape[:2], dtype=torch.long, device=prompt.device
            ),
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            max_new_tokens=tokens,
            pad_token_id=self.tok.pad_token_id,
            use_cache=True,
        )
        return self.tok.decode(generated[0], skip_special_tokens=True).strip()


def words(s):
    return set(re.findall("[a-z0-9]+", s.lower())) - {
        "the",
        "a",
        "an",
        "to",
        "is",
        "and",
        "of",
        "in",
        "on",
        "with",
    }


@torch.no_grad()
def evaluate(sp, rows, labels, limit=16):
    # Select by window, never by performance. A wrong prefix has a different caption.
    if len({labels[i] for i in rows}) < 2:
        raise ValueError("need distinct target captions")
    ids = list(rows)
    if limit and len(ids) > limit:
        ids = [ids[round(j * (len(ids) - 1) / (limit - 1))] for j in range(limit)]
    metrics = []
    for i in ids:
        y = labels[i]
        j = next(j for j in rows if labels[j] != y)
        z = rows[i]["pred"]
        good = sp.ce(z, y).item()
        wrong = sp.ce(rows[j]["pred"], y).item()
        blank = sp.ce(z, y, blank=True).item()
        teacher = sp.ce(rows[i]["teacher"], y).item()
        phrase = sp.describe(z)
        v = semantic(sp.tok, sp.lm, [phrase or " ", y])
        semantic_match = (1 + float(v[0] @ v[1])) / 2 if phrase else 0.0
        a, b = words(phrase), words(y)
        hit = len(a & b)
        metrics.append(
            dict(
                ce=good,
                teacher_ce=teacher,
                wrong_ce=wrong,
                blank_ce=blank,
                semantic=semantic_match,
                recall=hit / max(1, len(b)),
                precision=hit / max(1, len(a)),
            )
        )
    r = {k: mean(t[k] for t in metrics) for k in metrics[0]}
    r["n"] = len(ids)
    r["gain"] = min(r["blank_ce"], r["wrong_ce"]) - r["ce"]
    r["output_score"] = (
        0.2 * math.exp(-r["ce"])
        + 0.25 * r["semantic"]
        + 0.3 * (1 + math.tanh(r["gain"])) / 2
        + 0.2 * r["recall"]
        + 0.05 * r["precision"]
    )
    r["grounded"] = r["gain"] > 0
    return r
