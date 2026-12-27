"""Sanity check with known probabilities. Entirely synthetic, no video or model files."""

import json

import torch

from . import Futures, kernel_loss, metrics


def toy(n, gen, null):
    # A cue in the relationship between seconds 1 and 4, under random orientations.
    h = torch.randn(n, 4, 16, generator=gen)
    c = torch.randint(2, (n,), generator=gen)
    h[:, 3] = (2 * c[:, None] - 1) * h[:, 0]
    h = h.repeat_interleave(4, dim=1)
    law = torch.tensor([[0.65, 0.25, 0.10], [0.10, 0.30, 0.60]])[c]
    if null:
        law = torch.full_like(law, 1 / 3)
    outcome = torch.multinomial(law, 1, generator=gen).squeeze(1)
    # All paths start from the same baseline and bend towards different directions.
    q = torch.zeros(n, 16, 16)
    q[:, :, 0] = 4
    support = q[:1].expand(3, -1, -1).clone()
    support[range(3), :, torch.arange(1, 4)] = torch.linspace(0, 8, 16)
    support = torch.nn.functional.normalize(support, dim=-1) * 4
    return h, q, support[outcome], law, support, c


def run(seed=43, steps=800, null=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    heads = {}
    for name, k, structure in [
        ("one", 1, True),
        ("three_plain", 3, False),
        ("three_rel", 3, True),
    ]:
        torch.manual_seed(seed)
        head = Futures(16, k, structure)
        heads[name] = (head, torch.optim.AdamW(head.parameters(), lr=0.005))
    for _ in range(steps):
        h, q, target, _, _, _ = toy(48, gen, null)
        for head, opt in heads.values():
            opt.zero_grad(set_to_none=True)
            loss = kernel_loss(*head(h, q), target).mean()
            loss.backward()
            opt.step()
    h, q, target, law, support, c = toy(2048, gen, null)
    result = {}
    with torch.no_grad():
        for name, (head, _) in heads.items():
            paths, p = head(h, q)
            r = metrics(paths, p, target)
            # Match frozen predictions to known prototypes, never to realized labels.
            ids = (paths[:, :, None] - support).square().mean((-1, -2)).argmin(2)
            aligned = torch.zeros_like(law).scatter_add_(1, ids, p)
            r["probability_mae"] = (aligned - law).abs()
            result[name] = {k: round(v.mean().item(), 6) for k, v in r.items()}
            result[name]["estimated_laws"] = [
                aligned[mask].mean(0).tolist() for mask in (c == 0, c == 1)
            ]
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                label: {s: run(s, null=null) for s in [43, 44, 45]}
                for label, null in [("signal", False), ("null", True)]
            },
            indent=2,
        )
    )
