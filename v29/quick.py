"""CPU companion when the baseline has already been measured. Read 64 fit pairs per seed."""

import torch

from v20.common import digest
from v23d.audit import require
from v26.run import main
from v26.study import collect, robustness, score, validate
from v27 import events

from . import study, transfer


class Quick(study.Experiment):
    EDITION = "v29quick"
    TRACKS = ("cpu",)
    FIT_LIMIT = study.MAIN

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev):
        require(net is None and dev.type == "cpu", "CPU only")
        validate(data, fit_pairs, test_pairs)
        p = [data.rows[i]["video_id"].split("_")[0] for i, _ in fit_pairs]
        order = transfer.balanced(p, digest(p))[: self.FIT_LIMIT]
        require(len(order) == self.FIT_LIMIT, "not enough pairs")
        pairs = [fit_pairs[i] for i in order]
        f, y, people = collect(None, data, pairs, dev, "fit", extra=events.event_inputs)
        key = f"balanced_{self.FIT_LIMIT}"
        # The order is already the one used in the full matched study.
        fit = {
            key: {
                "level": transfer.level(f, y),
                "participants": len(set(people)),
                "selection": digest(order),
                "models": {
                    k: transfer.train(f, y, people, k)
                    for k in ("sync", "visual", "shift", "rotate")
                },
            }
        }
        x, t, who = self._search(None, data, test_pairs, dev)
        scores, info = study.evaluate(fit, x, t, who, main=self.FIT_LIMIT)
        scores.update(
            score({"mean": x["level"][:, :1].double().expand(-1, 4, -1)}, t, who)
        )
        primary = key + "_residual"
        return {
            "main": primary,
            "scores": scores,
            "checks": study.checks(scores, self.FIT_LIMIT, quick=True),
            "budgets": info,
            "fit_digest": digest(pairs),
            "search_participants": len(set(who)),
            "min_omit_one_person_skill": robustness(scores[primary]),
            "reused_search_batches": len(test_pairs) if self._hits else 0,
            "backbone_batches": 0,
        }


if __name__ == "__main__":
    main(extension=Quick())
