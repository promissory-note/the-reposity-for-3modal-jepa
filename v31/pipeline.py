"""Use V30's exact input schedules without changing any previous archive contracts."""

import torch

from v20.common import digest
from v23d.audit import require
from v26.study import collect, robustness, score, validate
from v27 import events
from v28.study import Experiment as History
from v29 import study as budgets
from v29 import transfer
from v30 import study as axis


def short_fit(data, pairs, dev):
    p = [data.rows[i]["video_id"].split("_")[0] for i, _ in pairs]
    order = transfer.balanced(p, digest(p))[: budgets.MAIN]
    require(len(order) == budgets.MAIN, "not enough fit pairs")
    selected = [pairs[i] for i in order]
    f, y, people = collect(None, data, selected, dev, "fit", extra=events.event_inputs)
    fit = {
        "level": transfer.level(f, y),
        "participants": len(set(people)),
        "selection": digest(order),
        "models": {m: transfer.train(f, y, people, m) for m in axis.MODES},
    }
    return {axis.KEY: fit}, people, digest(selected)


def save_baseline(row, tag, main, rules):
    row[tag + "_main"] = main
    row[tag + "_checks"] = rules
    row[tag + "_min_omit_one_person_skill"] = robustness(row["scores"][main])


class Matched(History):
    """Extensions train on contrasts of 64 balanced fit pairs, predict on single windows."""

    SHORT = False

    @torch.no_grad()
    def study(self, net, data, fit_pairs, test_pairs, dev):
        fits = {}

        def train(records, people):
            fits.update(records)
            bank = fits[axis.KEY]
            # Neither search labels nor test windows enter any estimator.
            models = bank["models"]
            return axis.train(bank, people), self.fit(models, people)

        if self.SHORT:
            require(net is None and dev.type == "cpu", "CPU only")
            validate(data, fit_pairs, test_pairs)
            records, people, fit_digest = short_fit(data, fit_pairs, dev)
            base, new = train(records, people)
            x, t, p = self._search(None, data, test_pairs, dev)
            row = {
                "fit_digest": fit_digest,
                "backbone_batches": 0,
                "search_participants": len(set(p)),
                "reused_search_batches": len(test_pairs) if self._hits else 0,
                "scores": score(
                    {"mean": x["level"][:, :1].double().expand(-1, 4, -1)}, t, p
                ),
            }
        else:
            base = new = None

            def on_fit(f, y, people):
                nonlocal base, new
                order = transfer.balanced(people, digest(people))[: budgets.MAIN]
                records = budgets.learn(f, y, people)
                require(
                    records[axis.KEY]["selection"] == digest(order), "unmatched subset"
                )
                base, new = train(records, [people[i] for i in order])

            row = super().study(net, data, fit_pairs, test_pairs, dev, on_fit=on_fit)
            save_baseline(row, "v28", row["main"], row["checks"])
        x, t, p = self._bank
        scores = row["scores"]
        previous, row["budgets"] = budgets.evaluate(fits, x, t, p)
        require(scores.keys().isdisjoint(previous), "duplicate baselines")
        scores.update(previous)
        save_baseline(
            row, "v29", axis.PREVIOUS, budgets.checks(scores, quick=self.SHORT)
        )
        form = fits[axis.KEY]
        scores.update(score(axis.predict(base, form, x), t, p))
        row["axis_gains"] = {k: v.tolist() for k, v in base["sync"].items()}
        save_baseline(row, "v30", axis.MAIN, axis.checks(scores))
        level = form["level"].T @ x["level"].double()
        extra, details = self.infer(new, x, level)
        require(scores.keys().isdisjoint(extra), "duplicate endpoint")
        scores.update(score(extra, t, p))
        row.update(
            main=self.MAIN,
            checks=self.checks(scores),
            details=details,
            min_omit_one_person_skill=robustness(scores[self.MAIN]),
        )
        return row
