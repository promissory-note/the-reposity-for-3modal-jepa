import json
import pytest
from v16_evolve import race
from v16_check import config
from tav_jepa.training.v16_search import initial, propose
from tav_jepa.training.v16_score import PROXY, RELEASE, score, gate, ability


@pytest.mark.parametrize("release", [False, True])
def test_efficiency_alone_cannot_win(release):
    w = RELEASE if release else PROXY
    b = dict.fromkeys(w, 0.5)
    a = dict(b, efficiency=1.0)
    assert score(a, w) > score(b, w)
    assert ability(a, w) == ability(b, w)
    assert not gate(a, b, release=release)["accepted"]
    assert gate(dict(a, future=0.6), b, release=release)["accepted"]


def test_no_quality_improvement_no_long_run(tmp_path):
    base = dict.fromkeys(PROXY, 0.5)

    def runner(name, recipe, fold, seed):
        assert fold == "search"
        return base if name == "search_00" else dict(base, efficiency=1.0)

    check = race(runner, tmp_path, 7, 42)
    assert not check["accepted"]
    assert json.loads((tmp_path / "recipe.json").read_text()) == initial(config())
    assert not json.loads((tmp_path / "guard.json").read_text())["evaluated"]


def test_unsafe_parent_excluded():
    base = dict.fromkeys(PROXY, 0.5)
    recipe = initial(config())
    changed = dict(recipe, text=2.0)
    history = [
        dict(recipe=recipe, metrics=base),
        dict(recipe=changed, metrics=dict(base, efficiency=1.0)),
    ]
    assert propose(history, 42)[0]["text"] == recipe["text"]


def test_rank_by_performance_then_guard(tmp_path):
    base = dict.fromkeys(PROXY, 0.5)
    trials = {}

    def runner(name, recipe, fold, seed):
        if fold == "search":
            trials[name] = recipe
        if name == "search_01":
            return dict(base, efficiency=1.0, future=0.52)
        if name == "search_02":
            return dict(base, efficiency=0.4, future=0.55)
        if name == "guard_candidate":
            assert recipe == trials["search_02"]
            return dict(base, future=0.55, memory=0.46)
        return base

    check = race(runner, tmp_path, 2, 42)
    assert check["search_pass"] and not check["accepted"]
    assert check["regressions"] == ["memory"]
