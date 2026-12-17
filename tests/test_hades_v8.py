import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from tav_jepa.models.science import combine, context_stats, routed
from tav_jepa.models.science_text import chunks, verbalize
from tav_jepa.science_qa import ScienceQA, layout
from tav_jepa.science_recall import ConceptQA
from tav_jepa.science_stream import GuardedStream, uniform
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_concepts import (
    concept_table,
    concept_vectors,
    masked_pairs,
)
from tav_jepa.training.science_data import arc_rows, key, sciq_row
from tav_jepa.training.science_fit import calibrate, center_frame, fit_router, partition
from tav_jepa.training.science_lexicon import encode_lexicon, fit_lexicon, solve
from tav_jepa.training.science_memory import Evidence

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/hades_v8"


def test_tokens():
    assert verbalize("A 2.5°C + 3-D") == "a two point five degrees c plus three minus d"
    assert verbalize("heat-resistant cells?") == "heat resistant cells"

    class Tokenizer:
        def encode(self, text, out_type):
            return list(range(len(text.split())))

    assert list(chunks(Tokenizer(), ["a b c d e", "f g"], 2)) == [
        (0, [0, 1]),
        (0, [2, 3]),
        (0, [4]),
        (1, [0, 1]),
    ]
    with pytest.raises(ValueError):
        list(chunks(Tokenizer(), ["a"], 0))


def test_no_answer_order_signal():
    r = {
        "question": "When?",
        "correct_answer": "morning",
        "distractor1": "night",
        "distractor2": "noon",
        "distractor3": "evening",
    }
    item = sciq_row(r, 50)
    assert item.choices[item.gold] == "morning"
    assert item.choices == sciq_row(r, 3).choices
    assert key(" WHEN ?") == key(item.question)
    assert (
        partition([item, sciq_row({**r, "question": " WHEN ?"}, 2)]).unique().numel()
        == 1
    )
    q = {
        "stem": "sun",
        "choices": [{"label": "1", "text": "a"}, {"label": "2", "text": "b"}],
    }
    raw = json.dumps({"question": q, "answerKey": "2", "id": "a"}).encode()
    assert next(arc_rows(raw, "arc")).gold == 1


@pytest.mark.parametrize(
    "bad",
    [[], [("x", ["a"])], [("", ["a", "b"])], [("q", ["a", "  "])], [("q", ["a"] * 6)]],
)
def test_invalid_layout(bad):
    with pytest.raises(ValueError):
        layout(bad)


def test_whitening_fitted_only_on_unique_training_rows():
    x = torch.randn(12, 8)
    idx = torch.arange(9)
    f = center_frame(x, idx, 5)
    x[9:] = 1.0e8
    g = center_frame(x, torch.cat([idx, idx[:3]]), 5)
    torch.testing.assert_close(f, g)
    with pytest.raises(ValueError):
        center_frame(torch.ones_like(x), idx)


def test_sparse_cg_matches_ridge():
    x = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1], [1, 2, 3]], dtype=np.float32)
    y = np.eye(4, dtype=np.float32)
    pred = solve(csr_matrix(x), y)
    exact = np.linalg.solve(x.T @ x + np.eye(3), x.T @ y)
    np.testing.assert_allclose(pred, exact, atol=1e-5)


def test_lexicon_ignores_heldout_rows():
    sentences = [
        "light here",
        "light there",
        "stone here",
        "stone there",
        "plasma plasma",
    ]
    y = torch.randn(5, 3)
    pack = fit_lexicon(sentences, y, torch.arange(4))
    assert "w:plasma" not in pack["vocab"]
    assert encode_lexicon(pack, ["$?!"]).abs().sum() == 0


def test_retrieval_and_masked_prediction():
    facts = [
        "Plants convert sunlight into energy",
        "A bicycle has wheels",
        "water heats up",
    ]
    index = Evidence(facts)
    x = index.query([("Plants energy", ["sunlight", "bicycle"])])
    assert x[0, 0, 0] > 0 and x[0, 1, 0] == 0
    assert np.all(x[0, 2:] == 0)
    vocab, idf, t = masked_pairs(facts, minimum=1)
    assert not t.diagonal().any()
    assert t[vocab["plant"], vocab["sunlight"]] > 0
    table = concept_table(vocab, idf, t, None, 42)
    z, q = concept_vectors(table, ["sunlight", "plant", ""])
    assert q[0] @ z[1] > 0
    assert z[-1].sum() == 0


def test_padding_and_permutation():
    items = [("what?", ["wind", "cloud"]), ("why 5", ["sun", "star", "rain"])]
    _, _, mask = layout(items)
    z = torch.randn(2, 5, 2)
    gold = torch.tensor([1, 2])
    params = calibrate({"a": z}, mask, gold, ("a",))
    result = combine({"a": z}, mask, params)
    z[~mask] = 1000
    torch.testing.assert_close(combine({"a": z}, mask, params), result)
    assert (result[~mask] == -1.0e4).all()
    stats = context_stats(items, z, mask)
    w = fit_router({"a": z}, mask, gold, stats, ("a",))
    normal = routed({"a": z}, mask, stats, w)
    swapped = routed({"a": z.flip(1)}, mask.flip(1), stats, w)
    torch.testing.assert_close(normal, swapped.flip(1))


def test_frozen_files_and_no_world_needed():
    expected = json.loads((ROOT / "reports/HADES_V8_RELEASE.json").read_text())[
        "weights"
    ]
    assert len(expected) == 6
    for name, digest in expected.items():
        assert file_sha256(WEIGHTS / name) == digest
    q = "What do plants use to make food?"
    opts = ["sunlight", "plastic", "metal", "glass"]
    for reader, name in [
        (ScienceQA(WEIGHTS, modes=["lex"]), "lex"),
        (ConceptQA(WEIGHTS), "concept"),
    ]:
        logits = reader.predict([(q, opts), (q, opts[::-1])])[name]
        torch.testing.assert_close(logits[0, :4], logits[1, :4].flip(0))
        assert logits[0, 4] == -1.0e4
    with pytest.raises(ValueError):
        ScienceQA(WEIGHTS, modes=["unknown"])
    with pytest.raises(ValueError):
        ScienceQA(WEIGHTS)


def test_guard_and_delayed_labels():
    g = GuardedStream(2)
    x = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    ticket, score = g.issue(0, x)
    torch.testing.assert_close(score, uniform(x.double()))
    with pytest.raises(ValueError):
        g.feedback(ticket, 0, 0, 0, approved=True)
    with pytest.raises(ValueError):
        g.feedback(ticket, 1, 1, 0, approved=False)
    g.feedback(ticket, 1, 1, 0, approved=True)
    assert not g.active
    for i in range(1, 18):
        t, _ = g.issue(i, x)
        g.feedback(t, i + 1, i + 1, 0, approved=True)
    assert g.active
    t, score = g.issue(18, x)
    assert int(score.argmax()) == 0
    g.expire(t)
    assert not g.predictions and not g.online.pending
    with pytest.raises(KeyError):
        g.feedback(t, 19, 19, 1, approved=True)
