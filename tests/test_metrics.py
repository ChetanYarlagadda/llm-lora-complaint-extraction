"""Field scores, exact match, bootstrap, Holm and the label-noise / model-error split on hand-checked examples."""

import math

import numpy as np

from extractlab import metrics as M


def rec(components, crash=False, fire=False, injured=0, deaths=0):
    return {"components": components, "crash": crash, "fire": fire, "injured": injured, "deaths": deaths}


GOLD = [rec(["ENGINE"]), rec(["AIR BAGS", "STRUCTURE"], crash=True, injured=2), rec(["ELECTRICAL SYSTEM"], fire=True)]


def test_perfect_and_invalid_predictions():
    s = M.score(GOLD, GOLD)
    assert s["exact_match"] == 1 and s["components_f1"] == 1 and s["crash_f1"] == 1 and s["valid_rate"] == 1
    assert math.isnan(s["deaths_f1"])  # no positives anywhere: undefined, ignored by the macro mean
    assert s["macro_field_f1"] == 1
    bad = M.score(GOLD, [None, None, None])
    assert bad["valid_rate"] == 0 and bad["exact_match"] == 0 and bad["components_f1"] == 0


def test_hand_computed_scores():
    pred = [rec(["ENGINE", "POWER TRAIN"]),                      # 1 TP, 1 FP
            rec(["AIR BAGS"], crash=True, injured=1),             # 1 TP, 1 FN; injury count wrong but "any" right
            rec(["ELECTRICAL SYSTEM"], fire=False, crash=True)]   # fire FN, crash FP
    s = M.score(GOLD, pred)
    assert np.isclose(s["components_precision"], 3 / 4) and np.isclose(s["components_recall"], 3 / 4)
    assert np.isclose(s["crash_f1"], 2 / 3)          # 1 TP, 1 FP
    assert s["fire_f1"] == 0 and s["injured_f1"] == 1
    assert np.isclose(s["injured_count_acc"], 2 / 3)
    assert s["exact_match"] == 0


def test_bootstrap_and_holm():
    gold = [rec(["ENGINE"], crash=i % 3 == 0) for i in range(60)]
    pred = [rec(["ENGINE"], crash=(i % 3 == 0) != (i % 10 == 0)) for i in range(60)]
    m = M.stats_matrix(gold, pred)
    draws = M.bootstrap_draws(len(gold), 500, seed=1)
    assert draws.shape == (500, 60) and (draws.sum(axis=1) == 60).all()
    boots = M.bootstrap_scores(m, draws)
    lo, hi = M.ci(boots["crash_f1"])
    point = M.score(gold, pred)["crash_f1"]
    assert lo <= point <= hi < 1
    assert M.paired_p(np.zeros(100) + 0.1) == 0.0 and M.paired_p(np.linspace(-1, 1, 101)) > 0.9
    assert np.allclose(M.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_noise_vs_error_split():
    nhtsa = [rec(["ENGINE", "ELECTRICAL SYSTEM"], crash=True)]
    reference = [rec(["ENGINE"], crash=True)]
    model = [rec(["ENGINE"], crash=False)]
    d = M.noise_vs_error(nhtsa, reference, model).set_index("decision")
    # Model drops ELECTRICAL SYSTEM, which the narrative does not support: label noise.
    assert d.at["component:ELECTRICAL SYSTEM", "kind"] == "label noise"
    # Model misses a crash that both the NHTSA field and the narrative report: model error.
    assert d.at["crash", "kind"] == "model error"
    assert len(d) == 2
