"""Keyword rules, probability-to-record conversion, threshold tuning and the FastAPI service (keyword backend)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from extractlab import classifiers as clf
from extractlab.schema import FAMILY_NAMES


def test_keyword_rules_respect_negation_and_hypotheticals():
    r = clf.keyword_record("The car crashed into a pole and my wife was injured. The airbags did not deploy.")
    assert r["crash"] and r["injured"] == 1 and "AIR BAGS" in r["components"]
    r = clf.keyword_record("The transmission slips. This could cause a crash or a fire. No injuries were reported.")
    assert not r["crash"] and not r["fire"] and r["injured"] == 0 and r["components"] == ["POWER TRAIN"]
    assert clf.keyword_record("Something is wrong.")["components"] == ["UNKNOWN OR OTHER"]
    assert "WHEELS AND TIRES" not in clf.keyword_record("The steering wheel shakes.")["components"]


def test_records_from_probs_rules():
    n = len(clf.LABELS)
    th = np.full(n, 0.5)
    p = np.zeros((2, n))
    p[0, :4] = [0.9, 0.8, 0.7, 0.6]           # four families above threshold -> keep the top three
    p[0, -4:] = [0.9, 0.1, 0.6, 0.2]          # crash, any injury
    p[1, 5] = 0.3                             # nothing above threshold -> most likely family
    a, b = clf.records_from_probs(p, th)
    assert a["components"] == FAMILY_NAMES[:3] and a["crash"] and not a["fire"] and a["injured"] == 1 and a["deaths"] == 0
    assert b["components"] == [FAMILY_NAMES[5]] and not b["crash"]


def test_label_matrix_and_thresholds():
    df = pd.DataFrame({"components": [["ENGINE"], ["AIR BAGS", "STEERING"]], "crash": [False, True], "fire": [False, False],
                       "injured": [0, 3], "deaths": [0, 0]})
    y = clf.label_matrix(df)
    assert y.shape == (2, 24) and y[0, FAMILY_NAMES.index("ENGINE")] == 1 and y[1, -4:].tolist() == [1, 0, 1, 0]
    rng = np.random.default_rng(0)
    yy = (rng.random((200, 3)) < 0.3).astype(float)
    probs = np.clip(yy * 0.35 + rng.random((200, 3)) * 0.3, 0, 1)  # positives score 0.35-0.65, negatives 0-0.3
    th = clf.tune_thresholds(probs, yy)
    assert ((th > 0.25) & (th <= 0.4)).all()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("EXTRACTLAB_BACKEND", "keyword")
    from app import main

    main.get_extractor.cache_clear()
    yield TestClient(main.app)
    main.get_extractor.cache_clear()


def test_api_extract_and_validation(client):
    assert client.get("/health").json() == {"status": "ok", "backend": "keyword"}
    assert "components" in client.get("/schema").json()["schema"]["properties"]
    r = client.post("/extract", json={"narrative": "While driving, the engine caught fire and burned."})
    assert r.status_code == 200
    body = r.json()
    assert body["record"]["fire"] is True and "ENGINE" in body["record"]["components"] and body["backend"] == "keyword"
    assert client.post("/extract", json={"narrative": ""}).status_code == 422
