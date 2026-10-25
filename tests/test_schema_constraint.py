"""Record schema, parser, grammar and the token-level constrained decoder (with a toy tokenizer, no model)."""

import json

import regex
import torch

from extractlab.lora import RegexConstraint
from extractlab.schema import (FAMILY_NAMES, ComplaintRecord, component_family, json_schema, output_regex,
                               parse_output)


def test_canonical_json_round_trips_and_matches_grammar():
    rec = ComplaintRecord(components=["STEERING", "AIR BAGS", "STEERING"], crash=True, fire=False, injured=2, deaths=0)
    text = rec.to_json()
    assert json.loads(text)["components"] == ["AIR BAGS", "STEERING"]  # de-duplicated, vocabulary order
    assert regex.fullmatch(output_regex(), text)
    assert parse_output(text) == (rec.as_dict(), "")


def test_parser_error_categories():
    ok = {"components": ["ENGINE"], "crash": False, "fire": True, "injured": 0, "deaths": 0}
    assert parse_output("```json\n" + json.dumps(ok) + "\n```")[0] == ok
    assert parse_output("The answer is {") == (None, "not JSON")
    assert parse_output("[1, 2]") == (None, "not an object")
    assert parse_output(json.dumps({**ok, "components": ["BRAKES"]}))[1] == "unknown component"
    assert parse_output(json.dumps({**ok, "crash": "yes"}))[1] == "wrong type or range"
    assert parse_output(json.dumps({**ok, "injured": -1}))[1] == "wrong type or range"
    assert parse_output(json.dumps({k: v for k, v in ok.items() if k != "fire"}))[1] == "missing field"
    assert parse_output(json.dumps({**ok, "speed": 30}))[1] == "extra field"
    too_many = {**ok, "components": FAMILY_NAMES[:4]}
    assert parse_output(json.dumps(too_many))[0] is None


def test_component_family_mapping():
    assert component_family("SERVICE BRAKES, HYDRAULIC:ANTILOCK/TRACTION CONTROL") == "SERVICE BRAKES"
    assert component_family("ENGINE AND ENGINE COOLING:ENGINE") == "ENGINE"
    assert component_family("EXTERIOR LIGHTING:HEADLIGHTS") == "LIGHTING"
    assert component_family("LANE DEPARTURE: BLIND SPOT DETECTION") == "LANE DEPARTURE"
    assert component_family("TIRES:TREAD/BELT") == "WHEELS AND TIRES"
    assert component_family("Chest Clip, Buckle, Harness") == "UNKNOWN OR OTHER"
    schema = json_schema()
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["properties"]["components"]["items"]["enum"] == FAMILY_NAMES


class ToyTokenizer:
    """Character-chunk vocabulary: just enough of the tokenizer interface for RegexConstraint."""

    def __init__(self, pieces: list[str]):
        self.pieces = pieces + ["<|im_end|>", "<|endoftext|>"]
        self.name_or_path = "toy-" + str(hash(tuple(pieces)))
        self.all_special_ids = [len(pieces), len(pieces) + 1]
        self.added_tokens_decoder = {}
        self.pad_token_id = len(pieces) + 1

    def __len__(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def convert_tokens_to_ids(self, tok):
        return self.pieces.index(tok)


def _greedy(proc: RegexConstraint, tok: ToyTokenizer, preferred: list[str], steps: int = 60) -> str:
    """Decode with scores that prefer ``preferred`` pieces in order (an adversarial 'model')."""
    ids = torch.tensor([[0]])  # one dummy prompt token
    rank = {p: i for i, p in enumerate(preferred)}
    for _ in range(steps):
        scores = torch.tensor([[-float(rank.get(p, 100 + j)) for j, p in enumerate(tok.pieces)]])
        nxt = int(proc(ids, scores).argmax())
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
        if nxt == proc.eos:
            break
    return tok.decode([i for i in ids[0, 1:].tolist() if i != proc.eos])


def test_constraint_forces_a_valid_record_even_from_a_bad_model():
    pieces = ['{"components": [', '"ENGINE"', '"FOO"', ', ', '], ', '"crash": ', 'true', 'false', 'maybe', ', "fire": ',
              ', "injured": ', ', "deaths": ', '0', '1', '}', ' ', '\n', 'x']
    tok = ToyTokenizer(pieces)
    proc = RegexConstraint(tok, prompt_len=1, top_k=3)
    # The 'model' most wants newlines, junk, an unknown name and an early closing brace; the constraint must pick the
    # best-scoring piece that keeps the text a valid prefix at every step and stop exactly when the record is complete.
    preferred = ['\n', 'x', '"FOO"', 'maybe', '}', ', "deaths": ', ', "injured": ', ', "fire": ', '"crash": ', '"ENGINE"',
                 '], ', '{"components": [', 'true', '1', 'false', '0', ', ', ' ']
    out = _greedy(proc, tok, preferred)
    assert out == '{"components": ["ENGINE"], "crash": true, "fire": true, "injured": 1, "deaths": 1}'
    assert parse_output(out)[1] == ""
    assert regex.fullmatch(output_regex(), out)


def test_ranked_breaks_ties_like_argmax():
    from extractlab.lora import ranked

    row = torch.tensor([0.0, 2.0, 5.0, 5.0, 1.0, 5.0])
    order = ranked(row, 2)
    assert order[:3] == [2, 3, 5] and order[0] == int(torch.argmax(row))
    # with a tie between an invalid and a valid best token, the constraint must not count an intervention
    pieces = ['{"components": [', '"ENGINE"', '"FOO"']
    tok = ToyTokenizer(pieces)
    proc = RegexConstraint(tok, prompt_len=1, top_k=2)
    scores = torch.tensor([[1.0, 1.0, 1.0, -9.0, -9.0]])  # three-way tie; id 0 is the only valid first piece
    out = proc(torch.tensor([[0]]), scores)
    assert int(out.argmax()) == 0 and proc.interventions == 0 and proc.steps == 1
