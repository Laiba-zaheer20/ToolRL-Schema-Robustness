import json
import random
from pathlib import Path

from schema_perturb import naming
from schema_perturb.perturb import VOCAB_DIR, load_phrase_rules, load_synonyms


def test_tokenize_styles():
    assert naming.tokenize("get_weather_info") == ["get", "weather", "info"]
    assert naming.tokenize("getWeatherInfo") == ["get", "Weather", "Info"]
    assert naming.tokenize("Search Books") == ["Search", "Books"]
    assert naming.tokenize("HTTPRequest") == ["HTTP", "Request"]
    assert naming.join(["get", "weather"], "camel") == "getWeather"


def test_synonym_rename_always_changes_name():
    syn = load_synonyms("train")
    rng = random.Random(0)
    for name in ["get_weather", "advanced", "Search Books", "x", "calculateBMI", "M4.5+ Earthquakes"]:
        for _ in range(20):
            assert naming.synonym_rename(name, syn, rng) != name


def test_train_and_heldout_vocab_disjoint():
    """Held-out synonyms must never be produced by training perturbations."""
    raw = json.loads((VOCAB_DIR / "synonyms.json").read_text(encoding="utf-8"))
    train_words, heldout_words = set(), set()
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        train_words.update(w.lower() for w in v["train"])
        heldout_words.update(w.lower() for w in v["heldout"])
    assert not (train_words & heldout_words), sorted(train_words & heldout_words)


def test_phrase_rules_compile():
    assert load_phrase_rules("train") and load_phrase_rules("heldout")
