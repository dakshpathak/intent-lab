from intentlab.data import INTENTS, generate, load_test


def test_generation_is_deterministic():
    assert generate(n_per_intent=20, seed=1) == generate(n_per_intent=20, seed=1)


def test_every_intent_is_covered():
    labels = {r["label"] for r in generate(n_per_intent=20)}
    assert labels == set(INTENTS)
    assert {r["label"] for r in load_test()} == set(INTENTS)


def test_no_test_sentence_leaks_into_training():
    train = {r["text"] for r in generate()}
    assert not [r for r in load_test() if r["text"] in train]
