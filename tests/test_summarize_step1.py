"""The step-1 verdict follows the one-pager's reading of the 9.3 failure criterion."""

from scripts.summarize_step1 import THRESHOLD, WORST, verdict

PASS = {k: t + 0.001 for k, t in THRESHOLD.items()}


def test_confirmed_needs_one_candidate_passing_i1_and_i2():
    assert verdict({"ladder_free": PASS, "ladder_label": {**PASS, "i1_recall": 0.0}})[0] == "confirmed"


def test_refuted_when_no_candidate_passes_i2_or_matches_a_baseline_on_i1():
    weak = {**PASS, "i2_class_swap_slant_corr": 0.5, "i1_recall": WORST["i1_recall"] - 0.01}
    assert verdict({"ladder_free": weak, "ladder_label": weak, "ladder_handcrafted": PASS})[0] == "refuted"


def test_partial_when_a_candidate_matches_the_weaker_baseline_on_i1_only():
    i1_only = {**PASS, "i2_class_swap_slant_corr": 0.5, "i1_recall": WORST["i1_recall"] + 0.01}
    assert verdict({"ladder_free": i1_only, "ladder_label": i1_only})[0] == "partial"


def test_implausible_candidate_claims_nothing():
    assert verdict({"ladder_free": {**PASS, "plausibility": 0.5}})[0] == "refuted"
