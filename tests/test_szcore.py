"""M5 P2: SzCORE-convention event scoring (Dan et al., Epilepsia 2024, PMID 39292446).

Every expected number below is hand-derived in the comment above the assertion
(house TAES style) -- no value is copied out of a run. The point of these tests is
to PIN the boundary semantics the code actually implements, several of which are
strictly tighter than the naive reading of "30 s of pre-ictal tolerance":

  * Matching requires STRICTLY POSITIVE overlap with the tolerance-extended
    reference. A boundary-touching alarm (zero-width contact) is NOT credited.
  * Because an alarm has duration, the tolerance constrains the END of the alarm
    (pre-ictal side) and the START of the alarm (post-ictal side), not the side
    named in prose. An alarm STARTING 31 s before onset is still detected if it
    reaches past onset - 30. What is missed is an alarm lying wholly outside.
  * merge uses a strict gap < merge_gap_sec; split uses a strict
    duration > split_max_sec. Both boundaries (exactly 90 s, exactly 300 s)
    fall on the "do nothing" side.
  * Merge runs BEFORE split, so the two are not inverses: merging can create an
    event long enough to be split into more units than we started with.
"""
import math

import pytest

from sdlib.config import DEFAULT_CONFIG
from sdlib.evaluate import (
    SZCORE_COUNT_KEYS,
    SZCORE_DEFAULTS,
    summarize_event_counts,
    szcore_add,
    szcore_counts,
    szcore_event_metrics,
    szcore_extend_references,
    szcore_merge_predictions,
    szcore_params,
    szcore_split_predictions,
    szcore_summarize,
)


# --- (a) pre-ictal tolerance (default 30 s) ---------------------------------
# One seizure at 100-140 s. Extended reference = (100 - 30, 140 + 60) = (70, 200).

def test_preictal_alarm_starting_exactly_30s_early_is_a_detection():
    """Alarm (70, 80) starts exactly 30 s before onset.
    overlap((70,80),(70,200)) = min(80,200) - max(70,70) = 10 s > 0 -> detected,
    and the unit is a true alarm, so no false alarm is charged."""
    c = szcore_counts([(70.0, 80.0)], [(100.0, 140.0)])
    assert c["szcore_n_detected_events"] == 1
    assert c["szcore_n_true_alarms"] == 1
    assert c["szcore_n_false_alarms"] == 0


def test_preictal_31s_early_still_detects_because_the_alarm_has_duration():
    """PINNED, and NOT the naive reading. Alarm (69, 79) STARTS 31 s before
    onset, but it ends at 79 s, which is inside (70, 200):
    overlap = min(79,200) - max(69,70) = 79 - 70 = 9 s > 0 -> still detected.
    The tolerance bounds where the alarm may REACH, not where it may begin."""
    c = szcore_counts([(69.0, 79.0)], [(100.0, 140.0)])
    assert c["szcore_n_detected_events"] == 1
    assert c["szcore_n_false_alarms"] == 0


def test_preictal_alarm_wholly_outside_the_window_is_a_miss():
    """Alarm (50, 69) ends 1 s before the extended onset 70 s.
    overlap = min(69,200) - max(50,70) = 69 - 70 < 0 -> clamped to 0 -> miss,
    and the unit becomes a false alarm."""
    c = szcore_counts([(50.0, 69.0)], [(100.0, 140.0)])
    assert c["szcore_n_true_events"] == 1
    assert c["szcore_n_detected_events"] == 0
    assert c["szcore_n_true_alarms"] == 0
    assert c["szcore_n_false_alarms"] == 1


def test_preictal_zero_width_touch_at_the_tolerance_edge_is_not_credited():
    """PINNED boundary: alarm (55, 70) ends exactly at onset - 30 = 70 s.
    overlap = min(70,200) - max(55,70) = 0, and the rule is overlap > 0.0, so a
    touch is a MISS, not a detection."""
    c = szcore_counts([(55.0, 70.0)], [(100.0, 140.0)])
    assert c["szcore_n_detected_events"] == 0
    assert c["szcore_n_false_alarms"] == 1


def test_extend_references_clamps_start_at_zero():
    """Seizure at 10-20 s: 10 - 30 = -20 s is not a real recording time, so the
    extended start is clamped to 0. End = 20 + 60 = 80."""
    assert szcore_extend_references([(10.0, 20.0)], 30.0, 60.0) == [(0.0, 80.0)]
    assert szcore_extend_references([(100.0, 120.0)], 30.0, 60.0) == [(70.0, 180.0)]


# --- (b) post-ictal tolerance (default 60 s) --------------------------------
# Same seizure 100-140 s, extended reference (70, 200); 200 = offset + 60.

def test_postictal_alarm_59s_after_offset_is_a_detection():
    """Alarm (199, 209) begins 59 s after offset 140 s.
    overlap = min(209,200) - max(199,70) = 200 - 199 = 1 s > 0 -> detected."""
    c = szcore_counts([(199.0, 209.0)], [(100.0, 140.0)])
    assert c["szcore_n_detected_events"] == 1
    assert c["szcore_n_false_alarms"] == 0


def test_postictal_alarm_starting_exactly_60s_after_offset_is_not_credited():
    """PINNED boundary, mirror of the pre-ictal touch: alarm (200, 210) begins
    exactly at offset + 60 = 200 s. overlap = min(210,200) - max(200,70) = 0,
    which fails the strict > 0.0 rule -> miss plus one false alarm."""
    c = szcore_counts([(200.0, 210.0)], [(100.0, 140.0)])
    assert c["szcore_n_detected_events"] == 0
    assert c["szcore_n_true_alarms"] == 0
    assert c["szcore_n_false_alarms"] == 1


def test_postictal_alarm_61s_after_offset_is_a_miss():
    """Alarm (201, 211) lies wholly past the extended end 200 s -> overlap 0."""
    c = szcore_counts([(201.0, 211.0)], [(100.0, 140.0)])
    assert c["szcore_n_detected_events"] == 0
    assert c["szcore_n_false_alarms"] == 1


# --- (c) merge (default gap 90 s) -------------------------------------------

def test_merge_89s_gap_is_one_alarm():
    """(0,10) and (99,109): gap = 99 - 10 = 89 s < 90 -> merged into (0,109).
    109 s <= 300 s so it is not split: 1 predicted unit, 1 false alarm."""
    assert szcore_merge_predictions([(0.0, 10.0), (99.0, 109.0)], 90.0) == [(0.0, 109.0)]
    c = szcore_counts([(0.0, 10.0), (99.0, 109.0)], [])
    assert c["szcore_n_pred_events"] == 1
    assert c["szcore_n_false_alarms"] == 1


def test_merge_91s_gap_is_two_alarms():
    """(0,10) and (101,111): gap = 91 s > 90 -> untouched, 2 units, 2 FAs."""
    assert szcore_merge_predictions([(0.0, 10.0), (101.0, 111.0)], 90.0) == [
        (0.0, 10.0), (101.0, 111.0)]
    c = szcore_counts([(0.0, 10.0), (101.0, 111.0)], [])
    assert c["szcore_n_pred_events"] == 2
    assert c["szcore_n_false_alarms"] == 2


def test_merge_gap_exactly_90s_stays_separate():
    """PINNED boundary: the test is a strict gap < merge_gap_sec, so a gap of
    exactly 90 s does NOT merge -> 2 units."""
    assert szcore_counts([(0.0, 10.0), (100.0, 110.0)], [])["szcore_n_pred_events"] == 2


def test_merge_sorts_and_absorbs_overlaps():
    """Unsorted input, and an overlapping pair has a negative gap so it always
    merges: (80,200) and (0,100) -> (0,200); zero-length events are dropped."""
    assert szcore_merge_predictions([(80.0, 200.0), (0.0, 100.0)], 90.0) == [(0.0, 200.0)]
    assert szcore_merge_predictions([(5.0, 5.0)], 90.0) == []


# --- (d) split (default cap 300 s) ------------------------------------------

def test_split_exactly_300s_stays_one_unit():
    """PINNED boundary, and the opposite of the naive reading of "cut anything
    at 5 minutes": the test is a strict duration > split_max_sec, so a 300.0 s
    event is left whole -> 1 unit, 1 false alarm."""
    assert szcore_split_predictions([(0.0, 300.0)], 300.0) == [(0.0, 300.0)]
    assert szcore_counts([(0.0, 300.0)], [])["szcore_n_false_alarms"] == 1


def test_split_just_over_300s_becomes_two_units():
    """301 s: 301 - 0 > 300 -> cut at 300, leaving a 1 s remainder unit.
    Units are (0,300) and (300,301) -> 2 predicted units, 2 false alarms."""
    assert szcore_split_predictions([(0.0, 301.0)], 300.0) == [(0.0, 300.0), (300.0, 301.0)]
    assert szcore_counts([(0.0, 301.0)], [])["szcore_n_false_alarms"] == 2


def test_split_one_hour_alarm_is_exactly_twelve_units():
    """3600 s / 300 s = 12. Hand-trace of the strict > loop: cuts are taken at
    cur = 0,300,...,3000 (11 cuts, since at cur = 3300 the remainder is exactly
    300 s and 300 > 300 is false), then the final (3300,3600) tail is appended
    -> 11 + 1 = 12 units. This is the headline of the paper: an hour-long alarm
    is charged 12 false alarms, not 1."""
    units = szcore_split_predictions([(0.0, 3600.0)], 300.0)
    assert len(units) == 12
    assert units[0] == (0.0, 300.0)
    assert units[-1] == (3300.0, 3600.0)
    c = szcore_counts([(0.0, 3600.0)], [])
    assert c["szcore_n_pred_events"] == 12
    assert c["szcore_n_false_alarms"] == 12


def test_split_disabled_when_cap_non_positive():
    """A non-positive cap is the documented off switch: the event passes through."""
    assert szcore_split_predictions([(0.0, 3600.0)], 0.0) == [(0.0, 3600.0)]


# --- (e) overlapping tolerances from adjacent true events -------------------

def test_one_alarm_inside_two_overlapping_tolerance_windows_credits_both():
    """PINNED convention property. Seizures (100,120) and (150,170) extend to
    (70,180) and (120,230), which OVERLAP each other -- extended references are
    deliberately not de-overlapped. A single alarm (115,125) has
      overlap with (70,180)  = 125 - 115 = 10 s > 0, and
      overlap with (120,230) = 125 - 120 =  5 s > 0,
    so BOTH seizures are scored detected off one alarm. On the prediction side
    the unit is flagged once, so it is 1 true alarm and 0 false alarms:
    sensitivity 2/2 = 1.0 and precision 1/1 = 1.0 from a single 10 s alarm."""
    c = szcore_counts([(115.0, 125.0)], [(100.0, 120.0), (150.0, 170.0)])
    assert c["szcore_n_true_events"] == 2
    assert c["szcore_n_detected_events"] == 2
    assert c["szcore_n_pred_events"] == 1
    assert c["szcore_n_true_alarms"] == 1
    assert c["szcore_n_false_alarms"] == 0
    m = szcore_event_metrics([(115.0, 125.0)], [(100.0, 120.0), (150.0, 170.0)],
                             total_hours=1.0)
    assert m["szcore_event_sensitivity"] == 1.0
    assert m["szcore_event_precision"] == 1.0
    assert m["szcore_fa_per_24h"] == 0.0


def test_one_unit_matching_two_references_counted_once_on_prediction_side():
    """Complement of the above: the double credit is on the REFERENCE side only.
    A 400 s alarm (0,400) is split into (0,300) and (300,400); seizures
    (100,110) and (320,330) extend to (70,170) and (290,390). Unit 1 hits ref 1,
    unit 2 hits ref 2 -> 2 detected, 2 units, 2 true alarms, 0 false alarms."""
    c = szcore_counts([(0.0, 400.0)], [(100.0, 110.0), (320.0, 330.0)])
    assert (c["szcore_n_detected_events"], c["szcore_n_pred_events"]) == (2, 2)
    assert (c["szcore_n_true_alarms"], c["szcore_n_false_alarms"]) == (2, 0)


# --- (f) a merge that bridges into a split ----------------------------------

def test_merge_bridges_into_split_and_increases_the_alarm_count():
    """Order is load-bearing. Raw predictions (0,200) and (280,900):
      gap = 280 - 200 = 80 s < 90 -> merge to (0,900), duration 900 s
      900 > 300 -> split into (0,300), (300,600), (600,900) = 3 units.
    So merge-then-split turns 2 raw events into 3 charged alarms.
    Had we split first we would have got 4 units -- (0,200) plus
    (280,580),(580,880),(880,900) -- so the pipeline order is not cosmetic."""
    c = szcore_counts([(0.0, 200.0), (280.0, 900.0)], [])
    assert c["szcore_n_pred_events"] == 3
    assert c["szcore_n_false_alarms"] == 3
    split_first = szcore_split_predictions([(0.0, 200.0), (280.0, 900.0)], 300.0)
    assert len(split_first) == 4          # the order we do NOT use


def test_merge_bridge_across_a_seizure_credits_it_and_charges_the_rest():
    """Same bridge, now with a seizure at (400,420) -> extended (370,480).
    Units (0,300), (300,600), (600,900); only (300,600) overlaps (370,480).
    -> 1/1 detected, 3 units, 1 true alarm, 2 false alarms."""
    c = szcore_counts([(0.0, 200.0), (280.0, 900.0)], [(400.0, 420.0)])
    assert c["szcore_n_true_events"] == 1
    assert c["szcore_n_detected_events"] == 1
    assert c["szcore_n_pred_events"] == 3
    assert c["szcore_n_true_alarms"] == 1
    assert c["szcore_n_false_alarms"] == 2


# --- (g) szcore_add accumulation --------------------------------------------

def test_szcore_add_none_is_the_zero_element():
    """szcore_add(None, c) == c on all five count keys."""
    c = szcore_counts([(105.0, 115.0)], [(100.0, 140.0)])
    assert szcore_add(None, c) == c
    zero = szcore_add(None, {})
    assert zero == {k: 0 for k in SZCORE_COUNT_KEYS}


def test_szcore_add_sums_two_recordings_to_hand_computed_totals():
    """Recording A: alarm (105,115) inside seizure (100,140)
        -> true 1, detected 1, units 1, true-alarm 1, FA 0.
    Recording B: alarms (0,10) and (1000,1010) (gap 990 s, no merge; neither
    is longer than 300 s) against seizure (500,520) -> extended (470,580)
        -> true 1, detected 0, units 2, true-alarm 0, FA 2.
    Hand sum: 2, 1, 3, 1, 2."""
    a = szcore_counts([(105.0, 115.0)], [(100.0, 140.0)])
    b = szcore_counts([(0.0, 10.0), (1000.0, 1010.0)], [(500.0, 520.0)])
    assert (a["szcore_n_true_events"], a["szcore_n_detected_events"],
            a["szcore_n_pred_events"], a["szcore_n_true_alarms"],
            a["szcore_n_false_alarms"]) == (1, 1, 1, 1, 0)
    assert (b["szcore_n_true_events"], b["szcore_n_detected_events"],
            b["szcore_n_pred_events"], b["szcore_n_true_alarms"],
            b["szcore_n_false_alarms"]) == (1, 0, 2, 0, 2)
    total = szcore_add(szcore_add(None, a), b)
    assert total == {
        "szcore_n_true_events": 2,
        "szcore_n_detected_events": 1,
        "szcore_n_pred_events": 3,
        "szcore_n_true_alarms": 1,
        "szcore_n_false_alarms": 2,
    }
    # Summarized over 2 h: sens 1/2 = 0.5, prec 1/3, FA/24h = 2 / 2 * 24 = 24.
    m = szcore_summarize(total, total_hours=2.0)
    assert m["szcore_event_sensitivity"] == 0.5
    assert m["szcore_event_precision"] == pytest.approx(1.0 / 3.0)
    assert m["szcore_fa_per_24h"] == 24.0


def test_szcore_add_does_not_mutate_its_arguments():
    a = szcore_add(None, {k: 1 for k in SZCORE_COUNT_KEYS})
    before = dict(a)
    szcore_add(a, {k: 2 for k in SZCORE_COUNT_KEYS})
    assert a == before


# --- (h) summarize / event_metrics arithmetic -------------------------------

def test_summarize_reproduces_the_chb01_lopo_fold_arithmetic_by_hand():
    """Counts of the shape the chb01 LOPO fold produced: 7 true events, all 7
    detected, 500 split predicted units of which 10 are true alarms and 490
    false alarms.
      sensitivity = 7 / 7                = 1.0
      precision   = 10 / 500             = 0.02
      F1 = 2 * 0.02 * 1.0 / (0.02 + 1.0) = 0.04 / 1.02 = 0.0392156862745098
      FA/24h over 49 h = 490 / 49 * 24   = 240.0
    (Note 10 true alarms for 7 detected events: one alarm can be credited to
    several references and several alarms to one reference -- see the
    overlapping-tolerance tests above.)"""
    counts = {
        "szcore_n_true_events": 7,
        "szcore_n_detected_events": 7,
        "szcore_n_pred_events": 500,
        "szcore_n_true_alarms": 10,
        "szcore_n_false_alarms": 490,
    }
    m = szcore_summarize(counts, total_hours=49.0)
    assert m["szcore_event_sensitivity"] == 1.0
    assert m["szcore_event_precision"] == 0.02
    assert m["szcore_event_f1"] == 0.0392156862745098
    assert m["szcore_fa_per_24h"] == 240.0
    for k in SZCORE_COUNT_KEYS:
        assert m[k] == counts[k]


def test_summarize_f1_is_the_harmonic_mean_of_precision_and_sensitivity():
    """4 true / 3 detected, 5 units / 3 true alarms / 2 FA over 2 h:
      sens = 3/4 = 0.75, prec = 3/5 = 0.6,
      F1 = 2 * 0.6 * 0.75 / 1.35 = 0.9 / 1.35 = 0.6666...,
      FA/24h = 2 / 2 * 24 = 24."""
    c = {"szcore_n_true_events": 4, "szcore_n_detected_events": 3,
         "szcore_n_pred_events": 5, "szcore_n_true_alarms": 3,
         "szcore_n_false_alarms": 2}
    m = szcore_summarize(c, total_hours=2.0)
    assert m["szcore_event_sensitivity"] == 0.75
    assert m["szcore_event_precision"] == 0.6
    assert m["szcore_event_f1"] == pytest.approx(2.0 / 3.0)
    assert m["szcore_fa_per_24h"] == 24.0


def test_summarize_degenerate_denominators_are_nan_not_zero():
    """No seizures -> sensitivity nan; no predictions -> precision nan;
    zero hours -> FA rate nan. Never a silent 0.0, which would read as a
    perfect false-alarm rate."""
    m = szcore_summarize({k: 0 for k in SZCORE_COUNT_KEYS}, total_hours=0.0)
    assert math.isnan(m["szcore_event_sensitivity"])
    assert math.isnan(m["szcore_event_precision"])
    assert math.isnan(m["szcore_event_f1"])
    assert math.isnan(m["szcore_fa_per_24h"])
    # A recording with a seizure but no alarms: sens 0.0 (real), prec nan.
    m2 = szcore_summarize(szcore_counts([], [(100.0, 140.0)]), total_hours=1.0)
    assert m2["szcore_event_sensitivity"] == 0.0
    assert math.isnan(m2["szcore_event_precision"])
    assert m2["szcore_fa_per_24h"] == 0.0


def test_event_metrics_wrapper_equals_counts_then_summarize():
    pred = [(0.0, 200.0), (280.0, 900.0)]
    true = [(400.0, 420.0)]
    assert (szcore_event_metrics(pred, true, total_hours=3.0)
            == szcore_summarize(szcore_counts(pred, true), total_hours=3.0))


# --- (i) config-driven, and additive ----------------------------------------

def test_defaults_match_the_shipped_config_defaults():
    """The four knobs are config-driven, not hardcoded at a call site: the
    module defaults and DEFAULT_CONFIG[evaluation][szcore] must agree."""
    assert SZCORE_DEFAULTS == {"preictal_tolerance_sec": 30.0,
                               "postictal_tolerance_sec": 60.0,
                               "merge_gap_sec": 90.0,
                               "split_max_sec": 300.0}
    assert szcore_params(DEFAULT_CONFIG) == SZCORE_DEFAULTS
    assert szcore_params(None) == SZCORE_DEFAULTS
    assert szcore_params({}) == SZCORE_DEFAULTS


def test_params_accept_config_sub_block_or_bare_dict_and_ignore_nulls():
    cfg = {"evaluation": {"szcore": {"merge_gap_sec": 45}}}
    assert szcore_params(cfg)["merge_gap_sec"] == 45.0
    assert szcore_params({"szcore": {"split_max_sec": 120}})["split_max_sec"] == 120.0
    assert szcore_params({"split_max_sec": 120})["split_max_sec"] == 120.0
    # a null in YAML must fall back to the default, not crash or become 0
    null_cfg = {"evaluation": {"szcore": {"merge_gap_sec": None}}}
    assert szcore_params(null_cfg)["merge_gap_sec"] == 90.0
    # a partial block leaves the other three at their defaults
    assert szcore_params(cfg)["preictal_tolerance_sec"] == 30.0
    assert szcore_params(cfg)["split_max_sec"] == 300.0


def test_custom_config_changes_the_counts():
    """Same predictions, different knobs. (0,10) and (99,109) have an 89 s gap:
      default merge_gap_sec = 90 -> 89 < 90 -> merged -> 1 unit;
      merge_gap_sec = 45       -> 89 >= 45 -> unmerged -> 2 units.
    And a 400 s alarm: default cap 300 -> 2 units; cap 100 -> 4 units."""
    pred = [(0.0, 10.0), (99.0, 109.0)]
    assert szcore_counts(pred, [])["szcore_n_pred_events"] == 1
    cfg = {"evaluation": {"szcore": {"merge_gap_sec": 45}}}
    assert szcore_counts(pred, [], cfg)["szcore_n_pred_events"] == 2
    cfg2 = {"evaluation": {"szcore": {"split_max_sec": 100}}}
    assert szcore_counts([(0.0, 400.0)], [])["szcore_n_pred_events"] == 2
    assert szcore_counts([(0.0, 400.0)], [], cfg2)["szcore_n_pred_events"] == 4


def test_custom_config_changes_only_szcore_keys_of_the_summary():
    """Additivity under config change: swapping SzCORE parameters moves the
    szcore_ keys and nothing else in the summarize_event_counts output."""
    base_args = dict(n_true=2, n_detected=2, n_pred=3, n_false_alarms=1,
                     latencies=[1.0], total_hours=4.0, taes_tp=1.5, taes_fp=0.5,
                     warning_s=120.0)
    pred, true = [(0.0, 10.0), (99.0, 109.0)], [(5.0, 8.0)]
    a = summarize_event_counts(szcore=szcore_counts(pred, true), **base_args)
    b = summarize_event_counts(szcore=szcore_counts(
        pred, true, {"evaluation": {"szcore": {"merge_gap_sec": 45}}}), **base_args)
    moved = [k for k in a if repr(a[k]) != repr(b[k])]
    assert moved and all(k.startswith("szcore_") for k in moved)
    assert a["szcore_n_pred_events"] == 1 and b["szcore_n_pred_events"] == 2


def test_summarize_event_counts_is_bit_identical_without_szcore():
    """The additivity contract at the summary level: omitting szcore leaves the
    dict exactly as it was before SzCORE existed, and supplying it only APPENDS
    szcore-prefixed keys -- every pre-existing key keeps its exact repr, and the
    pre-existing keys keep their original order."""
    base_args = dict(n_true=2, n_detected=2, n_pred=3, n_false_alarms=1,
                     latencies=[1.0], total_hours=4.0, taes_tp=1.5, taes_fp=0.5,
                     warning_s=120.0)
    before = summarize_event_counts(**base_args)
    assert not any(k.startswith("szcore_") for k in before)
    after = summarize_event_counts(szcore=szcore_counts([(0.0, 10.0)], [(5.0, 8.0)]),
                                   **base_args)
    for k in before:
        assert k in after and repr(after[k]) == repr(before[k])
    assert list(after)[:len(before)] == list(before)      # appended, not reordered
    new = [k for k in after if k not in before]
    assert new and all(k.startswith("szcore_") for k in new)


def test_szcore_none_and_empty_dict_differ_the_way_the_contract_says():
    """szcore=None (the default) emits no block at all; an all-zero count dict
    emits the block with nan rates -- so a caller can tell "not computed" from
    "computed, and there was nothing there"."""
    args = dict(n_true=1, n_detected=1, n_pred=1, n_false_alarms=0,
                latencies=[0.0], total_hours=1.0)
    assert not any(k.startswith("szcore_") for k in summarize_event_counts(**args))
    z = summarize_event_counts(szcore={k: 0 for k in SZCORE_COUNT_KEYS}, **args)
    assert z["szcore_n_pred_events"] == 0
    assert math.isnan(z["szcore_event_sensitivity"])


def test_empty_inputs_are_safe():
    assert szcore_counts([], []) == {k: 0 for k in SZCORE_COUNT_KEYS}
