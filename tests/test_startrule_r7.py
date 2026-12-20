"""Offline checks for round 7's one start rule (src/gptlog/startrule_r7.py)."""

from gptlog.startrule_r7 import apply, workers_all_the_way_back


def unplaced(*vals):
    return {"found": False, "why": "no bracket: never a 'no' before a 'yes'", "bracket_tries": [{"answers": list(vals)}]}


def lift(start, liftoff, end):
    return {"start": start, "liftoff": {"found": True, "index": liftoff},
            "back": {"found": True, "index": end} if end else {"found": False}}


def starts(lifts, mode):
    return [T["start"] for s in apply([{"span": [0, 9999], "lifts": lifts}], mode) for T in s["lifts"]]


def test_yes_all_the_way_back_goes_after_the_previous_end():
    s = starts([lift({"found": True, "index": 10}, 100, 500), lift(unplaced("yes", "unsure", "yes"), 800, 1200)], "rule")
    assert s[0]["index"] == 10 and s[1]["found"] and s[1]["index"] == 501


def test_rule_leaves_everything_else_alone():
    placed = {"found": True, "index": 450}
    assert starts([lift(None, 100, 500), lift(placed, 800, 1200)], "rule") == [None, placed]     # placed, even before the end
    assert not starts([lift(None, 100, None), lift(unplaced("yes"), 800, 1200)], "rule")[1]["found"]   # end not placed
    assert not starts([lift(unplaced("yes"), 100, 500)], "rule")[0]["found"]                     # no previous lift
    assert not workers_all_the_way_back(unplaced("yes", "no"))
    assert not workers_all_the_way_back(unplaced("unsure"))
    assert not workers_all_the_way_back(None)


def test_baseline_ignores_the_readers_start_except_for_the_first_lift():
    s = starts([lift({"found": True, "index": 10}, 100, 500), lift({"found": True, "index": 700}, 800, None),
                lift({"found": True, "index": 1300}, 1500, 1900)], "baseline")
    assert s[0]["index"] == 10 and s[1]["index"] == 501 and not s[2]["found"]
