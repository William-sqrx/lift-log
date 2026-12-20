import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check", Path(__file__).resolve().parents[1] / "scripts" / "check_readme_numbers.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_numbers_outside_code_and_links_only():
    text = "Accuracy 46% and 0.39.\n```\nrun 1234\n```\n`77.7` [x](docs/a_99.md) 3 lifts"
    found = [s for _, _, s in check.numbers_in(text)]
    assert found == ["46", "0.39"]          # 3 is a small integer: not checked


def test_match_by_rounding_and_percent():
    vals = {0.465, 191.0, 0.38793}
    assert check.matches("46", vals)        # 0.465 as a percentage
    assert check.matches("0.39", vals)
    assert check.matches("191", vals)
    assert not check.matches("47.5", vals)  # an invented number fails
