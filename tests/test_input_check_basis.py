"""Ground truth for the input check's qualifier kinds (no benchmark text).

Each case is a made-up question and the hint the check must give:
- "as originally reported" asks for the first-reported figure, so the hint must
  point away from a later restatement;
- "as reported on/in <statement>" names where the figure sits, not a basis, so
  it must not get a restatement hint;
- restated / recast / continuing operations name a basis without a direction.
Exit 0 when every case is right, 1 otherwise.
"""
import importlib.util
import pathlib
import sys

_PATH = pathlib.Path(__file__).resolve().parents[1] / "financeharness/runtime/input_check.py"
_spec = importlib.util.spec_from_file_location("input_check", _PATH)
ic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ic)

CASES = [
    # (question, must contain, must not contain)
    ("What was Acme Corp's 2019 revenue as originally reported, in USD millions?",
     "first reported", "presents the period again on the basis"),
    ("What was Acme Corp's 2019 revenue as first reported?",
     "first reported", "presents the period again on the basis"),
    ("What was Acme Corp's net income in fiscal 2021, as reported on the "
     "consolidated statement of income?",
     "another statement, section or document", "restate"),
    ("Give operating cash flow as reported in the cash flow statement for 2020.",
     "another statement, section or document", "restate"),
    ("What was Acme Corp's diluted EPS from continuing operations for fiscal 2020?",
     "another basis than the one the question names", "first reported it"),
    ("What was Acme Corp's 2021 revenue as restated in the 2022 annual report?",
     "another basis than the one the question names", "first reported it"),
    ("What was Acme Corp's 2022 revenue excluding currency effects?",
     "excludes", "restate"),
]


def main():
  bad = 0
  for q, want, avoid in CASES:
    if not ic.wants_check(q, "The answer is 12.3."):
      print("NOT FIRED:", q)
      bad += 1
      continue
    msg = ic.input_check_prompt(q)
    if want not in msg or avoid in msg:
      print("WRONG HINT:", q, "->", msg)
      bad += 1
  if ic.wants_check("What was Acme Corp's 2022 revenue?", "12.3"):
    print("FIRED WITHOUT QUALIFIER")
    bad += 1
  print(f"{len(CASES) + 1 - bad}/{len(CASES) + 1} cases right")
  return 1 if bad else 0


if __name__ == "__main__":
  sys.exit(main())
