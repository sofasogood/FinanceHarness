"""Check that a draft's inputs meet the qualifiers the question puts on them.

Failure it addresses (pass/fail comparison of tries of the same questions): the
question qualifies an input ("excluding X", "from continuing operations", "as
reported on the cover page", "for the fiscal year ended <date>", "diluted",
"adjusted"), the tools offer several candidate values for it (an XBRL total and
the note that breaks out a component, an original and a restated filing, a
balance-sheet and a cover-page share count, a fiscal-year label and a period end
date), and the model takes the first headline value. Passing tries of the same
question picked the value that meets the qualifier.

Once per run, when the question carries such qualifiers and the draft states
figures, the model is asked to show for each input which value it used, where it
came from and how it meets the qualifiers, and to fix any input that does not.
Nothing is deleted; an empty or cut-off reply leaves the draft standing.
"""

from __future__ import annotations

import re

__all__ = ["question_qualifiers", "wants_check", "INPUT_CHECK_PROMPT"]

_MAX_QUALIFIERS = 8
_TAIL_WORDS = 8

# Words that qualify which value of an input the question wants. Each match is
# quoted back with the words that follow it (up to the clause's end).
_QUALIFIER = re.compile(
    r"\b("
    r"exclud\w*|excl\.|exclusive of|net of|other than|apart from|"
    r"includ(?:e|es|ing) only|inclusive of|"
    r"continuing operations|discontinued operations|"
    r"restated|as (?:originally )?reported|recast|pro forma|"
    r"adjusted|non-gaap|gaap|"
    r"diluted|basic|weighted[- ]average|fully diluted|"
    r"cover page|"
    r"(?:fiscal )?(?:years?|quarters?|periods?|months?) end(?:ed|ing)|"
    r"as of|as at|"
    r"trailing[- ]twelve[- ]months?|ttm|last twelve months|ltm|"
    r"before tax|after tax|pre-tax|pretax|after-tax|"
    r"midpoint|low end|high end|"
    r"undisturbed|unaffected|"
    r"per share|"
    r"organic|constant currency|"
    r"according to|as stated in|as disclosed in|from (?:the|its) (?:10-k|10-q|8-k|annual report|"
    r"quarterly report|earnings release|press release|proxy)"
    r")\b",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[.;:?!()\n]|,\s|\band\b|\bthen\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d")


def question_qualifiers(question):
  """The question's input qualifiers, each quoted with its following words."""
  out: list[str] = []
  for m in _QUALIFIER.finditer(question or ""):
    rest = question[m.end():]
    end = _CLAUSE_END.search(rest)
    tail = rest[: end.start()] if end else rest
    words = tail.split()[:_TAIL_WORDS]
    phrase = " ".join([m.group(0), *words]).strip()
    low = phrase.lower()
    if any(low in p.lower() for p in out):
      continue  # already quoted as part of a longer qualifier
    out = [p for p in out if p.lower() not in low]
    out.append(phrase)
    if len(out) >= _MAX_QUALIFIERS:
      break
  return out


def wants_check(question, draft):
  """True when the question qualifies its inputs and the draft states figures."""
  return bool(question_qualifiers(question)) and bool(_NUMBER.search(draft or ""))


INPUT_CHECK_PROMPT = """\
Before this answer is final, check its inputs against what the question asks \
for. The question qualifies its inputs: {qualifiers}. For each input figure your \
answer relies on, state its value, its source (document and period) and how it \
meets these qualifiers. Common misses: a reported total that still contains a \
component the question excludes (read the note that breaks it out); an \
originally reported figure where a later filing restated it (e.g. continuing \
operations); a fiscal-year label where the question names a period end date; a \
rounded or balance-sheet figure where the question names a specific source. If \
two sources gave different values for the same item, say which you used and \
why. If an input does not meet a qualifier, get the right one with the tools and \
recompute with `calc`. Then write the complete final answer again (the answer \
itself, with any corrected figures)."""
