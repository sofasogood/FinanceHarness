"""The date a question is set at, read from the question itself.

A question that names its own dates ("closing prices on 02/27/2026", "the 8-K
from July 2025") is set shortly after the latest of them, which can be months
before the day the agent runs. Told only today's date, the agent reads "most
recent annual report" or "current guidance" as of today and can pick a later
filing than the question means. This finds the latest date the question names
(or, failing that, the latest fiscal year or quarter) so the system prompt can
say so.
"""

from __future__ import annotations

import calendar
import contextvars
import datetime
import re

__all__ = ["as_of_note", "question_as_of", "set_run_question", "run_question", "run_question_as_of", "question_day_dates", "run_question_day_dates"]

_MONTHS = {
    m.lower(): i
    for i, m in enumerate(calendar.month_name)
    if m
} | {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m} | {"sept": 9}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))

_NUMERIC = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])")
_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_MONTH_DAY_YEAR = re.compile(
    rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I
)
_MONTH_YEAR = re.compile(rf"\b({_MONTH_RE})\.?,?\s+(\d{{4}})\b", re.I)
_FISCAL = re.compile(
    r"\b(?:FY\s?'?|fiscal(?:\s+year)?\s+)(\d{4}|\d{2})\b|\bQ([1-4])\s?(?:FY\s?)?'?(\d{4}|\d{2})\b",
    re.I,
)


def _year(y):
  y = int(y)
  return y + 2000 if y < 100 else y


def _safe(y, m, d):
  try:
    return datetime.date(y, m, d)
  except ValueError:
    return None


def _dates(text):
  found = []
  for m, d, y in _NUMERIC.findall(text):
    found.append(_safe(_year(y), int(m), int(d)))
  for y, m, d in _ISO.findall(text):
    found.append(_safe(int(y), int(m), int(d)))
  spans = []
  for mo in _MONTH_DAY_YEAR.finditer(text):
    spans.append(mo.span())
    found.append(_safe(int(mo.group(3)), _MONTHS[mo.group(1).lower()], int(mo.group(2))))
  for mo in _MONTH_YEAR.finditer(text):
    if any(a <= mo.start() < b for a, b in spans):
      continue
    y, mth = int(mo.group(2)), _MONTHS[mo.group(1).lower()]
    found.append(_safe(y, mth, calendar.monthrange(y, mth)[1]))
  return [d for d in found if d and 1990 <= d.year <= 2100]


def question_as_of(question):
  """``(kind, value)``: ("date", latest date named) or ("fiscal", latest fiscal
  year named), or None when the question names neither."""
  dates = _dates(question)
  if dates:
    return "date", max(dates)
  years = []
  for fy, _q, qy in _FISCAL.findall(question):
    years.append(_year(fy or qy))
  years = [y for y in years if 1990 <= y <= 2100]
  if years:
    return "fiscal", max(years)
  return None


_REPORTING_LAG = datetime.timedelta(days=90)  # a period's 10-K/10-Q follows within ~3 months


def as_of_note(question, today=None):
  """A system-prompt paragraph placing the question in time, or "" if it names no date."""
  found = question_as_of(question)
  if not found:
    return ""
  today = today or datetime.date.today()
  kind, value = found
  if kind == "date":
    named = f"the latest date it mentions is {value.isoformat()}"
    approx = value + _REPORTING_LAG
  else:
    named = f"the latest fiscal period it names is fiscal {value}"
    approx = datetime.date(value + 1, 4, 30)
  if approx >= today:
    return ""
  return (
      f"## The question's date\n\nThis question was written well before today:"
      f" {named}, so treat it as asked around {approx.isoformat()}. The reports"
      f" covering the periods it names are what it asks for, including those filed"
      f" in the months after a period ends (a fiscal year's 10-K, a quarter's 10-Q"
      f" or earnings release). Filings that cover later periods — a newer annual"
      f" report, a later quarter, updated guidance — are not; so read 'latest',"
      f" 'most recent' and 'current' as of {approx.isoformat()}, not today. Use"
      f" the specific dates and periods the question names exactly."
  )


# The current run's question, so a tool can place its results in the
# question's time without threading it through every handler. Set once per run
# by the agent; each run is its own task, so runs never see each other's.
_RUN_QUESTION: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "fh_run_question", default=None
)


def set_run_question(question):
  """Record the question the current run answers (called by the agent)."""
  _RUN_QUESTION.set(question)


def run_question():
  """The current run's question, or None outside a run."""
  return _RUN_QUESTION.get()


def run_question_as_of():
  """``question_as_of`` for the current run's question; None outside a run or
  when the question names no date or fiscal period."""
  question = _RUN_QUESTION.get()
  return question_as_of(question) if question else None


def question_day_dates(question):
  """Every full calendar date (day, month and year) the question names, e.g.
  a fiscal year's end date; month-only mentions are left out."""
  found = []
  for m, d, y in _NUMERIC.findall(question):
    found.append(_safe(_year(y), int(m), int(d)))
  for y, m, d in _ISO.findall(question):
    found.append(_safe(int(y), int(m), int(d)))
  for mo in _MONTH_DAY_YEAR.finditer(question):
    found.append(_safe(int(mo.group(3)), _MONTHS[mo.group(1).lower()], int(mo.group(2))))
  return {d for d in found if d and 1990 <= d.year <= 2100}


def run_question_day_dates():
  """``question_day_dates`` for the current run's question (empty outside a run)."""
  question = _RUN_QUESTION.get()
  return question_day_dates(question) if question else set()
