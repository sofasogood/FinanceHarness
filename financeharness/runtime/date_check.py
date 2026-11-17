"""Once-per-run check of calendar-day windows in a draft answer.

When a question asks for price changes over N calendar days after an event
("the 1-calendar-day, 14-calendar-day and 30-calendar-day change"), the model
often counts the days in its head and lands on the wrong date (a day or a week
off), or takes the last close it happened to fetch. This module finds, in the
draft, the start date it used and the end date it gives for each N-day window,
works out the correct end date (start + N calendar days, moved to the next
trading day when the market is closed), and reports any window whose date
differs, so the model can redo it with the right close. It checks the draft's
arithmetic against the draft's own start date; it never chooses the start date.

Trading days come from the price rows the run fetched ("  YYYY-MM-DD: close");
past the last fetched row, weekends and NYSE holidays are skipped by rule.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, timedelta

_MONTHS = {
    m: i + 1
    for i, names in enumerate([
        ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
        ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
        ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
        ("december", "dec"),
    ])
    for m in names
}

_Q_WINDOW = re.compile(r"\b(\d{1,3})\s*-?\s*calendar[\s-]*days?\b", re.I)
_MONTH_DATE = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
    r"(?:,?\s+(\d{4}))?\b",
    re.I,
)
# "Jul 23–24": the second day of a same-month range.
_DAY_RANGE_END = re.compile(r"^\s*(?:-|–|—|to|through)\s*(\d{1,2})\b(?!\s*[-/:%.]\d)(?:,?\s+(\d{4}))?", re.I)
_ISO_DATE = re.compile(r"\b(20\d\d|19\d\d)-(\d\d)-(\d\d)\b")
_PRICE_ROW = re.compile(r"^\s*(\d{4})-(\d\d)-(\d\d):\s*\$?[\d,]+(?:\.\d+)?", re.M)


def question_windows(question: str) -> list[int]:
  """The N of each 'N-calendar-day' window the question asks for."""
  seen: list[int] = []
  for m in _Q_WINDOW.finditer(question or ""):
    n = int(m.group(1))
    if 1 <= n <= 400 and n not in seen:
      seen.append(n)
  # "the 1-, 14- and 30-calendar-day changes": numbers listed before one unit.
  for m in re.finditer(r"\b((?:\d{1,3}\s*-?\s*(?:,|and|or|&)?\s*)+)calendar[\s-]*days?", question or "", re.I):
    for n in re.findall(r"\d{1,3}", m.group(1)):
      n = int(n)
      if 1 <= n <= 400 and n not in seen:
        seen.append(n)
  return sorted(seen)


def _dates_in(text: str, default_year: int | None) -> list[tuple[int, date]]:
  """(position, date) for every date written in the text."""
  out: list[tuple[int, date]] = []
  for m in _ISO_DATE.finditer(text):
    try:
      out.append((m.start(), date(int(m.group(1)), int(m.group(2)), int(m.group(3)))))
    except ValueError:
      pass
  for m in _MONTH_DATE.finditer(text):
    year = int(m.group(3)) if m.group(3) else default_year
    if year is None:
      continue
    month = _MONTHS[m.group(1).lower()]
    try:
      out.append((m.start(), date(year, month, int(m.group(2)))))
    except ValueError:
      continue
    r = _DAY_RANGE_END.match(text, m.end())
    if r and int(r.group(1)) > int(m.group(2)):
      try:
        out.append((m.end(), date(int(r.group(2)) if r.group(2) else year, month, int(r.group(1)))))
      except ValueError:
        pass
  out.sort()
  return out


def _easter(year: int) -> date:
  a, b, c = year % 19, year // 100, year % 100
  d, e = b // 4, b % 4
  f = (b + 8) // 25
  g = (b - f + 1) // 3
  h = (19 * a + b - d - g + 15) % 30
  i, k = c // 4, c % 4
  l = (32 + 2 * e + 2 * i - h - k) % 7
  m = (a + 11 * h + 22 * l) // 451
  month = (h + l - 7 * m + 114) // 31
  day = (h + l - 7 * m + 114) % 31 + 1
  return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
  d = date(year, month, 1)
  d += timedelta(days=(weekday - d.weekday()) % 7)
  return d + timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> date:
  d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
  return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date:
  if d.weekday() == 5:
    return d - timedelta(days=1)
  if d.weekday() == 6:
    return d + timedelta(days=1)
  return d


def nyse_holidays(year: int) -> set[date]:
  h = {
      _observed(date(year, 1, 1)),
      _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
      _nth_weekday(year, 2, 0, 3),  # Presidents' Day
      _easter(year) - timedelta(days=2),  # Good Friday
      _last_weekday(year, 5, 0),  # Memorial Day
      _observed(date(year, 7, 4)),
      _nth_weekday(year, 9, 0, 1),  # Labor Day
      _nth_weekday(year, 11, 3, 4),  # Thanksgiving
      _observed(date(year, 12, 25)),
  }
  if year >= 2022:
    h.add(_observed(date(year, 6, 19)))
  # New Year's Day on a Saturday is not observed on the prior Friday.
  h.discard(date(year - 1, 12, 31))
  return h


def _is_open_by_rule(d: date) -> bool:
  return d.weekday() < 5 and d not in nyse_holidays(d.year)


def _trading_days(tool_texts: list[str]) -> list[date]:
  days: set[date] = set()
  for t in tool_texts:
    for m in _PRICE_ROW.finditer(t or ""):
      try:
        days.add(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
      except ValueError:
        pass
  return sorted(days)


def next_trading_day(target: date, days: list[date]) -> tuple[date, bool]:
  """First open day on or after target, and whether fetched rows cover it."""
  if days and days[0] <= target <= days[-1]:
    return next(d for d in days if d >= target), True
  d = target
  while not _is_open_by_rule(d):
    d += timedelta(days=1)
  return d, False


def _fmt(d: date) -> str:
  return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}, {d.year}"


def window_issues(question: str, draft: str, tool_texts: list[str]) -> list[str]:
  """Plain-language notes on N-calendar-day windows whose end date is wrong."""
  windows = question_windows(question)
  if not windows or not draft:
    return []
  draft = re.split(r"(?im)^\s*#*\s*\**\s*references\b", draft)[0]
  years = Counter(int(y) for y in re.findall(r"\b(20\d\d)\b", draft))
  default_year = years.most_common(1)[0][0] if years else None
  lines = [ln for ln in draft.splitlines() if ln.strip()]
  # The end date the draft gives for each window: the latest date on a line
  # that names that window ("14-Day", "14-calendar-day", "14 calendar days").
  ends: dict[int, date] = {}
  for n in windows:
    label = re.compile(rf"(?<![\d.]){n}\s*-?\s*(?:calendar[\s-]*)?(?:day|d)\b", re.I)
    for ln in lines:
      if label.search(ln):
        ds = [d for _, d in _dates_in(ln, default_year)]
        if ds:
          ends.setdefault(n, max(ds))
          break
  if not ends:
    return []
  first_end = min(ends.values())
  days = _trading_days(tool_texts)
  # The start date the draft uses: of the dates it mentions within a few weeks
  # before the earliest window end, the one that agrees with the most of its
  # own windows (then the most mentioned). If none agrees with any window, the
  # start is unclear and nothing is reported.
  counts = Counter(
      d for _, d in _dates_in(draft, default_year)
      if d < first_end and (first_end - d).days <= min(windows) + 10
  )

  def agrees(s: date) -> int:
    return sum(
        1 for n, given in ends.items()
        if given == next_trading_day(s + timedelta(days=n), days)[0]
    )

  if not counts:
    return []
  start = max(counts, key=lambda d: (agrees(d), counts[d], d))
  if agrees(start) == 0:
    return []
  issues: list[str] = []
  for n in windows:
    given = ends.get(n)
    if given is None:
      continue
    target = start + timedelta(days=n)
    right, covered = next_trading_day(target, days)
    if given == right or abs((given - right).days) > 20:
      continue
    closed = "" if right == target else (
        f" (a {target.strftime('%A')}; the market was closed, so the next trading day is {_fmt(right)})"
    )
    note = (
        f"{n} calendar day{'s' if n != 1 else ''} after {_fmt(start)} is {_fmt(target)}{closed}, "
        f"but your draft uses {_fmt(given)} for the {n}-day window."
    )
    if not covered:
      note += f" The price data you fetched does not reach {_fmt(right)}; fetch closes through that date."
    issues.append(note)
  return issues


DATE_CHECK_PROMPT = """\
Date check before this answer is final. Counting calendar days from the start \
date your draft uses: {issues} Use the close on each corrected date (from the \
price data; fetch more if needed), recompute those percent changes with `calc`, \
and write the complete final answer again. This check only counts days from \
your draft's start date; it does not confirm that start date."""
