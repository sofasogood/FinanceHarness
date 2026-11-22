"""What the SEC's records say about a symbol the price source has no history for.

The price source drops a symbol's whole history when it stops trading, and it
has none for index or non-US symbols written in another notation. Told only
"no data", a model guesses why; told a guess ("acquired"), it chases merger
filings for an index. So this reports facts with their sources and no reason:
the price source has no data; what the symbol is (an index, a non-US listing,
or the SEC filers that used it as a ticker, see ``identity.resolve``); and, from
each filer's EDGAR record, any merger proxy, response to a tender offer or
deregistration / delisting filing (Forms 15 and 25). When exactly one of those
filers used the ticker around the dates asked for and its record has a merger
proxy (DEFM14A / PREM14A, DEFM14C) or a response to a tender offer (SC 14D9),
that filing is read and its passages on the closing price before the deal was
announced are quoted verbatim, with its URL.
"""

from __future__ import annotations

import asyncio
import re

# The filings read for the pre-announcement price; a definitive proxy before a
# preliminary one, newest first within each kind.
_DEAL_FORMS = ("DEFM14A", "DEFM14C", "SC 14D9", "PREM14A")
_TIMEOUT_S = 60.0
_MAX_PASSAGES = 4
_MAX_PASSAGE_CHARS = 900
_MAX_TOTAL_CHARS = 3000

_ANCHOR_RX = re.compile(
    r"(?:last|final)\s+(?:full\s+|complete\s+)?trading\s+day\s+(?:prior\s+to|before|preceding)"
    r"|trading\s+day\s+(?:prior\s+to|before|preceding)\s+(?:the\s+)?(?:first\s+)?"
    r"(?:public\s+)?announcement"
    r"|unaffected|undisturbed",
    re.I,
)
_CLOSE_RX = re.compile(r"clos(?:ing|e)|sale price|market price|share price|stock price", re.I)
_DOLLAR_RX = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")


def deal_price_passages(text, limit = _MAX_PASSAGES):
  """Verbatim passages around statements of the closing price before a deal's
  announcement (the "last trading day prior to the announcement", the
  "unaffected" or "undisturbed" price); those naming a dollar price first."""
  flat = re.sub(r"\s+", " ", text or "")
  spans = []
  for m in _ANCHOR_RX.finditer(flat):
    a, b = max(0, m.start() - 260), min(len(flat), m.end() + 340)
    if not _CLOSE_RX.search(flat[a:b]):
      continue
    if spans and a <= spans[-1][1]:
      spans[-1] = (spans[-1][0], b)  # overlapping windows become one passage
    else:
      spans.append((a, b))
  found, seen = [], set()
  for a, b in spans:
    start = flat.find(" ", a) + 1 if a else 0  # whole words at both ends
    end = flat.rfind(" ", start, b) if b < len(flat) else b
    passage = flat[start:end].strip()
    if len(passage) > _MAX_PASSAGE_CHARS:
      passage = passage[:_MAX_PASSAGE_CHARS].rsplit(" ", 1)[0] + " …"
    key = re.sub(r"\W+", "", passage.lower())[:200]
    if not passage or key in seen:
      continue
    seen.add(key)
    found.append((not _DOLLAR_RX.search(passage), len(found), passage))
  found.sort()
  out, used = [], 0
  for _, _, passage in found:
    if len(out) >= limit or used + len(passage) > _MAX_TOTAL_CHARS:
      break
    out.append(passage)
    used += len(passage)
  return out


def _pick(docs):
  """The deal filing to read: main documents only, by form preference, newest first."""
  main = [d for d in docs if d.get("main_document") and d.get("url")]
  rank = {f: i for i, f in enumerate(_DEAL_FORMS)}
  main.sort(key=lambda d: (d.get("filed") or ""), reverse=True)
  main.sort(key=lambda d: rank.get((d.get("form") or "").upper(), len(rank)))
  return main


async def _passages(cik, deals):
  """(doc, passages) from the first of ``deals`` (the record's deal filings,
  [(filed, form, url)]) whose text states the pre-announcement price; or None."""
  from financeharness.tools.research.visit_fetch import http_fetch

  docs = [
      {"form": form, "filed": filed, "url": url, "main_document": True, "cik": cik}
      for filed, form, url in deals
      if form in _DEAL_FORMS and not url.endswith("/")
  ]
  for doc in _pick(docs)[:2]:
    page = await http_fetch(doc["url"])
    if not page.ok:
      continue
    passages = deal_price_passages(page.text)
    if passages:
      return doc, passages
  return None


async def _facts(symbol, period):
  """(note, found) — see ``no_history_note``."""
  from financeharness.tools.research import identity

  head = f"No data for {symbol} in the price source."
  res = await identity.resolve(symbol, period)
  kind = res.symbol.kind
  if kind in ("index", "other", "cik"):
    return head, None
  if kind == "non_us":
    sym = res.symbol
    text = f"{head} {res.error[0].upper()}{res.error[1:]}"
    if sym.price_symbol and sym.price_symbol.upper() != symbol.upper():
      text += f" The price source writes that listing as {sym.price_symbol}."
    return text, None
  if not res.candidates:
    err = res.error.split(" — ")[0]
    return f"{head} {err[0].upper()}{err[1:]}.", None
  key = res.symbol.key
  lines = [head, f"SEC filers for the ticker {key} (sources: the SEC's current ticker"
           f" list; EDGAR full-text search of reports for 'symbol {key}'; EDGAR"
           " filing records):"]
  # A deal filing is read only for the one filer tied to the dates asked for
  # (see identity._in_window): a 2007 merger proxy says nothing about 2024.
  window = identity._period_bounds(period) if period else None
  tied = [
      c for c in res.candidates
      if not window or identity._in_window(c, res.candidates, window)
  ]
  only_deals = None
  for c in res.candidates:
    rec = await identity.record(c.cik)
    events = identity.deal_and_deregistration(rec) if rec else []
    line = f"- {c.describe(key)}"
    if events:
      line += "; its EDGAR record includes " + "; ".join(
          f"{form} filed {filed} ({url})" for filed, form, url in events
      )
    lines.append(line)
    if len(tied) == 1 and tied[0] is c:
      only_deals = (c.cik, events)
  found = None
  if only_deals:
    got = await _passages(*only_deals)
    if got:
      doc, passages = got
      quoted = "\n\n".join(f"> {p}" for p in passages)
      lines.append(
          f"\nPassages from its {doc['form']} filed {doc['filed']} ({doc['url']})"
          " that mention the closing price before the deal's announcement,"
          " verbatim:\n\n"
          + quoted
          + "\n\n`find_in_page` on that URL reads more of it (e.g. 'closing price',"
          " 'premium')."
      )
      found = {"deal_filing": doc, "passages": passages}
  return "\n".join(lines), found


async def no_history_note(symbol, period=None):
  """Markdown for a symbol with no price history, and the deal filing's
  passages when one was read (else None). ``period`` is the (start, end) of the
  dates asked for. Best effort: when EDGAR is down or slow, says only that the
  price source has no data and the SEC lookup failed."""
  try:
    return await asyncio.wait_for(_facts(symbol, period), _TIMEOUT_S)
  except Exception as exc:  # noqa: BLE001 — EDGAR down or slow
    return (
        f"No data for {symbol} in the price source. (The SEC lookup for this"
        f" symbol failed: {type(exc).__name__}.)"
    ), None
