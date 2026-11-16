"""The pre-announcement price of a company the price source has no history for.

A company that was acquired is delisted, and the price source drops its whole
history, so a question about the deal's premium gets no price at all. The
company's own merger proxy (DEFM14A / PREM14A, DEFM14C) or its response to a
tender offer (SC 14D9) states the closing price on the last trading day before
the deal was announced, and the premium the deal price represents over it.
This finds the newest such filing on EDGAR for the ticker's SEC registrant and
quotes those statements verbatim, with the filing's URL.
"""

from __future__ import annotations

import asyncio
import re

# Newest first within each kind; a definitive proxy before a preliminary one.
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


async def _lookup(ticker):
  from financeharness.tools.research import filings
  from financeharness.tools.research.visit_fetch import http_fetch

  try:
    cik = (await filings._ticker_ciks([ticker]))[0]
  except Exception:  # noqa: BLE001 — not an SEC registrant we can find
    return None
  data = await filings._get_json(
      filings._SEARCH_URL,
      {"ciks": cik.zfill(10), "forms": ",".join(_DEAL_FORMS)},
  )
  docs = [filings._document(h) for h in (data.get("hits") or {}).get("hits") or []]
  for doc in _pick(docs)[:2]:
    page = await http_fetch(doc["url"])
    if not page.ok:
      continue
    passages = deal_price_passages(page.text)
    if passages:
      return doc, passages
  return None


async def delisted_note(ticker):
  """Markdown for a ticker with no price history: the deal filing's statements of
  the pre-announcement price when one is found, else where to look. Best effort."""
  try:
    found = await asyncio.wait_for(_lookup(ticker), _TIMEOUT_S)
  except Exception:  # noqa: BLE001 — EDGAR down or slow: fall back to the pointer
    found = None
  head = (
      f"The price source has no history for '{ticker}' at all. A company that"
      " stops trading after it is acquired loses its price history, so this"
      " ticker looks delisted (or the ticker is wrong)."
  )
  if not found:
    return (
        head + " If it was acquired, its closing price on the last trading day"
        " before the deal was announced is stated in its merger proxy (form"
        " DEFM14A), its response to a tender offer (SC 14D9) or the buyer's S-4:"
        " find them with `sec_filing_search` (the company's name in query, those"
        " form types). The deal's announcement press release usually states the"
        " premium over that price too."
    ), None
  doc, passages = found
  quoted = "\n\n".join(f"> {p}" for p in passages)
  return (
      head + f" Its {doc['form']} filed {doc['filed']} ({doc['url']}) states the"
      " price before the deal was announced; passages verbatim:\n\n"
      + quoted
      + "\n\n`find_in_page` on that URL reads more of it (e.g. 'closing price',"
      " 'premium')."
  ), {"deal_filing": doc, "passages": passages}
