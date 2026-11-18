"""Origin lookup for "which items originated from <company>" questions.

Failure it addresses: asked which listed items (impaired assets, products,
programs) originated from a named company, usually an acquired one, the model
guesses from memory and never opens the named company's own filings; stronger
models look each item up. At the review step the harness runs one SEC
full-text search per item the draft lists (across all companies, and within
the named company's filings) and adds to the review prompt which companies'
filings mention each item, how often the named company's own filings do, and
the earliest such filing. The model decides; nothing in the draft is changed
by the harness.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

__all__ = ["origin_target", "draft_items", "lookup_origins", "origin_section"]

_NAME = r"(?P<n>[A-Z][\w&.'-]*(?:\s+(?:&\s+)?[A-Z][\w&.'-]*){0,3})"
_TARGET = re.compile(
    r"\bwhich\b[^.?;]{0,100}?\b(?:(?:originated|originate|originating|came|come|comes|coming"
    r"|derived|derive|stemmed|stem|stems|acquired)\s+from|attributable\s+to)\s+(?:the\s+)?" + _NAME,
)
_STOP_NAME = re.compile(r"^(?:Company|Q[1-4]|FY\d*|Fiscal|The)$")
_ORIGIN_HEADER = re.compile(r"origin|attribut|came from|source|acquired from", re.IGNORECASE)
_SKIP_ITEM = re.compile(
    r"^(?:total|other|others|sum|subtotal|combined|all|remaining|n/?a|none)\b", re.IGNORECASE
)
_CITE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_PERIODISH = re.compile(r"\b(?:Q[1-4]|FY\s?\d{2,4}|(?:19|20)\d{2})\b", re.IGNORECASE)
_GENERIC = frozenset(
    "impairment impairments asset assets intangible intangibles decline increase change total"
    " summary analysis net gross revenue revenues charge charges amount amounts key findings"
    " calculation conclusion overview result results percentage expense expenses cost costs"
    " goodwill segment".split()
)
_BULLET_BOLD = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\*\*(?P<x>[^*]{2,80}?)\*\*")
_MAX_ITEMS = 8
_MAX_WORDS = 6
_TIMEOUT_S = 60.0


def origin_target(question):
  """The company a "which ... originated from / attributable to <Name>"
  question names, or None."""
  for m in _TARGET.finditer(question or ""):
    words = [w for w in m.group("n").split() if not _STOP_NAME.match(w)]
    name = " ".join(words).strip(" .,'")
    if len(name) >= 3:
      return name
  return None


def _clean(cell):
  text = _CITE.sub(" ", cell or "").replace("**", "").replace("__", "").strip(" *_`")
  return re.sub(r"\s+", " ", text).strip()


def _usable(item, name):
  if not item or _SKIP_ITEM.match(item) or len(item) > 80:
    return False
  if not re.search(r"[A-Za-z]{3}", item) or re.search(r"[$%]", item):
    return False
  if item.endswith(":") or name.lower() in item.lower():
    return False
  return len(re.sub(r"\([^)]*\)", " ", item).split()) <= _MAX_WORDS


def _tables(draft):
  table: list[str] = []
  for line in (draft or "").splitlines() + [""]:
    if line.lstrip().startswith("|"):
      table.append(line.strip())
    elif table:
      yield table
      table = []


def _cells(line):
  return [c.strip() for c in line.strip().strip("|").split("|")]


def draft_items(draft, name):
  """Items the draft lists for the origin question: the first column of each
  table with an origin column (or one headed by ``name``); else bold bullet
  lead-ins. Up to eight, in draft order."""
  items: list[str] = []
  for table in _tables(draft):
    if len(table) < 3:
      continue
    header = _cells(table[0])
    if not any(_ORIGIN_HEADER.search(h) or name.lower() in h.lower() for h in header[1:]):
      continue
    for row in table[2:]:
      cells = _cells(row)
      item = _clean(cells[0]) if cells else ""
      if _usable(item, name) and item not in items:
        items.append(item)
  if not items:
    for line in (draft or "").splitlines():
      m = _BULLET_BOLD.match(line)
      item = _clean(m.group("x")) if m else ""
      if (
          m and _usable(item, name) and item not in items
          and not _PERIODISH.search(item)
          and not all(w.lower().strip(",.&") in _GENERIC for w in item.split())
      ):
        items.append(item)
  return items[:_MAX_ITEMS]


def _query(item):
  """Full-text query for ``item``: its name and any parenthetical alias."""
  main = re.sub(r"\s*\([^)]*\)", "", item).strip(" -–,")
  words = main.split()
  if words and words[0][:1].isupper():
    # "Brandname nasal spray" -> "Brandname": a capitalized name followed by
    # generic lowercase words.
    while len(words) > 1 and words[-1].islower():
      words.pop()
    main = " ".join(words)
  alias = [a.strip() for a in re.findall(r"\(([^)]*)\)", item) if len(a.strip()) >= 4]
  phrases = [p for p in [main, *alias] if p]
  return " OR ".join(f'"{p}"' for p in phrases[:2])


def _company(display):
  return re.sub(r"\s*\(CIK \d+\)\s*$", "", display or "").replace("  ", " ").strip()


async def _search(get_json, url, q, entity=None):
  params = {"q": q}  # no date range: full-text search covers 2001 on
  if entity:
    params["entityName"] = entity
  data = await get_json(url, params)
  hits = (data.get("hits") or {}).get("hits") or []
  total = ((data.get("hits") or {}).get("total") or {}).get("value", len(hits))
  buckets = ((data.get("aggregations") or {}).get("entity_filter") or {}).get("buckets") or []
  earliest = None
  for h in hits:
    src = h.get("_source") or {}
    key = (src.get("file_date") or "9999", src.get("form") or "",
           _company((src.get("display_names") or [""])[0]))
    if earliest is None or key < earliest:
      earliest = key
  return {"total": total, "earliest": earliest,
          "companies": [(_company(b.get("key")), b.get("doc_count", 0)) for b in buckets]}


async def _one(get_json, url, item, name):
  q = _query(item)
  everyone = await _search(get_json, url, q)
  if not everyone["total"]:
    first = re.sub(r"\s*\([^)]*\)", "", item).split()[0] if item.split() else ""
    if len(first) >= 5 and first[0].isupper() and first != item:
      q = f'"{first}"'
      everyone = await _search(get_json, url, q)
  own = await _search(get_json, url, q, entity=name) if everyone["total"] else None
  return {"item": item, "query": q, "all": everyone, "own": own}


async def lookup_origins(items, name, get_json=None):
  """One full-text search per item (all companies, then within ``name``)."""
  from financeharness.tools.research import filings

  get_json = get_json or filings._get_json  # noqa: SLF001
  url = filings._SEARCH_URL  # noqa: SLF001
  out: list[dict[str, Any]] = []

  async def run():
    for item in items:
      try:
        out.append(await _one(get_json, url, item, name))
      except Exception:  # noqa: BLE001 — a failed item is left out
        continue

  try:
    await asyncio.wait_for(run(), _TIMEOUT_S)
  except asyncio.TimeoutError:
    pass
  return out


def _when(e):
  return f"{e[1]} filed {e[0]} by {e[2]}" if e else "unknown"


def origin_section(results, name):
  """The lookup section added to the review prompt (empty when nothing ran)."""
  if not results:
    return ""
  lines = []
  for r in results:
    a, own = r["all"], r["own"]
    if not a["total"]:
      lines.append(f"- {r['item']}: no SEC filing of any company mentions it (searched {r['query']}).")
      continue
    others = ", ".join(f"{c} ({n})" for c, n in a["companies"][:5])
    if own and own["total"]:
      own_txt = (f"{name}'s own filings mention it in {own['total']} filing(s), earliest "
                 f"{_when(own['earliest'])}")
    else:
      own_txt = f"{name}'s own filings never mention it"
    single = len(a["companies"]) == 1
    tail = (f"; only one company's filings mention it: {others}" if single
            else f"; companies whose filings mention it most: {others}")
    lines.append(
        f"- {r['item']}: {own_txt}{tail}; {a['total']} filing(s) in all, earliest found "
        f"{_when(a['earliest'])}".rstrip(".") + "."
    )
  return (
      f"Origin lookup (the harness ran an SEC full-text search, all companies, for each "
      f"item your draft lists, because the question asks which items came from {name}):\n"
      + "\n".join(lines)
      + f"\nAn item {name} itself disclosed in its own filings, especially before the "
      f"deal, most likely came from {name}; an item {name}'s filings never mention most "
      f"likely did not, and the company that first disclosed it is its likely origin. Use "
      f"this when you check which items your draft attributes to {name}, and correct the "
      f"attribution and any figures that depend on it."
  )
