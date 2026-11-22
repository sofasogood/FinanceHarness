"""The `sec_reported_financials` core tool — a company's reported figures from its SEC filings.

Every 10-K and 10-Q carries its financial statements as XBRL facts, which the
SEC serves per company (data.sec.gov/api/xbrl/companyfacts; free, no key).
Third-party sites that republish these numbers often shift fiscal years onto
calendar years, and the SEC's own ``fy`` and ``frame`` fields name the filing's
year rather than the period a value covers (a year ended Jan 31, 2025 that the
company calls "FY2025" can be tagged fy 2024, frame CY2024). So each value here is
labeled from its own period end date and length, the way companies name their
fiscal years, and shown exactly as filed with the filing it came from.
"""

from __future__ import annotations

import ast
import datetime
import json
import re

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.as_of import run_question_day_dates
from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research.filings import _get_json, _ticker_cik

_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_ARCHIVES = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/"
_FACTS: dict[str, dict] = {}  # CIK -> companyfacts payload, fetched once per process
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_MAX_CONCEPTS_PER_TERM = 3
_MAX_PERIODS = 10

# Plain-language names for the most asked-for line items -> XBRL tags, in order
# of preference. Anything else is matched against the company's own labels.
_SYNONYMS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "Revenue"],
    "sales": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
              "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
                   "ProfitLossAttributableToOwnersOfParent"],
    "operating income": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    "ebitda": ["OperatingIncomeLoss", "DepreciationDepletionAndAmortization",
               "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet"],
    "ebit": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    "ebitdar": ["OperatingIncomeLoss", "DepreciationDepletionAndAmortization",
                "OperatingLeaseCost", "DepreciationAndAmortization"],
    "gross profit": ["GrossProfit"],
    "cost of revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
                        "CostOfSales"],
    "cost of sales": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfSales"],
    "inventory": ["InventoryNet", "InventoryFinishedGoods", "Inventories"],
    "total assets": ["Assets"],
    "total liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "Equity"],
    "liabilities and equity": ["LiabilitiesAndStockholdersEquity"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "CashAndCashEquivalents"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtCurrent", "DebtCurrent",
             "ShortTermBorrowings", "DebtInstrumentCarryingAmount"],
    "interest expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
                         "InterestIncomeExpenseNonoperatingNet", "InterestExpenseNet"],
    "depreciation": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                     "DepreciationAmortizationAndAccretionNet", "Depreciation"],
    "amortization": ["AmortizationOfIntangibleAssets", "DepreciationDepletionAndAmortization"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "capital expenditures": ["PaymentsToAcquirePropertyPlantAndEquipment",
                             "PaymentsToAcquireProductiveAssets"],
    "operating cash flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "free cash flow": ["NetCashProvidedByUsedInOperatingActivities",
                       "PaymentsToAcquirePropertyPlantAndEquipment"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "shares outstanding": ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding",
                           "WeightedAverageNumberOfSharesOutstandingBasic",
                           "WeightedAverageNumberOfDilutedSharesOutstanding"],
    "weighted average shares": ["WeightedAverageNumberOfSharesOutstandingBasic",
                                "WeightedAverageNumberOfDilutedSharesOutstanding"],
    "income tax": ["IncomeTaxExpenseBenefit"],
    "pretax income": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "r&d": ["ResearchAndDevelopmentExpense"],
    "research and development": ["ResearchAndDevelopmentExpense"],
    "sg&a": ["SellingGeneralAndAdministrativeExpense"],
    "operating lease cost": ["OperatingLeaseCost", "OperatingLeaseExpense", "LeaseCost"],
    "rent expense": ["OperatingLeaseCost", "OperatingLeaseExpense", "LeaseCost"],
    "goodwill": ["Goodwill"],
    "intangible assets": ["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"],
    "dividends": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock",
                  "CommonStockDividendsPerShareDeclared"],
    "share repurchases": ["PaymentsForRepurchaseOfCommonStock"],
    "stock-based compensation": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "restructuring": ["RestructuringCharges", "RestructuringAndRelatedCostIncurredCost",
                      "RestructuringCosts"],
    "accounts receivable": ["AccountsReceivableNetCurrent"],
    "accounts payable": ["AccountsPayableCurrent"],
    "current assets": ["AssetsCurrent"],
    "current liabilities": ["LiabilitiesCurrent"],
    "property and equipment": ["PropertyPlantAndEquipmentNet"],
}

# Measures companies do not report as a GAAP line item: built from the items above.
_BUILT_FROM = {
    "ebitda": (
        "EBITDA is not a reported line item. GAAP EBITDA = operating income +"
        " depreciation and amortization (D&A from the cash-flow statement), or net"
        " income + interest + income taxes + D&A. Components:"
    ),
    "ebit": "EBIT is not a reported line item; operating income is the usual GAAP measure:",
    "ebitdar": (
        "EBITDAR is not a reported line item: EBITDA (operating income + D&A) plus"
        " rent (operating lease cost). Components:"
    ),
}

_DESCRIPTION = (
    "A company's reported financial figures straight from its SEC filings (the"
    " XBRL data in every 10-K and 10-Q): revenue, net income, operating income,"
    " cost of revenue, inventory, debt, cash, interest expense, capex, shares,"
    " EPS, and any other tagged line item. Each value is exact as filed and"
    " labeled with the period it covers, end date first (e.g. 'year ended"
    " 2025-01-31 (company's fiscal 2025)'), and the filing it came from. Prefer it to third-party"
    " sites for a US-listed company's reported numbers. Not here: non-GAAP"
    " measures (Adjusted EBITDA) and guidance — read the filing or press release."
)



_QUOTES = "\"'\u2018\u2019\u201c\u201d`"


def _clean_item(s):
  """One item name without the brackets and quotes of a list written as text."""
  return s.strip().strip("[]").strip().strip(_QUOTES).strip()


def _split_items(text):
  """Items sent as one string: a JSON or Python list, else names separated by

  commas, semicolons or new lines (only outside quotes, so a quoted name that
  contains a comma stays whole)."""
  s = text.strip()
  if s.startswith("[") and s.endswith("]"):
    for parse in (json.loads, ast.literal_eval):
      try:
        parsed = parse(s)
      except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        continue
      if isinstance(parsed, (list, tuple)):
        out = [_clean_item(str(x)) for x in parsed]
        return [x for x in out if x] or [s]
  parts, buf, quote = [], [], None
  for ch in s:
    if quote:
      if ch == quote or (quote == "\u201c" and ch == "\u201d") or (quote == "\u2018" and ch == "\u2019"):
        quote = None
      buf.append(ch)
    elif ch in "\"'\u201c\u2018" and not (ch == "'" and buf and buf[-1].isalnum()):
      quote = ch
      buf.append(ch)
    elif ch in ",;\n":
      parts.append("".join(buf))
      buf = []
    else:
      buf.append(ch)
  parts.append("".join(buf))
  out = [_clean_item(p) for p in parts]
  return [x for x in out if x] or [s]


class ReportedFinancialsRequest(BaseModel):
  """Input for reported XBRL figures."""

  ticker: str = Field(Ellipsis, description="Stock ticker, e.g. 'AAPL' (or a CIK number).")
  items: list[str] = Field(
      Ellipsis,
      description=(
          "Line items in plain words or XBRL tags, e.g. ['revenue', 'inventory',"
          " 'interest expense'] or ['RevenueFromContractWithCustomerExcludingAssessedTax']."
      ),
  )
  period: str = Field(
      "annual", description="'annual' (fiscal years, default), 'quarterly', or 'all'."
  )
  start_year: int | None = Field(
      None, description="Earliest fiscal year to show (as the company names it, e.g. 2024 for FY2024)."
  )
  end_year: int | None = Field(
      None, description="Latest fiscal year to show (as the company names it)."
  )

  @field_validator("items", mode="before")
  @classmethod
  def _wrap(cls, v):
    if isinstance(v, str):
      return _split_items(v)
    if isinstance(v, list):
      return [_clean_item(str(x)) for x in v if _clean_item(str(x))]
    return v


def _date(s):
  return datetime.date.fromisoformat(s)


def _fiscal_offset(facts):
  """end year − fiscal year for this company's annual periods, from the SEC's
  ``fy`` field on its 10-Ks; None when that is missing or inconsistent (some
  filers' fy is erratic)."""
  import collections

  own: dict[str, tuple[str, int]] = {}  # accession -> (latest period end, fy)
  for tags in (facts.get("facts") or {}).values():
    for body in tags.values():
      for unit_facts in (body.get("units") or {}).values():
        for f in unit_facts:
          if f.get("form") not in ("10-K", "20-F", "40-F") or f.get("fp") != "FY":
            continue
          if not f.get("fy") or not f.get("end") or not f.get("accn") or not f.get("start"):
            continue
          if not 350 <= (_date(f["end"]) - _date(f["start"])).days <= 380:
            continue  # only a full fiscal year's own end date
          cur = own.get(f["accn"])
          if cur is None or f["end"] > cur[0]:
            own[f["accn"]] = (f["end"], int(f["fy"]))
  if not own:
    return None
  latest_end = _date(max(end for end, _ in own.values()))
  md = (latest_end.month, latest_end.day)
  offsets = collections.Counter(
      _date(end).year - fy for end, fy in own.values() if _date(end).year - fy in (0, 1)
  )
  if offsets:
    off, n = offsets.most_common(1)[0]
    if n / sum(offsets.values()) >= 0.8 and n >= 2:
      return off, md, False
  # The fy field is erratic. Fall back on the usual convention: a year that
  # always ends on the same date (e.g. a fixed Jan 31) is named for the
  # year it ends in; a 52/53-week year whose end date moves (common among
  # retailers) is named for the year it starts in.
  ends = collections.Counter(end[5:] for end, _ in own.values())
  top, k = ends.most_common(1)[0]
  fixed = k / sum(ends.values()) >= 0.8
  if latest_end.month in (1, 2) and len(own) >= 2:
    return (0 if fixed else 1), md, True
  if latest_end.month not in (1, 2):
    return 0, md, True
  return None


def _fiscal_year(end, offset):
  """The fiscal year the date ``end`` falls in, as the company names it, or None
  if unknown. ``offset`` is (end year − fiscal year, fiscal year end month/day)."""
  if offset is not None:
    off, (m, d), _inferred = offset
    # the first fiscal year end on or after ``end`` (a week's slack for 52/53-week years)
    fye = datetime.date(end.year, m, min(d, 28))
    if end > fye + datetime.timedelta(days=7):
      fye = datetime.date(end.year + 1, m, min(d, 28))
    return fye.year - off
  if end.month == 1 or (end.month == 2 and end.day <= 7):
    return None  # late-Jan/early-Feb year ends are named either way
  return end.year


def _fy_name(end, offset=None):
  fy = _fiscal_year(end, offset)
  if fy is not None:
    if offset is None:
      return f"company's fiscal {fy}"
    return f"company's fiscal {fy}" + (" by the usual convention" if offset[2] else "")
  return f"company's fiscal {end.year} or {end.year - 1}"


_NAMED_MARK = " ◀ period end the question names"


def _named_ends():
  """Period-end dates the current question names in full (day, month, year)."""
  try:
    return run_question_day_dates()
  except Exception:  # noqa: BLE001 - outside a run: nothing to mark
    return set()


def _period_label(fact, offset=None):
  """Words for the period a fact covers, from its own dates."""
  end = _date(fact["end"])
  when = end.isoformat()
  if "start" not in fact:
    fy = _fiscal_year(end, offset)
    if offset is not None and fy is not None and _fiscal_year(end + datetime.timedelta(days=15), offset) != fy:
      return f"as of {when} (end of company's fiscal {fy})", "instant"
    return f"as of {when}", "instant"
  days = (end - _date(fact["start"])).days + 1
  if 350 <= days <= 380:
    return f"year ended {when} ({_fy_name(end, offset)}; {days} days)", "annual"
  if 80 <= days <= 100:
    return f"quarter ended {when} ({days} days)", "quarterly"
  if 170 <= days <= 190:
    return f"six months ended {when}", "ytd"
  if 260 <= days <= 285:
    return f"nine months ended {when}", "ytd"
  return f"{days} days ended {when}", "other"


def _in_years(end, start_year, end_year, offset):
  """Whether a period ending on ``end`` falls in the requested fiscal years."""
  fy = _fiscal_year(end, offset)
  if fy is None:  # unknown naming: accept either reading
    lo_ok = not start_year or end.year >= start_year
    hi_ok = not end_year or end.year - 1 <= end_year
    return lo_ok and hi_ok
  return (not start_year or fy >= start_year) and (not end_year or fy <= end_year)


def _fmt(val, unit):
  sign = "-" if val < 0 else ""
  a = abs(val)
  if unit == "USD" and a >= 1000:
    return f"{sign}${a:,.0f} ({sign}${a / 1e6:,.1f} million)"
  if unit == "USD":
    return f"{sign}${a:,.2f}"
  if unit == "USD/shares":
    return f"{sign}${a:,.2f} per share"
  if unit == "shares":
    return f"{val:,.0f} shares"
  return f"{val:,} {unit}"


def _concepts(facts):
  """Every tagged concept of the company: (taxonomy, tag, label, units dict)."""
  out = []
  for tax, tags in (facts.get("facts") or {}).items():
    for tag, body in tags.items():
      out.append((tax, tag, body.get("label") or tag, body.get("units") or {}))
  return out


def _words(s):
  return set(re.findall(r"[a-z0-9&]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower()))



def _equity_key(item):
  """'equity' or 'liabilities and equity' for the usual wordings of either.

  Without this, 'total stockholders' equity' fell to loose label matching and
  ranked LiabilitiesAndStockholdersEquity (or EquityMethodInvestments) first."""
  words = re.findall(r"[a-z]+", item.lower().replace("\u2019", "'").replace("'s", "s"))
  ws = [w for w in words if w not in ("total", "the", "of", "s", "and")]
  if not ws or ws[-1] != "equity":
    return None
  rest = set(ws[:-1])
  if "liabilities" in rest or "liability" in rest:
    return "liabilities and equity" if rest <= {"liabilities", "liability", "stockholders",
                                                  "shareholders"} else None
  if rest <= {"stockholders", "shareholders", "common", "book"}:
    return "equity"
  return None


def _match(item, concepts):
  """The company's concepts that best fit ``item``: exact tag, synonyms, then label words."""
  by_tag = {c[1]: c for c in concepts}
  if item in by_tag:
    return [by_tag[item]]
  key = _equity_key(item) or item.lower().strip()
  picked = [by_tag[t] for t in _SYNONYMS.get(key, []) if t in by_tag]
  if picked:  # a known line item: its standard tags, not loose word matches
    return picked[:_MAX_CONCEPTS_PER_TERM]
  want = _words(item) - {"total", "the", "of", "and", "net", "a", "for"}
  if not want:
    return picked
  need = min(2, len(want))
  scored = []
  for c in concepts:
    if c in picked:
      continue
    have = _words(c[2]) | _words(c[1])
    hit = len(want & have)
    if hit >= need and hit / len(want) >= 0.6:
      # favour concepts that cover more of the request and say little else
      scored.append((hit / len(want) - 0.02 * len(have - want), c))
  scored.sort(key=lambda x: -x[0])
  return (picked + [c for _s, c in scored])[:_MAX_CONCEPTS_PER_TERM]


def _rows(units, period, start_year, end_year, offset=None, named=frozenset()):
  """Latest-filed value per period, newest first, with any restatement noted.

  A period ending on a date the question names is kept whatever the year
  filter (the company may call that year by another number)."""
  rows = []
  for unit, facts in units.items():
    by_period: dict[tuple, list] = {}
    for f in facts:
      if not f.get("end") or f.get("form", "").upper().startswith(("S-", "8-K")):
        continue
      label, kind = _period_label(f, offset)
      if period == "annual" and kind not in ("annual", "instant"):
        continue
      if period == "quarterly" and kind not in ("quarterly", "instant"):
        continue
      if kind == "instant" and period == "annual" and f.get("fp") not in ("FY", None):
        continue
      end = _date(f["end"])
      # a balance sheet's opening value is the previous year's closing one
      lo_year = start_year - 1 if (start_year and kind == "instant") else start_year
      if end not in named and not _in_years(end, lo_year, end_year, offset):
        continue
      by_period.setdefault((f.get("start"), f["end"], unit), []).append((label, f))
    for (_s, end, unit_), group in by_period.items():
      group.sort(key=lambda x: x[1].get("filed") or "")
      label, first = group[0]
      latest = group[-1][1]
      rows.append((end, label, first, latest if latest["val"] != first["val"] else None, unit_))
  rows.sort(key=lambda r: r[0], reverse=True)
  keep = rows[:_MAX_PERIODS]
  keep += [r for r in rows[_MAX_PERIODS:] if _date(r[0]) in named]
  return [
      (e, lab + _NAMED_MARK if _date(e) in named else lab, f, la, u) for e, lab, f, la, u in keep
  ]


def _render_concept(tax, tag, label, rows, cik):
  lines = [f"**{label}** ({tax}:{tag})"]
  for _end, plabel, f, first, unit in rows:  # f: as first reported
    acc = (f.get("accn") or "").replace("-", "")
    src = f"{f.get('form', '')} filed {f.get('filed', '')}"
    url = _ARCHIVES.format(cik=int(cik), acc=acc) if acc else ""
    line = f"- {plabel}: {_fmt(f['val'], unit)} — {src} {url}".rstrip()
    if first is not None:  # here: the later filing's differing value
      line += (
          f" (a later {first.get('form', '')} filed {first.get('filed', '')} reports"
          f" {_fmt(first['val'], unit)}: restated, recast or rounded)"
      )
    lines.append(line)
  return "\n".join(lines)


async def _company_facts(cik):
  if cik not in _FACTS:
    _FACTS[cik] = await _get_json(_FACTS_URL.format(cik=cik.zfill(10)), None)
  return _FACTS[cik]


async def _handler(req):
  t = req.ticker.strip()
  cik = t.upper().removeprefix("CIK").lstrip("0") if t.upper().removeprefix("CIK").isdigit() else None
  id_note = ""
  if cik is None:
    # Fiscal years' reports are filed from the first year to the year after the last.
    filed = (
        (f"{req.start_year}-01-01" if req.start_year else None,
         f"{req.end_year + 1}-12-31" if req.end_year else None)
        if req.start_year or req.end_year else None
    )
    cik, id_note = await _ticker_cik(t, filed)
  facts = await _company_facts(cik)
  concepts = _concepts(facts)
  offset = _fiscal_offset(facts)
  named = frozenset(_named_ends())
  if not concepts:
    raise ToolError(f"the SEC has no XBRL financial data for {req.ticker}")
  period = req.period.lower().strip()
  if period not in ("annual", "quarterly", "all"):
    period = "annual"
  parts = [
      (f"{id_note}\n\n" if id_note else "")
      + f"{facts.get('entityName', req.ticker)} (CIK {cik}) — reported in SEC filings (XBRL):"
  ]
  unmatched = []
  shown = 0
  for item in req.items:
    matched = _match(item, concepts)
    blocks = []
    for tax, tag, label, units in matched:
      rows = _rows(units, period, req.start_year, req.end_year, offset, named)
      if rows:
        blocks.append(_render_concept(tax, tag, label, rows, cik))
    if blocks:
      note = _BUILT_FROM.get(item.lower().strip(), "")
      parts.append(f"\n### {item}\n" + (note + "\n" if note else "") + "\n\n".join(blocks))
      shown += len(blocks)
    else:
      unmatched.append(item)
  if unmatched:
    parts.append(
        f"\nNo tagged {period} values found for: {unmatched}. Try another name"
        " (the statement's own wording), period='all', or read the filing"
        " (sec_filing_search, then visit)."
    )
  if not shown:
    raise ToolError("\n".join(parts[1:]).strip())
  parts.append(
      "\nEach period is named by its end date; the company's own fiscal-year"
      " number follows (from its 10-Ks where consistent, else both readings) and"
      " may differ from the question's name for the year ending on that date. Each value is as first"
      " reported in the filing for that period (units as filed, USD unless noted)."
  )
  return ToolResponse(
      markdown="\n".join(parts),
      structured={"cik": cik, "entity": facts.get("entityName"), "concepts": shown},
      meta={"provider": "sec-xbrl", "unmatched": unmatched},
  )


SPEC = ToolSpec(
    name="sec_reported_financials",
    display_name="research.sec_reported_financials",
    tier="core",
    description=_DESCRIPTION,
    request_schema=ReportedFinancialsRequest,
    handler=_handler,
    tags=("sec", "filings", "research", "fundamentals"),
)
