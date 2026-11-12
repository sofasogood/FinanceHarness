"""The `sec_reported_financials` core tool — a company's reported figures from its SEC filings.

Every 10-K and 10-Q carries its financial statements as XBRL facts, which the
SEC serves per company (data.sec.gov/api/xbrl/companyfacts; free, no key).
Third-party sites that republish these numbers often shift fiscal years onto
calendar years, and the SEC's own ``fy`` and ``frame`` fields name the filing's
year rather than the period a value covers (CrowdStrike's year ended Jan 31,
2025 — its "FY2025" — is tagged fy 2024, frame CY2024). So each value here is
labeled from its own period end date and length, the way companies name their
fiscal years, and shown exactly as filed with the filing it came from.
"""

from __future__ import annotations

import datetime
import re

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research.filings import _get_json, _ticker_ciks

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
    "gross profit": ["GrossProfit"],
    "cost of revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
                        "CostOfSales"],
    "cost of sales": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfSales"],
    "inventory": ["InventoryNet", "InventoryFinishedGoods", "Inventories"],
    "total assets": ["Assets"],
    "total liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "Equity"],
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

_DESCRIPTION = (
    "A company's reported financial figures straight from its SEC filings (the"
    " XBRL data in every 10-K and 10-Q): revenue, net income, operating income,"
    " cost of revenue, inventory, debt, cash, interest expense, capex, shares,"
    " EPS, and any other tagged line item. Each value is exact as filed and"
    " labeled with the fiscal period it covers (e.g. 'fiscal year ended Jan 31,"
    " 2025 (FY2025)') and the filing it came from. Prefer it to third-party"
    " sites for a US-listed company's reported numbers. Not here: non-GAAP"
    " measures (Adjusted EBITDA) and guidance — read the filing or press release."
)


class ReportedFinancialsRequest(BaseModel):
  """Input for reported XBRL figures."""

  ticker: str = Field(Ellipsis, description="Stock ticker, e.g. 'CRWD' (or a CIK number).")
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
      None, description="Earliest calendar year of the period end to show."
  )
  end_year: int | None = Field(
      None, description="Latest calendar year of the period end to show."
  )

  @field_validator("items", mode="before")
  @classmethod
  def _wrap(cls, v):
    if isinstance(v, str):
      return [p.strip() for p in re.split(r"[;,\n]", v) if p.strip()] or [v]
    return v


def _date(s):
  return datetime.date.fromisoformat(s)


def _fy_name(end):
  """How a fiscal year ending on ``end`` is named. Years ending in late January
  or early February are named either way (Walmart's year ended Jan 31, 2025 is
  its fiscal 2025; Lowe's is its fiscal 2024), so both are given."""
  if end.month == 1 or (end.month == 2 and end.day <= 7):
    y = end.year
    return f"FY{y} or FY{y - 1} by the company's own naming"
  return f"FY{end.year}"


def _period_label(fact):
  """Words for the period a fact covers, from its own dates."""
  end = _date(fact["end"])
  when = f"{_MONTHS[end.month - 1]} {end.day}, {end.year}"
  if "start" not in fact:
    return f"as of {when}", "instant"
  days = (end - _date(fact["start"])).days
  if 350 <= days <= 380:
    return f"fiscal year ended {when} ({_fy_name(end)})", "annual"
  if 80 <= days <= 100:
    return f"quarter ended {when}", "quarterly"
  if 170 <= days <= 190:
    return f"six months ended {when}", "ytd"
  if 260 <= days <= 285:
    return f"nine months ended {when}", "ytd"
  return f"{days} days ended {when}", "other"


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


def _match(item, concepts):
  """The company's concepts that best fit ``item``: exact tag, synonyms, then label words."""
  by_tag = {c[1]: c for c in concepts}
  if item in by_tag:
    return [by_tag[item]]
  key = item.lower().strip()
  picked = [by_tag[t] for t in _SYNONYMS.get(key, []) if t in by_tag]
  if len(picked) >= _MAX_CONCEPTS_PER_TERM:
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


def _rows(units, period, start_year, end_year):
  """Latest-filed value per period, newest first, with any restatement noted."""
  rows = []
  for unit, facts in units.items():
    by_period: dict[tuple, list] = {}
    for f in facts:
      if not f.get("end") or f.get("form", "").upper().startswith(("S-", "8-K")):
        continue
      label, kind = _period_label(f)
      if period == "annual" and kind not in ("annual", "instant"):
        continue
      if period == "quarterly" and kind not in ("quarterly", "instant"):
        continue
      if kind == "instant" and period == "annual" and f.get("fp") not in ("FY", None):
        continue
      end = _date(f["end"])
      if (start_year and end.year < start_year) or (end_year and end.year > end_year):
        continue
      by_period.setdefault((f.get("start"), f["end"], unit), []).append((label, f))
    for (_s, end, unit_), group in by_period.items():
      group.sort(key=lambda x: x[1].get("filed") or "")
      label, first = group[0]
      latest = group[-1][1]
      rows.append((end, label, first, latest if latest["val"] != first["val"] else None, unit_))
  rows.sort(key=lambda r: r[0], reverse=True)
  return rows[:_MAX_PERIODS]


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
  if cik is None:
    cik = (await _ticker_ciks([t]))[0]
  facts = await _company_facts(cik)
  concepts = _concepts(facts)
  if not concepts:
    raise ToolError(f"the SEC has no XBRL financial data for {req.ticker}")
  period = req.period.lower().strip()
  if period not in ("annual", "quarterly", "all"):
    period = "annual"
  parts = [f"{facts.get('entityName', req.ticker)} (CIK {cik}) — reported in SEC filings (XBRL):"]
  unmatched = []
  shown = 0
  for item in req.items:
    matched = _match(item, concepts)
    blocks = []
    for tax, tag, label, units in matched:
      rows = _rows(units, period, req.start_year, req.end_year)
      if rows:
        blocks.append(_render_concept(tax, tag, label, rows, cik))
    if blocks:
      parts.append(f"\n### {item}\n" + "\n\n".join(blocks))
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
      "\nPeriods are named from each value's own dates: a company's fiscal year"
      " is usually named for the calendar year it ends in. Each value is as first"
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
