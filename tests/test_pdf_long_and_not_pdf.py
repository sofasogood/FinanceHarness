"""Ground-truth test: a long PDF is read to its last page, and a web page served at
a PDF address is read as the web page it is.

Two failures seen in visit's fetch step:
- A long PDF (a 250-page annual report) took pdfplumber longer than the parse
  limit, and the whole document came back as "TimeoutError" with no text.
- A site answered a ".pdf" address with an HTML page (a downloads page, an
  "access denied" page); it went to the PDF parser and came back as
  "No /Root object! - Is this really a PDF?".

The documents below are generated here (made-up company, made-up figures), served
through a mocked HTTP transport; the right answer for each case is the text written
into the document itself. Run from harness/: ``python tests/test_pdf_long_and_not_pdf.py``;
exits non-zero when any case is wrong. Uses only ``visit_fetch.http_fetch``, which
exists before and after the change. No network access.
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import httpx  # noqa: E402


def _pdf(pages):
  """A minimal valid PDF with one text page per list of lines (Helvetica)."""

  def esc(t):
    return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

  objs = [None, None, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
  kids = []
  for lines in pages:
    body = "BT /F1 9 Tf 11 TL 40 800 Td " + " ".join(f"({esc(l)}) '" for l in lines) + " ET"
    stream = body.encode("latin-1")
    objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    content_no = len(objs)
    objs.append(
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % content_no
    )
    kids.append(len(objs))
  objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
  objs[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
      b" ".join(b"%d 0 R" % k for k in kids), len(kids))
  out = bytearray(b"%PDF-1.4\n")
  offsets = []
  for i, o in enumerate(objs, start=1):
    offsets.append(len(out))
    out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
  xref = len(out)
  out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
  for off in offsets:
    out += b"%010d 00000 n \n" % off
  out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
  return bytes(out)


FILLER = [
    f"Note {k}: the group measures its segments on an operating basis; amounts in"
    f" thousands of euro unless stated otherwise; line {k} of the narrative." for k in range(60)
]
N_LONG = 900
LONG_PAGES = [[f"Page {i + 1} of the Exampleland Annual Report"] + FILLER for i in range(N_LONG)]
LONG_PAGES[2] = ["Consolidated income statement", "Revenue | 48,213 | 45,907",
                 "Operating profit | 6,402 | 5,881"] + FILLER
LONG_PAGES[-1] = ["Five-year summary", "Dividend per share (cents) | 31.5 | 29.0",
                  "Employees at year end | 12,604 | 12,118"] + FILLER
LONG_PDF = _pdf(LONG_PAGES)
SHORT_PDF = _pdf([["Interim statement", "Net cash from operations | 1,975 | 1,644"]])

DOWNLOADS_HTML = """<!DOCTYPE html><html><head><title>Downloads</title></head><body>
<h1>Exampleland Holdings Annual Report 2024</h1>
<p>Download the annual report and financial statements 2024 as a PDF file, or the
tables of the financial statements 2024 as a spreadsheet. The report covers the
group's strategy, governance, risk management and audited consolidated accounts
for the year ended 31 December 2024, together with the auditor's report.</p>
<ul><li><a href="/files/ar-2024.pdf">Annual report and financial statements 2024 (PDF)</a></li>
<li><a href="/files/tables-2024.ods">Tables of the financial statements 2024 (ODS)</a></li></ul>
</body></html>"""

ROUTES = {
    "https://ir.exampleland.test/reports/annual-report-long.pdf":
        (200, "application/pdf", LONG_PDF),
    "https://ir.exampleland.test/reports/interim.pdf":
        (200, "application/pdf", SHORT_PDF),
    "https://ir.exampleland.test/downloads/annual-report-2024.pdf":
        (200, "text/html; charset=utf-8", DOWNLOADS_HTML.encode()),
    "https://cdn.exampleland.test/get/report-2024.pdf":
        (200, "application/pdf", DOWNLOADS_HTML.encode()),
}


def _handler(request):
  status, ctype, body = ROUTES.get(str(request.url), (404, "text/plain", b"not found"))
  return httpx.Response(status, headers={"content-type": ctype}, content=body)


_RealClient = httpx.AsyncClient


class _MockClient(_RealClient):
  def __init__(self, *args, **kwargs):
    kwargs["transport"] = httpx.MockTransport(_handler)
    super().__init__(*args, **kwargs)


# (url, phrases the fetched text must contain)
CASES = [
    ("https://ir.exampleland.test/reports/annual-report-long.pdf",
     ["Revenue | 48,213 | 45,907", "Operating profit | 6,402 | 5,881"]),
    ("https://ir.exampleland.test/reports/annual-report-long.pdf",
     ["Dividend per share (cents) | 31.5 | 29.0", "Employees at year end | 12,604 | 12,118",
      f"Page {N_LONG // 2} of the Exampleland Annual Report"]),
    ("https://ir.exampleland.test/reports/interim.pdf",
     ["Net cash from operations | 1,975 | 1,644"]),
    ("https://ir.exampleland.test/downloads/annual-report-2024.pdf",
     ["audited consolidated accounts for the year ended 31 December 2024", "not a PDF"]),
    ("https://cdn.exampleland.test/get/report-2024.pdf",
     ["audited consolidated accounts for the year ended 31 December 2024", "not a PDF"]),
]


async def main():
  httpx.AsyncClient = _MockClient
  from financeharness.tools.research.visit_fetch import http_fetch

  failures = 0
  fetched = {}
  for url, phrases in CASES:
    if url not in fetched:
      t0 = time.monotonic()
      fetched[url] = await http_fetch(url)
      print(f"     fetched {url.rsplit('/', 1)[-1]} in {time.monotonic() - t0:.1f}s:"
            f" ok={fetched[url].ok} error={fetched[url].error!r}")
    page = fetched[url]
    text = page.text if page.ok else ""
    # Line breaks inside a PDF line may differ by extractor; compare on single spaces.
    flat = " ".join(text.split())
    for phrase in phrases:
      ok = " ".join(phrase.split()) in flat
      failures += not ok
      print(f"{'ok  ' if ok else 'FAIL'} {url.rsplit('/', 1)[-1]}: {phrase!r}")

  print(f"\n{failures} failure(s)")
  return failures


if __name__ == "__main__":
  # The bar's timed-out parse thread keeps running; exit without waiting for it.
  code = 1 if asyncio.run(main()) else 0
  sys.stdout.flush()
  os._exit(code)
