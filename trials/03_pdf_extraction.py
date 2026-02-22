"""
Trial 03 — PDF Extraction
==========================
Reads a real PDF, extracts raw text with pypdf, then uses LangExtract
to pull structured fields: section headings, key findings, and author names.

This trial uses the "Attention Is All You Need" paper (Vaswani et al., 2017)
as a sample — it's publicly available on arXiv and small enough to download fast.

Run:
    python trials/03_pdf_extraction.py

What to observe:
  - char_interval lets you verify EXACTLY where each finding was in the PDF text
  - LangExtract handles multi-page text seamlessly via chunking
  - You can swap PDF_URL or PDF_PATH for your own document with zero code changes
"""

import pathlib
import urllib.request
import dotenv
import langextract as lx

try:
    import pypdf
except ImportError:
    raise SystemExit("pypdf not installed. Run: pip install pypdf")

dotenv.load_dotenv()

# ── Config: swap these for your own PDF ──────────────────────────────────────
PDF_URL  = "https://arxiv.org/pdf/1706.03762"   # Attention Is All You Need
PDF_PATH = pathlib.Path(__file__).parent / "output" / "sample.pdf"
OUT_DIR  = pathlib.Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Download PDF if needed ─────────────────────────────────────────────────
if not PDF_PATH.exists():
    print(f"Downloading sample PDF from arXiv...")
    urllib.request.urlretrieve(PDF_URL, PDF_PATH)
    print(f"  Saved → {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} KB)")
else:
    print(f"Using cached PDF: {PDF_PATH}")

# ── 2. Extract text with pypdf ────────────────────────────────────────────────
reader = pypdf.PdfReader(str(PDF_PATH))
pages  = [page.extract_text() or "" for page in reader.pages]
full_text = "\n\n".join(pages)

print(f"\nPDF pages   : {len(reader.pages)}")
print(f"Total chars : {len(full_text):,}")
print(f"Preview     : {full_text[:200]!r}")
print()

# ── 3. Prompt ─────────────────────────────────────────────────────────────────
PROMPT = """\
Extract structured information from this academic paper. Find:
- section_heading: major section titles (e.g. "Abstract", "Introduction", "Conclusion")
- key_finding: a specific technical claim, result, or contribution stated by the authors
- author: person name listed as a paper author

Extract entities in the order they appear. Use the exact text as written in the paper.\
"""

# ── 4. Examples ───────────────────────────────────────────────────────────────
EXAMPLES = [
    lx.data.ExampleData(
        text="""\
3 Model Architecture

Most competitive neural sequence transduction models have an encoder-decoder structure.
We propose a new simple network architecture, the Transformer.
The model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task.""",
        extractions=[
            lx.data.Extraction(
                extraction_class="section_heading",
                extraction_text="3 Model Architecture",
                attributes={"level": "major"},
            ),
            lx.data.Extraction(
                extraction_class="key_finding",
                extraction_text="We propose a new simple network architecture, the Transformer.",
                attributes={"type": "contribution"},
            ),
            lx.data.Extraction(
                extraction_class="key_finding",
                extraction_text="The model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task.",
                attributes={"type": "result", "metric": "BLEU", "value": "28.4"},
            ),
        ],
    ),
    lx.data.ExampleData(
        text="""\
Ashish Vaswani, Noam Shazeer, Niki Parmar

Abstract

The dominant sequence transduction models are based on complex recurrent
or convolutional neural networks that include an encoder and a decoder.""",
        extractions=[
            lx.data.Extraction(
                extraction_class="author",
                extraction_text="Ashish Vaswani",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="author",
                extraction_text="Noam Shazeer",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="author",
                extraction_text="Niki Parmar",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="section_heading",
                extraction_text="Abstract",
                attributes={"level": "major"},
            ),
        ],
    ),
]

# ── 5. Run extraction (first 3 pages — free tier is 5 RPM for gemini-2.5-flash)
# Free tier limit: 5 req/min. max_workers=1 serializes calls to stay under it.
# To process more pages, upgrade to a paid key or switch to gemini-2.0-flash (15 RPM free).
sample_text = "\n\n".join(pages[:3])
print(f"Processing first 3 pages ({len(sample_text):,} chars)...")
print("Extracting (serialized to respect free-tier 5 RPM limit)...")

result = lx.extract(
    text_or_documents=sample_text,
    prompt_description=PROMPT,
    examples=EXAMPLES,
    model_id="gemini-2.5-flash",
    max_char_buffer=2000,   # larger chunks = fewer API calls
    extraction_passes=1,    # 1 pass to minimize calls on free tier
    max_workers=1,          # serialize: no parallel bursts on free tier
)

# ── 6. Display results ────────────────────────────────────────────────────────
from collections import defaultdict
by_class = defaultdict(list)
for ext in result.extractions:
    by_class[ext.extraction_class].append(ext)

print(f"\nTotal extractions: {len(result.extractions)}\n")

# Authors
authors = by_class.get("author", [])
if authors:
    print(f"AUTHORS ({len(authors)}):")
    for a in authors:
        print(f"  • {a.extraction_text}")
    print()

# Section headings
headings = by_class.get("section_heading", [])
if headings:
    print(f"SECTION HEADINGS ({len(headings)}):")
    for h in headings:
        print(f"  § {h.extraction_text}")
    print()

# Key findings with grounding proof
findings = by_class.get("key_finding", [])
if findings:
    print(f"KEY FINDINGS ({len(findings)}):")
    for i, f in enumerate(findings[:10], 1):   # show first 10
        print(f"  [{i}] {f.extraction_text[:100]!r}")
        if f.attributes:
            for k, v in f.attributes.items():
                if v:
                    print(f"       {k}: {v}")
        # Grounding verification
        if f.char_interval and f.char_interval.start_pos is not None:
            s, e = f.char_interval.start_pos, f.char_interval.end_pos
            grounded = sample_text[s:e]
            match = grounded == f.extraction_text
            print(f"       chars [{s}:{e}] — grounding {'EXACT' if match else 'FUZZY'}")
        print()

# ── 7. Save + visualize ───────────────────────────────────────────────────────
lx.io.save_annotated_documents(
    [result],
    output_name="03_pdf_extraction.jsonl",
    output_dir=str(OUT_DIR),
)

html = lx.visualize(str(OUT_DIR / "03_pdf_extraction.jsonl"))
html_path = OUT_DIR / "03_pdf_extraction.html"
with open(html_path, "w") as f:
    f.write(html.data if hasattr(html, "data") else html)

print(f"Saved → {OUT_DIR}/03_pdf_extraction.jsonl")
print(f"Viz   → {html_path}  (open in browser)")
