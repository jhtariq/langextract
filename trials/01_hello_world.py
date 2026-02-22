"""
Trial 01 — Hello World: Named Entity Extraction
================================================
The absolute bare minimum to see LangExtract's loop:
  text → prompt + examples → structured Extraction objects

Run:
    python trials/01_hello_world.py

What to observe:
  - Every result has extraction_class, extraction_text, attributes
  - extraction_text is VERBATIM from the source (copy-paste exact)
  - char_interval tells you exactly where in the string it was found
  - The output is always the same typed shape — no parsing needed
"""

import os
import dotenv
import langextract as lx

# Load LANGEXTRACT_API_KEY from .env if present
dotenv.load_dotenv()

# ── 1. Describe the task in plain English ─────────────────────────────────────
PROMPT = (
    "Extract every person name mentioned in the text. "
    "For each name, note their role (if stated) and any action they perform."
)

# ── 2. Teach the model with ONE concrete example ──────────────────────────────
#   Rules for good examples:
#   • extraction_text must be copy-pasted verbatim from `text`
#   • list extractions left-to-right as they appear
#   • no overlapping spans
EXAMPLES = [
    lx.data.ExampleData(
        text="Dr. Sarah Chen presented the findings while James Miller took notes.",
        extractions=[
            lx.data.Extraction(
                extraction_class="person",
                extraction_text="Dr. Sarah Chen",        # verbatim from text above
                attributes={"role": "presenter", "action": "presented findings"},
            ),
            lx.data.Extraction(
                extraction_class="person",
                extraction_text="James Miller",           # verbatim from text above
                attributes={"role": "unspecified", "action": "took notes"},
            ),
        ],
    )
]

# ── 3. The actual text to process ─────────────────────────────────────────────
TEXT = (
    "At the conference, Professor Alan Turing opened the session with a keynote. "
    "Later, Grace Hopper demonstrated her compiler to the audience. "
    "John von Neumann asked several pointed questions from the front row."
)

# ── 4. Run extraction ─────────────────────────────────────────────────────────
print("=" * 60)
print("Input text:")
print(f"  {TEXT}")
print("=" * 60)
print()

result = lx.extract(
    text_or_documents=TEXT,
    prompt_description=PROMPT,
    examples=EXAMPLES,
    model_id="gemini-2.5-flash",
    max_workers=1,   # free tier: 5 RPM — serialize to avoid 429s
)

# ── 5. Inspect results ────────────────────────────────────────────────────────
print(f"Found {len(result.extractions)} extractions:\n")

for i, ext in enumerate(result.extractions, 1):
    print(f"  [{i}] class       : {ext.extraction_class}")
    print(f"      text        : {ext.extraction_text!r}")
    if ext.attributes:
        for k, v in ext.attributes.items():
            print(f"      {k:<12}: {v}")
    if ext.char_interval:
        start = ext.char_interval.start_pos
        end   = ext.char_interval.end_pos
        # Verify grounding: slice the original text at char_interval
        grounded = TEXT[start:end] if start is not None and end is not None else "N/A"
        print(f"      chars [{start}:{end}] → {grounded!r}")
    print()

# ── 6. Save results and generate visualization ────────────────────────────────
import pathlib
out_dir = pathlib.Path(__file__).parent / "output"
out_dir.mkdir(parents=True, exist_ok=True)

lx.io.save_annotated_documents(
    [result],
    output_name="01_hello_world.jsonl",
    output_dir=str(out_dir),
)
print(f"Saved → {out_dir}/01_hello_world.jsonl")

html = lx.visualize(str(out_dir / "01_hello_world.jsonl"))
html_path = out_dir / "01_hello_world.html"
with open(html_path, "w") as f:
    f.write(html.data if hasattr(html, "data") else html)
print(f"Viz   → {html_path}  (open in browser)")
