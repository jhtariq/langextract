"""
Trial 04 — VQA vs LangExtract: Side-by-Side Comparison
=======================================================
Same medical text. Same question. Two approaches. Very different outputs.

VQA style  : Ask Gemini a direct freeform question → get prose back
LangExtract: Give structured examples → get typed, grounded objects back

Run:
    python trials/04_vqa_comparison.py

What to observe:
  - VQA answer is freeform prose — you'd need regex/parsing to use it in code
  - VQA format varies every run — brittle for pipelines
  - LangExtract output is always a typed list — directly iterable, no parsing
  - LangExtract char_interval lets you verify each extraction in the source
  - Try running VQA 3× and compare outputs — they'll differ. LangExtract won't.
"""

import os
import pathlib
import dotenv
import langextract as lx
from google import genai

dotenv.load_dotenv()

API_KEY = os.environ.get("LANGEXTRACT_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise SystemExit("Set LANGEXTRACT_API_KEY in your environment or .env file.")

# ── Shared input text ─────────────────────────────────────────────────────────
CLINICAL_NOTE = """\
PATIENT: John D., 54M
DATE: 2025-02-19

Chief Complaint: Chest tightness and shortness of breath on exertion.

Current Medications:
  - Lisinopril 10mg PO daily (hypertension, started 2022)
  - Metformin 500mg PO twice daily (Type 2 diabetes, started 2021)
  - Aspirin 81mg PO daily (cardiovascular prophylaxis)
  - Atorvastatin 40mg PO at bedtime (hyperlipidemia, started 2023)

Allergies: Penicillin (rash), Sulfa drugs (anaphylaxis)

Assessment:
  Likely stable angina. Recommend stress ECG and cardiology referral.
  Consider adding Amlodipine 5mg PO daily for better BP control.
  Hold Metformin 48h before contrast imaging.
"""

DIVIDER = "=" * 65

# ══════════════════════════════════════════════════════════════════
# APPROACH A — VQA (Visual Question Answering / direct Q&A)
# ══════════════════════════════════════════════════════════════════
print(DIVIDER)
print("APPROACH A: VQA (direct Gemini question)")
print(DIVIDER)

client = genai.Client(api_key=API_KEY)

vqa_question = (
    "List all medications, their dosages, routes of administration, "
    "frequency, and the conditions they treat from this clinical note:\n\n"
    + CLINICAL_NOTE
)

vqa_response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=vqa_question,
)
vqa_text = vqa_response.text

print("Question asked:")
print("  'List all medications, their dosages, routes, frequency, and conditions...'")
print()
print("Raw answer:")
print(vqa_text)
print()
print("Problems with this output:")
print("  • It's prose — to use it in code you'd write regex or another LLM call")
print("  • Format changes every run (bullet points? numbered? tables?)")
print("  • No character positions — can't verify WHERE this came from")
print("  • If the model hallucinates a drug, you won't know")

# ══════════════════════════════════════════════════════════════════
# APPROACH B — LangExtract structured extraction
# ══════════════════════════════════════════════════════════════════
print()
print(DIVIDER)
print("APPROACH B: LangExtract (structured, grounded)")
print(DIVIDER)

PROMPT = """\
Extract medication information from the clinical note.
For each medication mention, extract:
- medication: the drug name exactly as written
- dosage: dose amount and unit
- route: route of administration (PO = by mouth, IV, etc.)
- frequency: how often it is taken
- condition: the condition it treats (if stated)
- action: any instruction about the medication (e.g., "hold 48h", "consider adding")

Extract entities in the order they appear. Use exact text from the note.\
"""

EXAMPLES = [
    lx.data.ExampleData(
        text="Warfarin 5mg PO daily for atrial fibrillation. Monitor INR weekly.",
        extractions=[
            lx.data.Extraction(
                extraction_class="medication",
                extraction_text="Warfarin",
                attributes={"medication_group": "Warfarin"},
            ),
            lx.data.Extraction(
                extraction_class="dosage",
                extraction_text="5mg",
                attributes={"medication_group": "Warfarin"},
            ),
            lx.data.Extraction(
                extraction_class="route",
                extraction_text="PO",
                attributes={"medication_group": "Warfarin"},
            ),
            lx.data.Extraction(
                extraction_class="frequency",
                extraction_text="daily",
                attributes={"medication_group": "Warfarin"},
            ),
            lx.data.Extraction(
                extraction_class="condition",
                extraction_text="atrial fibrillation",
                attributes={"medication_group": "Warfarin"},
            ),
            lx.data.Extraction(
                extraction_class="action",
                extraction_text="Monitor INR weekly",
                attributes={"medication_group": "Warfarin"},
            ),
        ],
    )
]

result = lx.extract(
    text_or_documents=CLINICAL_NOTE,
    prompt_description=PROMPT,
    examples=EXAMPLES,
    model_id="gemini-2.5-flash",
    max_workers=1,   # free tier: 5 RPM — serialize to avoid 429s
)

print(f"Extractions returned: {len(result.extractions)}")
print()

# Group by medication_group for clean display
from collections import defaultdict

groups: dict[str, list] = defaultdict(list)
ungrouped = []
for ext in result.extractions:
    group = (ext.attributes or {}).get("medication_group")
    if group:
        groups[group].append(ext)
    else:
        ungrouped.append(ext)

print("Structured output (grouped by medication):")
print()
for med_name, items in groups.items():
    print(f"  ▸ {med_name}")
    for ext in items:
        # Grounding check
        grounded = "N/A"
        if ext.char_interval and ext.char_interval.start_pos is not None:
            s, e = ext.char_interval.start_pos, ext.char_interval.end_pos
            grounded = CLINICAL_NOTE[s:e]
        print(f"      {ext.extraction_class:<12} → {ext.extraction_text!r}  "
              f"[chars grounded: {grounded!r}]")
    print()

if ungrouped:
    print("  ▸ Other extractions:")
    for ext in ungrouped:
        print(f"      {ext.extraction_class:<12} → {ext.extraction_text!r}")

# ── What you gain ─────────────────────────────────────────────────────────────
print()
print(DIVIDER)
print("SUMMARY: What LangExtract gives you that VQA doesn't")
print(DIVIDER)
print("""
  1. CONSISTENT SCHEMA
     VQA  → freeform prose, changes every run
     LangExtract → always list[Extraction] with .extraction_class, .extraction_text, .attributes

  2. SOURCE GROUNDING
     VQA  → "Lisinopril 10mg daily" — where? can't tell
     LangExtract → char_interval=[123:133] → verified against source

  3. PROGRAMMATIC USE
     VQA  → you write regex to parse the prose answer
     LangExtract → result.extractions is a Python list, iterate it directly

  4. SCALE
     VQA  → ask 10,000 clinical notes, get 10,000 different formats
     LangExtract → same typed schema across all documents, ready for DataFrame/DB

  5. HALLUCINATION VISIBILITY
     VQA  → model invents a drug? Hard to catch without re-reading
     LangExtract → char_interval mismatch or MATCH_FUZZY flag alerts you
""")

# ── Save + visualize ──────────────────────────────────────────────────────────
out_dir = pathlib.Path(__file__).parent / "output"
out_dir.mkdir(parents=True, exist_ok=True)

lx.io.save_annotated_documents(
    [result],
    output_name="04_vqa_comparison.jsonl",
    output_dir=str(out_dir),
)

html = lx.visualize(str(out_dir / "04_vqa_comparison.jsonl"))
html_path = out_dir / "04_vqa_comparison.html"
with open(html_path, "w") as f:
    f.write(html.data if hasattr(html, "data") else html)

print(f"LangExtract results → {out_dir}/04_vqa_comparison.jsonl")
print(f"Visualization       → {html_path}  (open in browser)")
