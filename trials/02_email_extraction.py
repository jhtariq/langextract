"""
Trial 02 — Email Thread Extraction
====================================
Parse a realistic email conversation and extract structured fields:
  sender, recipient, date, subject, key_action_item, sentiment, urgency

Key things this trial teaches:
  • `attributes` lets you attach rich metadata to each extraction span
  • Multiple ExampleData objects improve coverage across diverse patterns
  • extraction_class can be anything you define — it's your schema
  • The output is a Python list you can directly put into a DataFrame / DB

Run:
    python trials/02_email_extraction.py
"""

import pathlib
import dotenv
import langextract as lx

dotenv.load_dotenv()

# ── 1. Prompt ─────────────────────────────────────────────────────────────────
PROMPT = """\
Extract structured information from email messages. For each email, extract:
- sender: the From address or name
- recipient: the To address or name
- date: date/time of the email if mentioned
- subject: the email subject line if present
- action_item: any explicit task, request, or commitment made
- sentiment: overall tone (positive / neutral / negative / urgent)

Extract entities in the order they appear. Use exact text from the email.\
"""

# ── 2. Examples (two different email styles) ──────────────────────────────────
EXAMPLES = [
    lx.data.ExampleData(
        text="""\
From: alice@acme.com
To: bob@acme.com
Date: Mon, 10 Feb 2025 09:14:00
Subject: Q1 budget review

Hi Bob, please send me the updated budget spreadsheet by Friday EOD.
Thanks, Alice""",
        extractions=[
            lx.data.Extraction(
                extraction_class="sender",
                extraction_text="alice@acme.com",
                attributes={"name": "Alice"},
            ),
            lx.data.Extraction(
                extraction_class="recipient",
                extraction_text="bob@acme.com",
                attributes={"name": "Bob"},
            ),
            lx.data.Extraction(
                extraction_class="date",
                extraction_text="Mon, 10 Feb 2025 09:14:00",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="subject",
                extraction_text="Q1 budget review",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="action_item",
                extraction_text="please send me the updated budget spreadsheet by Friday EOD",
                attributes={"owner": "bob@acme.com", "deadline": "Friday EOD"},
            ),
            lx.data.Extraction(
                extraction_class="sentiment",
                extraction_text="Thanks, Alice",
                attributes={"tone": "positive"},
            ),
        ],
    ),
    lx.data.ExampleData(
        text="""\
From: ops-alerts@infra.io
To: oncall@infra.io
Subject: CRITICAL: Database latency spike

The primary database is showing 5x latency increase.
Immediate action required — escalate to DBA team now.""",
        extractions=[
            lx.data.Extraction(
                extraction_class="sender",
                extraction_text="ops-alerts@infra.io",
                attributes={"name": "Ops Alerts Bot"},
            ),
            lx.data.Extraction(
                extraction_class="recipient",
                extraction_text="oncall@infra.io",
                attributes={"name": "On-Call Engineer"},
            ),
            lx.data.Extraction(
                extraction_class="subject",
                extraction_text="CRITICAL: Database latency spike",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="action_item",
                extraction_text="escalate to DBA team now",
                attributes={"owner": "oncall@infra.io", "deadline": "immediate"},
            ),
            lx.data.Extraction(
                extraction_class="sentiment",
                extraction_text="Immediate action required — escalate to DBA team now.",
                attributes={"tone": "urgent"},
            ),
        ],
    ),
]

# ── 3. Realistic email thread to process ─────────────────────────────────────
EMAIL_THREAD = """\
From: priya.sharma@startup.io
To: team@startup.io
Date: Wed, 19 Feb 2025 08:30:00
Subject: Product launch checklist — action items

Hi team,

Following yesterday's sync, here are the outstanding items:

1. Dev team: complete the payment integration by Feb 24.
2. Marketing: publish the blog post draft for review by Feb 21.
3. Design: finalize the landing page hero image today.

Let me know if there are any blockers. We're on a tight deadline!

Best,
Priya

---

From: liam.oconnor@startup.io
To: priya.sharma@startup.io
Date: Wed, 19 Feb 2025 09:05:00
Subject: Re: Product launch checklist — action items

Hi Priya,

Payment integration is 80% done — we hit a Stripe webhook issue.
I'll need an extension until Feb 26. Can you approve that?

Also flagging: we have a staging outage right now, please loop in DevOps immediately.

Liam

---

From: devops@startup.io
To: team@startup.io
Date: Wed, 19 Feb 2025 09:20:00
Subject: URGENT: Staging environment restored

Staging is back online as of 09:18 UTC. Root cause was a misconfigured load balancer.
Post-mortem scheduled for Thu Feb 20 at 14:00 UTC. All leads must attend.
"""

# ── 4. Run extraction ─────────────────────────────────────────────────────────
print("=" * 65)
print("Processing email thread...")
print("=" * 65)

result = lx.extract(
    text_or_documents=EMAIL_THREAD,
    prompt_description=PROMPT,
    examples=EXAMPLES,
    model_id="gemini-2.5-flash",
    max_char_buffer=1500,   # emails fit in one chunk; bigger buffer = one LLM call
    max_workers=1,          # free tier: 5 RPM — serialize to avoid 429s
)

# ── 5. Display results grouped by type ────────────────────────────────────────
from collections import defaultdict

by_class = defaultdict(list)
for ext in result.extractions:
    by_class[ext.extraction_class].append(ext)

print(f"\nTotal extractions: {len(result.extractions)}\n")

DISPLAY_ORDER = ["sender", "recipient", "date", "subject", "action_item", "sentiment"]
for cls in DISPLAY_ORDER:
    items = by_class.get(cls, [])
    if not items:
        continue
    print(f"── {cls.upper()} ({len(items)}) " + "─" * (45 - len(cls)))
    for ext in items:
        print(f"  text : {ext.extraction_text!r}")
        if ext.attributes:
            for k, v in ext.attributes.items():
                if v:
                    print(f"  {k:<8}: {v}")
        print()

# ── 6. Show action items as a clean task list ─────────────────────────────────
action_items = by_class.get("action_item", [])
if action_items:
    print("=" * 65)
    print("ACTION ITEMS EXTRACTED:")
    print("=" * 65)
    for i, ext in enumerate(action_items, 1):
        owner    = ext.attributes.get("owner", "?") if ext.attributes else "?"
        deadline = ext.attributes.get("deadline", "?") if ext.attributes else "?"
        print(f"  {i}. [{owner}] by {deadline}")
        print(f"     → {ext.extraction_text}")
        print()

# ── 7. Save + visualize ───────────────────────────────────────────────────────
out_dir = pathlib.Path(__file__).parent / "output"
out_dir.mkdir(parents=True, exist_ok=True)

lx.io.save_annotated_documents(
    [result],
    output_name="02_email_extraction.jsonl",
    output_dir=str(out_dir),
)

html = lx.visualize(str(out_dir / "02_email_extraction.jsonl"))
html_path = out_dir / "02_email_extraction.html"
with open(html_path, "w") as f:
    f.write(html.data if hasattr(html, "data") else html)

print(f"Saved → {out_dir}/02_email_extraction.jsonl")
print(f"Viz   → {html_path}  (open in browser)")
