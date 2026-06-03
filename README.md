# Agentic AI for Discharge Summaries

## Overview

An agentic AI system that reads patient PDFs and produces structured discharge summaries for clinician review. The system prioritizes clinical safety — it never fabricates facts, always flags missing data, and escalates safety concerns.

**Key principle:** The output is always a DRAFT for human review, never auto-finalized.

## What It Does

1. **Extracts text from PDFs** — Uses OCR (Tesseract) for typed text and vision AI (Groq) for handwritten/form pages
2. **Builds a searchable database** — Vector embeddings via ChromaDB for semantic search
3. **Runs an agent loop** — LLM decides what to extract next, with a hard step cap to prevent infinite loops
4. **Produces structured output** — Markdown discharge summary + JSON data + step trace

## Required Output Sections

- Patient demographics
- Admission & discharge dates
- Principal and secondary diagnoses
- Hospital course
- Procedures performed
- Allergies
- Medications (admission vs discharge with reconciliation)
- Follow-up instructions
- Pending results
- Discharge condition

## Safety Guarantees

✅ **No fabrication** — Missing data marked as MISSING, not guessed  
✅ **Conflict detection** — Contradictions flagged, not arbitrarily resolved  
✅ **Pending data handling** — Labs/results marked PENDING, not treated as final  
✅ **Drug interaction checking** — Medications checked for dangerous interactions  
✅ **Medication reconciliation** — Changes flagged for clinician review  
✅ **Full traceability** — Every agent decision logged with reasoning  
✅ **Hard step cap** — Prevents infinite loops (MAX_STEPS=20)  

## Installation

### Requirements
- Python 3.11+
- Groq API key (free tier available)
- Virtual environment

### Setup

```bash
# Clone and navigate
git clone <repo>
cd agentic_patient

# Create and activate venv
python -m venv agentic_patient
source agentic_patient/bin/activate  # Linux/Mac
# OR
agentic_patient\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Create .env file with your API key
echo "GROQ_API_KEY=your_key_here" > .env
```

## Running the System

```bash
# Process a single patient
python main.py patient_1

# Outputs generated in output/patient_1/:
# - patient_1_summary.md     (formatted discharge summary)
# - patient_1_summary.json   (raw structured data)
# - patient_1_trace.log      (step-by-step agent trace)
```

**Runtime:** ~10 minutes per patient (PDF extraction + agent loop)

## Project Structure

```
agentic_patient/
├── agent/
│   ├── agent_loop.py        # Main agent brain & decision making
│   ├── pdf_extractor.py     # PDF text extraction (OCR + vision)
│   ├── rag_extractor.py     # RAG-based semantic search & extraction
│   └── output_formatter.py  # Formats JSON to markdown
├── tools/
│   └── mock_tools.py        # Drug interactions, medication reconciliation
├── patients/                # Input PDFs go here
├── output/                  # Generated summaries
├── main.py                  # Entry point
├── format_only.py           # Quick formatter (JSON → markdown)
└── requirements.txt         # Dependencies
```

## Key Design Decisions

### 1. Real Agent Loop
- Agent doesn't follow a fixed pipeline
- Decides which section to extract based on current state
- Re-plans if data is missing or conflicting
- Logs every decision with reasoning

### 2. No Fabrication Guardrails
- RAG extraction uses JSON schema with mandatory "MISSING" values
- LLM prompted: "Never invent clinical facts"
- Missing sections explicitly marked and flagged
- Pending data clearly distinguished from confirmed data

### 3. Conflict Handling
- Agent runs conflict detection step
- Flags contradictions for clinician without resolving them
- Both conflicting values preserved in output

### 4. Tool Usage
- Drug interaction checker (mocked for this version)
- Medication reconciliation (compares admission vs discharge)
- Escalation system for safety concerns
- All with retry logic and failure handling

### 5. Observability
- Every step logged: reasoning → action → inputs → result → next_decision
- Step trace saved to readable log file
- JSON output preserves all extracted data + flags + conflicts

## Models Used

- **TEXT_MODEL:** `llama-3.1-8b-instant` (agent reasoning, extraction)
- **VISION_MODEL:** `meta-llama/llama-4-scout-17b-16e-instruct` (handwritten pages)
- **EMBEDDINGS:** `all-MiniLM-L6-v2` (local semantic search)

All via Groq API (free tier compatible).

## Example Output

### Discharge Summary Highlights

**FLAGS FOR CLINICIAN REVIEW:**
```
1. [HIGH] allergies
   → Allergy status not documented — must verify before discharge medications finalized
```

**CONFLICTS DETECTED:**
```
(None in this example, but would flag contradictions between notes)
```

**PENDING RESULTS:**
```
⏳ Urine culture and sensitivity report awaited
⏳ Abdomen X-ray report awaited
⏳ Lab values report awaited
```

**MEDICATIONS:**
```
ADMISSION: IV fluids, Inj PAN, Inj EMSET
DISCHARGE: TAB. RACIPER, TAB. EMESET, TAB. OFLOX TZ, ...

MEDICATION CHANGES (Reconciliation):
All admission meds stopped → changes flagged for review
```

## Known Limitations

1. **Patient demographics often missing** — PDFs may not have structured patient ID/name/age sections
2. **Date illegibility** — Handwritten dates frequently not readable, marked PENDING
3. **Medication reconciliation not fully automated** — Flags changes but doesn't have full drug database
4. **Single patient at a time** — System processes one patient per run
5. **No learning from clinician edits** — Part 2 (learning loop) not implemented
6. **Vector DB recreated each run** — No persistence between sessions

## What Would Be Next (With More Time)

1. **Part 2 - Learning Loop**
   - Simulated clinician reviewer
   - Track edits as feedback signal
   - Contextual bandit or preference fine-tuning to reduce edit burden
   - Measure improvement over iterations

2. **Better medication database**
   - Full drug interaction library
   - Automated dose validation
   - Better reconciliation logic

3. **Structured patient ID extraction**
   - Better handling of MRN, patient name, age from varied PDF formats
   - Form field detection

4. **Batch processing**
   - Process multiple patients in one run
   - Parallelization of PDF extraction

5. **UI for clinician review**
   - Web interface to view draft, flag concerns, provide edits
   - Track which flags clinicians resolve
   - Feedback loop for continuous improvement

## Testing

No automated tests included (time-boxed to ~10 hours).

To test manually:
```bash
# Run on patient_1
python main.py patient_1

# Check outputs
cat output/patient_1/patient_1_summary.md
cat output/patient_1/patient_1_trace.log
```

## Code Quality Notes

- Comprehensive docstrings explaining agent logic
- Step tracing for full observability
- Error handling with retries (MAX_RETRIES=3)
- Type hints where helpful
- Comments marking each segment of the agent loop

## Video Demo

See `VIDEO_DEMO_SCRIPT.md` for the exact narrative for a 3-5 minute demo showing:
- Agent reasoning and decisions
- Missing data handling
- Conflict detection
- Final discharge summary with flags

## Author Notes

This system demonstrates how to build AI for clinical settings:
- **Safety first:** Never auto-finalize, always draft for review
- **Transparency:** Full trace of all decisions
- **No guessing:** Mark unknowns clearly
- **Escalate safely:** Flag concerns, don't resolve them

The agent loop shows real agentic behavior: planning based on state, re-planning when things are missing, and knowing when to stop trying and escalate to human review.

---

**Status:** Part 1 (required) complete. Part 2 (learning loop) not attempted due to time constraints.


