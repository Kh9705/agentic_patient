import os
import sys
from agent.pdf_extractor import extract_pdf
from agent.agent_loop import run_agent
from agent.output_formatter import format_summary

def run_patient(patient_id: str):
    """
    Runs the full agent pipeline for one patient.
    1. Extract text from all PDFs
    2. Run agent loop
    3. Format and save discharge summary
    """
    patient_dir = f"patients/{patient_id}"
    output_dir = f"output/{patient_id}"

    print(f"\n{'#'*60}")
    print(f"PROCESSING PATIENT: {patient_id}")
    print(f"{'#'*60}")

    # ── STEP 1: FIND ALL PDFS ───────────────────
    if not os.path.exists(patient_dir):
        print(f"ERROR: Patient folder not found: {patient_dir}")
        return

    pdf_files = [
        f for f in os.listdir(patient_dir)
        if f.endswith(".pdf")
    ]

    if not pdf_files:
        print(f"ERROR: No PDFs found in {patient_dir}")
        return

    print(f"Found {len(pdf_files)} PDF(s): {pdf_files}")

    # ── STEP 2: EXTRACT TEXT FROM ALL PDFS ──────
    all_text = ""
    for pdf_file in pdf_files:
        pdf_path = os.path.join(patient_dir, pdf_file)
        print(f"\nExtracting: {pdf_file}")
        result = extract_pdf(pdf_path)

        if result["status"] == "ok":
            all_text += f"\n\n=== SOURCE: {pdf_file} ===\n"
            all_text += result["full_text"]
            print(f"  Pages: {result['total_pages']} "
                  f"(tesseract: {result['tesseract_pages']}, "
                  f"vision: {result['vision_pages']})")
        else:
            print(f"  ERROR extracting {pdf_file}: {result['message']}")

    if not all_text.strip():
        print("ERROR: Could not extract any text from PDFs")
        return

    print(f"\nTotal text extracted: {len(all_text)} characters")

    # ── STEP 3: RUN AGENT ───────────────────────
    print("\nStarting agent loop...")
    summary = run_agent(patient_id, all_text, output_dir)

    # ── STEP 4: FORMAT AND SAVE ─────────────────
    print("\nFormatting discharge summary...")
    formatted = format_summary(summary, output_dir)

    # print summary to terminal
    print("\n" + "="*60)
    print("FINAL DISCHARGE SUMMARY")
    print("="*60)
    print(formatted)

    print(f"\n✅ Done! Output saved to: {output_dir}/")
    print(f"   • {patient_id}_summary.md  — formatted discharge summary")
    print(f"   • {patient_id}_summary.json — raw structured data")
    print(f"   • {patient_id}_trace.log   — agent step trace")


if __name__ == "__main__":
    # default to patient_1 if no argument given
    patient_id = sys.argv[1] if len(sys.argv) > 1 else "patient_1"
    run_patient(patient_id)