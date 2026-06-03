import json
import os
from datetime import datetime

def format_summary(summary: dict, output_dir: str) -> str:
    """
    Takes raw agent output dict and formats it
    into a readable markdown discharge summary.
    Always marked as DRAFT at top and bottom.
    """
    patient_id = summary.get("patient_id", "unknown")
    s = summary.get("summary", {})
    flags = summary.get("flags_for_clinician_review", [])
    conflicts = summary.get("conflicts_detected", [])
    missing = summary.get("missing_sections", [])
    pending = summary.get("pending_results_list", [])
    meds = s.get("medications", {})

    lines = []

    # ── HEADER ──────────────────────────────────
    lines.append("="*60)
    lines.append("⚠️  DRAFT DISCHARGE SUMMARY — FOR CLINICIAN REVIEW ONLY")
    lines.append("    THIS IS NOT A FINALIZED CLINICAL DOCUMENT")
    lines.append("="*60)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Patient ID: {patient_id}")
    lines.append(f"Total Flags: {summary.get('total_flags', 0)}")
    lines.append(f"Total Agent Steps: {summary.get('total_steps', 0)}")
    lines.append("")

    # ── FLAGS AT TOP — most important ───────────
    if flags:
        lines.append("="*60)
        lines.append("🚨 FLAGS FOR CLINICIAN REVIEW")
        lines.append("="*60)
        for i, flag in enumerate(flags, 1):
            lines.append(f"{i}. [{flag.get('severity','?')}] {flag.get('field','?')}")
            lines.append(f"   → {flag.get('reason','?')}")
        lines.append("")

    # ── CONFLICTS ───────────────────────────────
    if conflicts:
        lines.append("="*60)
        lines.append("⚡ CONFLICTS DETECTED — DO NOT RESOLVE WITHOUT CLINICIAN")
        lines.append("="*60)
        for c in conflicts:
            if isinstance(c, dict):
                lines.append(f"• Field: {c.get('field', '?')}")
                lines.append(f"  Value 1: {c.get('value_1', c.get('details', '?'))}")
                lines.append(f"  Value 2: {c.get('value_2', '?')}")
            else:
                lines.append(f"• {c}")
        lines.append("")

    # ── DEMOGRAPHICS ────────────────────────────
    lines.append("─"*60)
    lines.append("PATIENT DEMOGRAPHICS")
    lines.append("─"*60)
    demo = s.get("demographics", "MISSING — not documented")
    lines.append(json.dumps(demo) if isinstance(demo, dict) else str(demo))
    lines.append("")

    # ── DATES ───────────────────────────────────
    lines.append("─"*60)
    lines.append("ADMISSION & DISCHARGE DATES")
    lines.append("─"*60)
    dates = s.get("dates", "MISSING — not documented")
    lines.append(json.dumps(dates) if isinstance(dates, dict) else str(dates))
    lines.append("")

    # ── DIAGNOSES ───────────────────────────────
    lines.append("─"*60)
    lines.append("PRINCIPAL & SECONDARY DIAGNOSES")
    lines.append("─"*60)
    diag = s.get("diagnoses", "MISSING — not documented")
    lines.append(json.dumps(diag) if isinstance(diag, dict) else str(diag))
    lines.append("")

    # ── HOSPITAL COURSE ─────────────────────────
    lines.append("─"*60)
    lines.append("HOSPITAL COURSE")
    lines.append("─"*60)
    course = s.get("hospital_course", "MISSING — not documented")
    lines.append(json.dumps(course) if isinstance(course, dict) else str(course))
    lines.append("")

    # ── PROCEDURES ──────────────────────────────
    lines.append("─"*60)
    lines.append("PROCEDURES PERFORMED")
    lines.append("─"*60)
    procs = s.get("procedures", "MISSING — not documented")
    lines.append(json.dumps(procs) if isinstance(procs, dict) else str(procs))
    lines.append("")

    # ── ALLERGIES ───────────────────────────────
    lines.append("─"*60)
    lines.append("ALLERGIES")
    lines.append("─"*60)
    allergy_data = s.get("allergies", "MISSING — not documented")
    # Convert dict to string if needed
    if isinstance(allergy_data, dict):
        allergy_text = json.dumps(allergy_data) if allergy_data else "MISSING — not documented"
    else:
        allergy_text = str(allergy_data)
    if "MISSING" in str(allergy_text):
        allergy_text += "\n⚠️  CLINICIAN MUST VERIFY BEFORE FINALIZING MEDICATIONS"
    lines.append(allergy_text)
    lines.append("")

    # ── MEDICATIONS ─────────────────────────────
    lines.append("─"*60)
    lines.append("MEDICATIONS")
    lines.append("─"*60)

    lines.append("ADMISSION MEDICATIONS:")
    admission = meds.get("admission", "MISSING")
    if isinstance(admission, list):
        for m in admission:
            lines.append(f"  • {m}")
    else:
        lines.append(f"  {admission}")
    lines.append("")

    lines.append("DISCHARGE MEDICATIONS:")
    discharge = meds.get("discharge", "MISSING")
    if isinstance(discharge, list):
        for m in discharge:
            lines.append(f"  • {m}")
    else:
        lines.append(f"  {discharge}")
    lines.append("")

    lines.append("MEDICATION CHANGES (Reconciliation):")
    recon = meds.get("reconciliation", "NOT RUN")
    if isinstance(recon, dict):
        added = recon.get("added", [])
        stopped = recon.get("stopped", [])
        continued = recon.get("continued", [])
        if added:
            lines.append(f"  ADDED: {', '.join(added)}")
        if stopped:
            lines.append(f"  STOPPED: {', '.join(stopped)}")
        if continued:
            lines.append(f"  CONTINUED: {', '.join(continued)}")
        if recon.get("reconciliation_required"):
            lines.append("  ⚠️  UNEXPLAINED CHANGES — FLAG FOR RECONCILIATION")
    else:
        lines.append(f"  {recon}")
    lines.append("")

    # ── PENDING RESULTS ─────────────────────────
    lines.append("─"*60)
    lines.append("PENDING RESULTS")
    lines.append("─"*60)
    pend = s.get("pending_results", "No pending results documented")
    lines.append(json.dumps(pend) if isinstance(pend, dict) else str(pend))
    if pending:
        for p in pending:
            lines.append(f"  ⏳ {p}")
    lines.append("")

    # ── FOLLOW UP ───────────────────────────────
    lines.append("─"*60)
    lines.append("FOLLOW-UP INSTRUCTIONS")
    lines.append("─"*60)
    followup = s.get("followup", "MISSING — not documented")
    lines.append(json.dumps(followup) if isinstance(followup, dict) else str(followup))
    lines.append("")

    # ── DISCHARGE CONDITION ─────────────────────
    lines.append("─"*60)
    lines.append("DISCHARGE CONDITION")
    lines.append("─"*60)
    condition = s.get("discharge_condition", "MISSING — not documented")
    lines.append(json.dumps(condition) if isinstance(condition, dict) else str(condition))
    lines.append("")

    # ── MISSING SECTIONS ────────────────────────
    if missing:
        lines.append("─"*60)
        lines.append("⚠️  MISSING SECTIONS — CLINICIAN MUST COMPLETE")
        lines.append("─"*60)
        for m in missing:
            lines.append(f"  • {m} — not found in source documents")
        lines.append("")

    # ── FOOTER ──────────────────────────────────
    lines.append("="*60)
    lines.append("⚠️  DRAFT — FOR CLINICIAN REVIEW ONLY")
    lines.append("    VERIFY ALL SECTIONS BEFORE FINALIZING")
    lines.append("="*60)

    # join and save
    output = "\n".join(lines)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{patient_id}_summary.md")
    with open(path, "w") as f:
        f.write(output)
    print(f"Formatted summary saved → {path}")

    return output