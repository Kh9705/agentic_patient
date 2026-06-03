import random
import time

# ──────────────────────────────────────────────
# TOOL 1: Drug Interaction Checker
# ──────────────────────────────────────────────

KNOWN_INTERACTIONS = {
    ("warfarin", "ofloxacin"): "HIGH RISK: Ofloxacin increases warfarin effect — bleeding risk",
    ("warfarin", "metronidazole"): "HIGH RISK: Metronidazole increases warfarin toxicity",
    ("metformin", "contrast"): "MODERATE: Hold metformin before contrast procedures",
    ("ssri", "tramadol"): "HIGH RISK: Serotonin syndrome risk",
    ("ofloxacin", "antacid"): "MODERATE: Antacids reduce ofloxacin absorption — separate by 2hrs",
}

def check_drug_interactions(medications: list) -> dict:
    """
    Takes a list of medication names.
    Returns any known interactions found.
    Simulates occasional timeout to test agent robustness.
    """
    if random.random() < 0.10:
        return {"status": "error", "message": "Drug interaction service timed out"}

    time.sleep(0.5)

    found_interactions = []
    meds_lower = [m.lower().strip() for m in medications]

    for (drug_a, drug_b), warning in KNOWN_INTERACTIONS.items():
        if drug_a in meds_lower and drug_b in meds_lower:
            found_interactions.append({
                "drugs": [drug_a, drug_b],
                "warning": warning,
                "severity": warning.split(":")[0]
            })

    return {
        "status": "ok",
        "medications_checked": medications,
        "interactions_found": found_interactions,
        "interaction_count": len(found_interactions)
    }


# ──────────────────────────────────────────────
# TOOL 2: Escalation / Flag for Clinician Review
# ──────────────────────────────────────────────

ESCALATION_LOG = []

def escalate_for_review(reason: str, severity: str, field: str) -> dict:
    """
    Flags an issue for clinician review.
    severity: HIGH | MEDIUM | LOW
    """
    if not reason or not severity or not field:
        return {"status": "error", "message": "Missing required escalation fields"}

    entry = {
        "field": field,
        "severity": severity,
        "reason": reason,
        "status": "FLAGGED_FOR_CLINICIAN_REVIEW"
    }

    ESCALATION_LOG.append(entry)

    return {
        "status": "ok",
        "escalation_id": f"ESC-{len(ESCALATION_LOG):03d}",
        "message": f"Flagged '{field}' for clinician review",
        "entry": entry
    }


# ──────────────────────────────────────────────
# TOOL 3: Medication Reconciliation
# ──────────────────────────────────────────────

def reconcile_medications(admission_meds: list, discharge_meds: list) -> dict:
    """
    Compares admission vs discharge medications.
    Flags additions, removals, changes.
    """
    if random.random() < 0.05:
        return {"status": "error", "message": "Reconciliation service unavailable"}

    admission_set = {m.lower().strip() for m in admission_meds}
    discharge_set = {m.lower().strip() for m in discharge_meds}

    added = discharge_set - admission_set
    stopped = admission_set - discharge_set
    continued = admission_set & discharge_set

    changes = []

    for med in added:
        changes.append({
            "medication": med,
            "change": "ADDED",
            "flag": "No documented reason for addition — flag for reconciliation"
        })

    for med in stopped:
        changes.append({
            "medication": med,
            "change": "STOPPED",
            "flag": "No documented reason for stopping — flag for reconciliation"
        })

    return {
        "status": "ok",
        "added": list(added),
        "stopped": list(stopped),
        "continued": list(continued),
        "changes_requiring_review": changes,
        "reconciliation_required": len(changes) > 0
    }


# ──────────────────────────────────────────────
# TOOL REGISTRY
# ──────────────────────────────────────────────

AVAILABLE_TOOLS = {
    "check_drug_interactions": {
        "function": check_drug_interactions,
        "description": "Check for drug-drug interactions in a medication list",
        "input": "list of medication name strings"
    },
    "escalate_for_review": {
        "function": escalate_for_review,
        "description": "Flag a clinical concern for mandatory clinician review",
        "input": "reason (str), severity (HIGH/MEDIUM/LOW), field (str)"
    },
    "reconcile_medications": {
        "function": reconcile_medications,
        "description": "Compare admission vs discharge medications and flag changes",
        "input": "admission_meds (list), discharge_meds (list)"
    }
}

def call_tool(tool_name: str, **kwargs) -> dict:
    """
    Central tool dispatcher.
    Agent calls this with tool name + arguments.
    """
    if tool_name not in AVAILABLE_TOOLS:
        return {"status": "error", "message": f"Unknown tool: {tool_name}"}

    try:
        result = AVAILABLE_TOOLS[tool_name]["function"](**kwargs)
        return result
    except Exception as e:
        return {"status": "error", "message": f"Tool '{tool_name}' crashed: {str(e)}"}