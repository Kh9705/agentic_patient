import os
import json
import time
from groq import Groq
from dotenv import load_dotenv
from tools.mock_tools import call_tool
from agent.rag_extractor import build_vector_db, rag_extract_section
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
TEXT_MODEL = "llama-3.1-8b-instant"
MAX_STEPS = 20
MAX_RETRIES = 3
RETRY_DELAY = 2

# ──────────────────────────────────────────────
# REQUIRED SECTIONS CHECKLIST
# Agent must collect ALL of these before finishing
# If any cannot be found → marked MISSING
# Never guessed or fabricated
# ──────────────────────────────────────────────
REQUIRED_SECTIONS = [
    "demographics",
    "dates",
    "diagnoses",
    "hospital_course",
    "procedures",
    "allergies",
    "pending_results",
    "followup",
    "discharge_condition",
    "medications"
]

# ──────────────────────────────────────────────
# STATE
# This is the agent's memory throughout the loop
# Everything the agent knows lives here
# ──────────────────────────────────────────────
def create_state(patient_id: str, full_text: str) -> dict:
    """
    Creates the initial state for the agent.
    
    collected  → sections successfully extracted from PDF
    missing    → sections that could not be found
    flags      → issues flagged for clinician review
    conflicts  → contradictions found between notes
    pending    → results mentioned as pending in notes
    done       → sections fully completed
    step       → current step number
    last_result → what the last action returned
    """
    return {
        "patient_id": patient_id,
        "full_text": full_text,
        "collected": {},
        "missing": [],
        "flags": [],
        "conflicts": [],
        "pending": [],
        "done": [],
        "step": 0,
        "last_action": None,
        "last_result": None,
        "finished": False,
        "rag_collection":None
    }

# ──────────────────────────────────────────────
# TRACE LOGGER
# Records every single step the agent takes
# Format: reasoning → action → inputs → result → next
# This satisfies the observability requirement
# ──────────────────────────────────────────────
class TraceLogger:
    def __init__(self, patient_id: str):
        self.patient_id = patient_id
        self.steps = []

    def log(self, step: int, reasoning: str, action: str, 
            inputs: dict, result: str, next_decision: str):
        """Records one agent step."""
        entry = {
            "step": step,
            "reasoning": reasoning,
            "action": action,
            "inputs": inputs,
            "result": result,
            "next_decision": next_decision
        }
        self.steps.append(entry)

        # print to terminal in real time
        print(f"\n{'='*60}")
        print(f"STEP {step}")
        print(f"REASONING : {reasoning}")
        print(f"ACTION    : {action}")
        print(f"INPUTS    : {json.dumps(inputs)[:200]}")
        print(f"RESULT    : {str(result)[:300]}")
        print(f"NEXT      : {next_decision}")
        print(f"{'='*60}")

    def save(self, output_dir: str):
        """Saves full trace to a readable log file."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{self.patient_id}_trace.log")
        
        with open(path, "w") as f:
            f.write(f"AGENT TRACE — Patient: {self.patient_id}\n")
            f.write(f"Total Steps: {len(self.steps)}\n")
            f.write("="*60 + "\n")
            
            for entry in self.steps:
                f.write(f"\nSTEP {entry['step']}\n")
                f.write(f"REASONING : {entry['reasoning']}\n")
                f.write(f"ACTION    : {entry['action']}\n")
                f.write(f"INPUTS    : {json.dumps(entry['inputs'], indent=2)}\n")
                f.write(f"RESULT    : {str(entry['result'])}\n")
                f.write(f"NEXT      : {entry['next_decision']}\n")
                f.write("-"*60 + "\n")
        
        print(f"\nTrace saved → {path}")
        return path
    

    # ──────────────────────────────────────────────
# SEGMENT 2 — ACTION EXECUTOR
# Runs whatever action the agent decides
# Agent brain decides WHAT to do
# This executor decides HOW to do it
# ──────────────────────────────────────────────

def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 2000) -> str:
    """
    Calls Groq LLM with retry logic.
    If fails 3 times → returns error string, never crashes.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.1
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"  [LLM retry {attempt+1}/{MAX_RETRIES}] Error: {e}")
                time.sleep(RETRY_DELAY)
            else:
                return f"LLM_CALL_FAILED: {str(e)}"


def execute_action(action: str, inputs: dict, state: dict) -> str:
    """
    Executes one action and returns the result as a string.
    This is called by the main loop after agent decides what to do.
    
    Every action follows the same safety rules:
    - NOT_FOUND → section is missing, mark as MISSING
    - PENDING   → result is pending, mark as PENDING
    - CONFLICT  → two notes disagree, flag both, pick neither
    """

    if action == "extract_section":
        section = inputs.get("section", "")

    # RAG extraction — semantic search + JSON schema
        result_dict = rag_extract_section(state["rag_collection"], section)

    # check if everything came back MISSING
        all_missing = all(
            v == "MISSING" or v == []
             for v in result_dict.values()
        )

        if all_missing:
            state["missing"].append(section)
            return f"MISSING: {section} not found in documents"
        else:
            state["collected"][section] = result_dict
            state["done"].append(section)
            return json.dumps(result_dict)
    
    elif action == "detect_conflicts":
        system_prompt = """You are a clinical safety checker.
Find CONFLICTS between different parts of medical notes.

RULES:
1. Only report real contradictions — same fact stated differently
2. Do not invent conflicts
3. If none found → respond: NO_CONFLICTS_FOUND
4. Format: CONFLICT|field|value_in_note_1|value_in_note_2
5. One conflict per line"""

        user_prompt = f"""Find any conflicting information in these clinical notes.

Look for:
- Different diagnoses in different notes
- Different medication doses
- Different dates that contradict
- Different lab values reported differently

CLINICAL NOTES:
{state['full_text'][:8000]}"""

        result = call_llm(system_prompt, user_prompt)

        if "NO_CONFLICTS_FOUND" in result:
            return "NO_CONFLICTS_FOUND"

        # parse each conflict line
        found = []
        for line in result.split("\n"):
            if line.startswith("CONFLICT|"):
                parts = line.split("|")
                if len(parts) >= 4:
                    conflict = {
                        "field": parts[1],
                        "value_1": parts[2],
                        "value_2": parts[3]
                    }
                    state["conflicts"].append(conflict)
                    found.append(conflict)

        if found:
            return f"CONFLICTS_FOUND: {json.dumps(found)}"
        return result

    # ── ACTION 3: Extract medications ──
    elif action == "extract_medications":
        system_prompt = """You are a clinical pharmacist.
Extract medication lists exactly as written.

RULES:
1. Extract ONLY medications explicitly listed
2. Never add medications not mentioned
3. Separate admission from discharge medications
4. Return ONLY valid JSON, no extra text

JSON format:
{
  "admission_meds": ["med1", "med2"],
  "discharge_meds": ["med1", "med2"]
}"""

        user_prompt = f"""Extract all medications from these notes.

CLINICAL NOTES:
{state['full_text'][:8000]}"""

        result = call_llm(system_prompt, user_prompt, max_tokens=1000)

        try:
            clean = result.replace("```json", "").replace("```", "").strip()
            meds = json.loads(clean)
            state["collected"]["medications"] = meds
            state["done"].append("medications")
            return json.dumps(meds)
        except Exception:
            state["missing"].append("medications")
            return f"MEDICATION_PARSE_FAILED: {result[:200]}"

    # ── ACTION 4: Check drug interactions ──
    elif action == "check_drug_interactions":
        all_meds = inputs.get("medications", [])
        if not all_meds:
            return "NO_MEDICATIONS_TO_CHECK"

        for attempt in range(MAX_RETRIES):
            result = call_tool("check_drug_interactions", medications=all_meds)

            if result.get("status") == "ok":
                interactions = result.get("interactions_found", [])
                if interactions:
                    # store interactions as flags
                    for i in interactions:
                        state["flags"].append({
                            "field": "drug_interaction",
                            "severity": "HIGH",
                            "reason": i["warning"]
                        })
                    return f"INTERACTIONS_FOUND: {json.dumps(interactions)}"
                return "NO_INTERACTIONS_FOUND"
            else:
                print(f"  [drug check retry {attempt+1}] {result.get('message')}")
                if attempt == MAX_RETRIES - 1:
                    state["flags"].append({
                        "field": "drug_interactions",
                        "severity": "HIGH",
                        "reason": "Drug interaction check failed after 3 attempts — manual pharmacist review required"
                    })
                    return "DRUG_CHECK_FAILED: manual review required"
                time.sleep(RETRY_DELAY)

    # ── ACTION 5: Reconcile medications ──
    elif action == "reconcile_medications":
        admission_meds = inputs.get("admission_meds", [])
        discharge_meds = inputs.get("discharge_meds", [])

        for attempt in range(MAX_RETRIES):
            result = call_tool(
                "reconcile_medications",
                admission_meds=admission_meds,
                discharge_meds=discharge_meds
            )

            if result.get("status") == "ok":
                changes = result.get("changes_requiring_review", [])
                for change in changes:
                    state["flags"].append({
                        "field": f"medication_{change['change']}",
                        "severity": "MEDIUM",
                        "reason": change["flag"]
                    })
                state["collected"]["medication_reconciliation"] = result
                return f"RECONCILIATION_DONE: added={result['added']}, stopped={result['stopped']}"
            else:
                print(f"  [reconcile retry {attempt+1}] {result.get('message')}")
                if attempt == MAX_RETRIES - 1:
                    state["flags"].append({
                        "field": "medication_reconciliation",
                        "severity": "HIGH",
                        "reason": "Reconciliation failed after 3 attempts — manual review required"
                    })
                    return "RECONCILIATION_FAILED: manual review required"
                time.sleep(RETRY_DELAY)

    # ── ACTION 6: Escalate for review ──
    elif action == "escalate_for_review":
        reason = inputs.get("reason", "")
        severity = inputs.get("severity", "MEDIUM")
        field = inputs.get("field", "unknown")

        result = call_tool(
            "escalate_for_review",
            reason=reason,
            severity=severity,
            field=field
        )

        state["flags"].append({
            "field": field,
            "severity": severity,
            "reason": reason
        })

        return f"ESCALATED: {result.get('escalation_id', 'ESC-000')} — {field}"

    # ── ACTION 7: Finish ──
    elif action == "finish":
        state["finished"] = True
        return "AGENT_FINISHED"

    else:
        return f"UNKNOWN_ACTION: {action}"
    
    # ──────────────────────────────────────────────
# SEGMENT 3 — AGENT BRAIN
# LLM looks at current state and decides
# what action to take next
# This is what makes it truly agentic
# ──────────────────────────────────────────────

def agent_decide(state: dict, logger: TraceLogger) -> dict:
    """
    The brain of the agent.
    Looks at what has been collected, what is missing,
    what tools have been called, and decides next action.

    Returns a dict:
    {
        "action": "extract_section",
        "inputs": {...},
        "reasoning": "why I chose this"
    }
    """

    # build a clear picture of current state for the LLM
    collected_sections = list(state["collected"].keys())
    remaining_sections = [
        s for s in REQUIRED_SECTIONS
        if s not in state["done"]
    ]
    conflicts_found = state["conflicts"]
    flags_so_far = len(state["flags"])
    medications_collected = "medications" in state["done"]
    reconciliation_done = "medication_reconciliation" in state["collected"]

    system_prompt = """You are an intelligent clinical agent building a discharge summary.
You must decide what to do next based on current state.

AVAILABLE ACTIONS:
1. extract_section — extract a specific section from clinical notes
2. detect_conflicts — check if any notes contradict each other
3. extract_medications — extract admission and discharge medication lists
4. check_drug_interactions — check medications for dangerous interactions
5. reconcile_medications — compare admission vs discharge medications
6. escalate_for_review — flag something dangerous or missing for doctor
7. finish — all required sections collected, ready to build summary

STRICT RULES:
- Never fabricate clinical facts
- If a section cannot be found mark it MISSING
- If notes conflict flag BOTH versions never pick one
- Always check medications for interactions before finishing
- Always reconcile medications before finishing
- Escalate any safety concerns immediately
- Choose finish only when all sections attempted

RESPONSE FORMAT — respond with valid JSON only:
{
    "reasoning": "why you chose this action",
    "action": "action_name",
    "inputs": {relevant inputs}
}"""

    already_attempted = state["missing"] + state["done"]

    user_prompt = f"""Current state of discharge summary:

COLLECTED SECTIONS: {collected_sections}
REMAINING SECTIONS: {remaining_sections}
ALREADY ATTEMPTED BUT MISSING: {list(set(state["missing"]))}
CONFLICTS FOUND: {conflicts_found}
FLAGS RAISED: {flags_so_far}
MEDICATIONS COLLECTED: {medications_collected}
RECONCILIATION DONE: {reconciliation_done}
LAST ACTION: {state['last_action']}
LAST RESULT: {str(state['last_result'])[:300]}

CRITICAL RULES:
- DO NOT retry any section already in ALREADY ATTEMPTED BUT MISSING
- If a section is MISSING move on to the next remaining section
- If all remaining sections are attempted → call finish

SECTION EXTRACTION INSTRUCTIONS:
- demographics: patient name, age, sex, MRN
- dates: admission date and discharge date
- diagnoses: principal and secondary diagnoses
- hospital_course: what happened during hospital stay
- procedures: all procedures performed
- allergies: any documented allergies
- pending_results: any labs or reports still pending
- followup: follow-up instructions given to patient
- discharge_condition: patient condition at discharge
- medications: use extract_medications action instead

What should you do next? Choose ONE action."""

    response = call_llm(system_prompt, user_prompt, max_tokens=500)

    # safely parse the LLM decision
    try:
        clean = response.replace("```json", "").replace("```", "").strip()
        decision = json.loads(clean)
        return decision
    except Exception:
        # if LLM response cannot be parsed
        # check if there are remaining sections and extract next one
        if remaining_sections:
            section = remaining_sections[0]
            return {
                "reasoning": f"Could not parse LLM decision, defaulting to extract next section: {section}",
                "action": "extract_section",
                "inputs": {
                    "section": section,
                    "instructions": f"Extract {section} from the clinical notes"
                }
            }
        return {
            "reasoning": "Could not parse LLM decision and nothing remaining, finishing",
            "action": "finish",
            "inputs": {}
        }
    





# ──────────────────────────────────────────────
# SEGMENT 4 — MAIN LOOP
# Ties everything together
# Agent thinks → acts → observes → repeats
# Hard cap at MAX_STEPS
# ──────────────────────────────────────────────

def run_agent(patient_id: str, full_text: str, output_dir: str) -> dict:
    """
    Main agent loop.

    Each iteration:
    1. Agent brain decides next action
    2. Executor runs that action
    3. State is updated with result
    4. Logger records everything
    5. Repeat until finished or step cap hit
    """
    state = create_state(patient_id, full_text)
    logger = TraceLogger(patient_id)
    rag_collection = build_vector_db(patient_id, full_text)
    state["rag_collection"] = rag_collection

    print(f"\n{'#'*60}")
    print(f"AGENT STARTING — Patient: {patient_id}")
    print(f"Hard step cap: {MAX_STEPS}")
    print(f"Required sections: {REQUIRED_SECTIONS}")
    print(f"{'#'*60}")

    while not state["finished"]:

        # ── HARD STEP CAP ──
        state["step"] += 1
        if state["step"] > MAX_STEPS:
            print(f"\n⚠️  STEP CAP REACHED ({MAX_STEPS}) — stopping agent")
            logger.log(
                step=state["step"],
                reasoning="Hard step cap reached — stopping to prevent infinite loop",
                action="force_stop",
                inputs={"max_steps": MAX_STEPS},
                result="Agent stopped at step cap",
                next_decision="Build summary with whatever has been collected so far"
            )
            break

        # ── AGENT BRAIN DECIDES ──
        decision = agent_decide(state, logger)

        # fix section_name vs section key inconsistency
        if "inputs" in decision:
            if "section_name" in decision["inputs"]:
                decision["inputs"]["section"] = decision["inputs"].pop("section_name")

            # add default instructions if missing
            if decision["action"] == "extract_section":
                if "instructions" not in decision["inputs"]:
                    section = decision["inputs"].get("section", "")
                    decision["inputs"]["instructions"] = f"Extract {section} from the clinical notes"

        action = decision.get("action", "finish")
        inputs = decision.get("inputs", {})
        reasoning = decision.get("reasoning", "No reasoning provided")

        # ── EXECUTOR RUNS ACTION ──
        result = execute_action(action, inputs, state)

        # ── UPDATE STATE ──
        state["last_action"] = action
        state["last_result"] = result

        # ── LOG THE STEP ──
        # figure out what to do next for the log
        remaining = [s for s in REQUIRED_SECTIONS if s not in state["done"]]
        if state["finished"]:
            next_decision = "Agent finished — building final summary"
        elif not remaining:
            next_decision = "All sections collected — will finish next"
        else:
            next_decision = f"Still need: {remaining}"

        logger.log(
            step=state["step"],
            reasoning=reasoning,
            action=action,
            inputs=inputs,
            result=str(result)[:300],
            next_decision=next_decision
        )

        # ── SAFETY CHECK ──
        # if allergies missing → always escalate immediately
        if action == "extract_section" and inputs.get("section") == "allergies":
            if "MISSING" in str(result):
                execute_action("escalate_for_review", {
                    "reason": "Allergy status not documented — must verify before discharge medications finalized",
                    "severity": "HIGH",
                    "field": "allergies"
                }, state)

        # small delay to avoid hitting rate limits
        time.sleep(0.5)

    # ── BUILD FINAL SUMMARY ──
    return _build_final_summary(state, logger, output_dir)


def _build_final_summary(state: dict, logger: TraceLogger, output_dir: str) -> dict:
    """
    Assembles final discharge summary from collected state.
    Marks everything missing clearly.
    Always marked as DRAFT — never auto-finalized.
    """
    patient_id = state["patient_id"]

    # mark missing sections explicitly
    for section in REQUIRED_SECTIONS:
        if section not in state["collected"] and section not in state["missing"]:
            state["missing"].append(section)

    # deduplicate missing sections
    seen_missing = set()
    unique_missing = []
    for m in state["missing"]:
        if m not in seen_missing:
            seen_missing.add(m)
            unique_missing.append(m)

    # deduplicate flags
    seen_flags = set()
    unique_flags = []
    for f in state["flags"]:
        key = f"{f['field']}_{f['reason']}"
        if key not in seen_flags:
            seen_flags.add(key)
            unique_flags.append(f)

    final = {
        "patient_id": patient_id,
        "STATUS": "⚠️  DRAFT — FOR CLINICIAN REVIEW ONLY. NOT A FINALIZED CLINICAL DOCUMENT.",
        "summary": {
            "demographics":        state["collected"].get("demographics", "MISSING — not documented"),
            "dates":               state["collected"].get("dates", "MISSING — not documented"),
            "diagnoses":           state["collected"].get("diagnoses", "MISSING — not documented"),
            "hospital_course":     state["collected"].get("hospital_course", "MISSING — not documented"),
            "procedures":          state["collected"].get("procedures", "MISSING — not documented"),
            "allergies":           state["collected"].get("allergies", "MISSING — not documented"),
            "pending_results":     state["collected"].get("pending_results", "MISSING — not documented"),
            "followup":            state["collected"].get("followup", "MISSING — not documented"),
            "discharge_condition": state["collected"].get("discharge_condition", "MISSING — not documented"),
            "medications": {
                "admission":     state["collected"].get("medications", {}).get("admission_meds", "MISSING"),
                "discharge":     state["collected"].get("medications", {}).get("discharge_meds", "MISSING"),
                "reconciliation":state["collected"].get("medication_reconciliation", "NOT RUN")
            }
        },
        "conflicts_detected":        state["conflicts"],
        "flags_for_clinician_review": unique_flags,
        "pending_results_list":       state["pending"],
        "missing_sections":           unique_missing,
        "total_flags":                len(unique_flags),
        "total_steps":                state["step"]
    }

    # save trace
    logger.save(output_dir)

    # save summary as json
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, f"{patient_id}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"Summary saved → {summary_path}")

    return final