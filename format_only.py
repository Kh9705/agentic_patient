#!/usr/bin/env python3
"""
Quick formatter — takes existing JSON and makes markdown
No agent loop, no PDF extraction, just formatting
"""
import json
import sys
import os
from agent.output_formatter import format_summary

patient_id = sys.argv[1] if len(sys.argv) > 1 else "patient_1"
output_dir = f"output/{patient_id}"

# Load existing JSON
json_path = os.path.join(output_dir, f"{patient_id}_summary.json")

if not os.path.exists(json_path):
    print(f"ERROR: {json_path} not found")
    sys.exit(1)

print(f"Reading: {json_path}")
with open(json_path, "r") as f:
    summary = json.load(f)

print("Formatting to markdown...")
formatted = format_summary(summary, output_dir)

print("\n" + "="*60)
print("DISCHARGE SUMMARY")
print("="*60)
print(formatted)
print(f"\n✅ Saved to: {output_dir}/{patient_id}_summary.md")
