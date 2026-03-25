#!/usr/bin/env python3
"""
Nightly MemCollab distillation — run via cron at 2am.
Reads all trajectories from Airtable, runs contrastive distillation,
writes shared memories back. Every agent gets smarter tomorrow.

Cron: 0 2 * * * cd ~/aonxi-memcollab && python3 tools/distill_nightly.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from memcollab import distill, stats

if __name__ == "__main__":
    print("=== MEMCOLLAB NIGHTLY DISTILLATION ===")
    result = distill()
    print(f"Result: {result}")
    print()
    print("=== MEMORY STATS ===")
    s = stats()
    if s:
        for k, v in s.items():
            print(f"  {k}: {v}")
    else:
        print("  No Airtable config — stats unavailable")
