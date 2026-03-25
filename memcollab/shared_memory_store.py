"""
Shared Memory Store -- Airtable as the cross-agent memory brain.

Two tables:
  Trajectories     -- every agent interaction, outcome, and PKM trace
  Shared_Memory    -- distilled cross-agent patterns (MemCollab output)

The flow:
  1. Agent completes interaction -> log Trajectory to Airtable
  2. Outcome arrives (HOT reply, meeting booked, deal closed) -> update Trajectory
  3. Nightly distillation job reads all Trajectories -> runs contrastive distillation
  4. Distilled patterns written to Shared_Memory
  5. On next agent run -> retrieve relevant Shared_Memory -> inject into PKM context

This is the MemCollab insight made concrete:
  AROS's home care HOT replies + ARIA's VC HOT replies ->
  distilled pattern: "MOTIVE_INFERENCE + PURE_DATA = works across verticals"
  Outreach Agent retrieves this before generating any MOTIVE_INFERENCE message.
"""

import os
import json
import logging
import requests
from datetime import datetime, timezone
from typing import Optional
from .trajectory import Trajectory

logger = logging.getLogger("aonxi.memcollab.store")

AIRTABLE_API_KEY = os.getenv("MEMCOLLAB_AIRTABLE_API_KEY", "") or os.getenv("AIRTABLE_API_KEY", "")
AIRTABLE_BASE_ID = os.getenv("MEMCOLLAB_AIRTABLE_BASE_ID", "") or os.getenv("AIRTABLE_BASE_ID", "")
TRAJ_TABLE = "Trajectories"
MEM_TABLE  = "Shared_Memory"

def _headers() -> dict:
    return {"Authorization": f"Bearer {AIRTABLE_API_KEY}",
            "Content-Type": "application/json"}


# -- Write --

def log_trajectory(t: Trajectory) -> str:
    """Write a new trajectory to Airtable. Returns record ID."""
    if not AIRTABLE_API_KEY or not AIRTABLE_BASE_ID:
        logger.debug("No Airtable config -- skipping trajectory log")
        return ""
    try:
        r = requests.post(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{TRAJ_TABLE}",
            headers=_headers(),
            json={"fields": {
                "trajectory_id":      t.trajectory_id,
                "agent":              t.agent,
                "model_used":         t.model_used,
                "profile_hash":       t.profile_hash,
                "defense_mode":       t.defense_mode,
                "pkm_confidence":     round(t.pkm_confidence, 3),
                "awareness_score":    t.awareness_score,
                "bypass_strategy":    t.bypass_strategy,
                "channel":            t.channel,
                "message_word_count": t.message_word_count,
                "outcome":            t.outcome,
                "outcome_latency_hours": t.outcome_latency_hours,
                "vertical":           t.vertical,
                "geography":          t.geography,
                "icp_tier":           t.icp_tier,
                "router_cluster":     t.router_cluster,
                "timestamp":          t.timestamp,
            }},
            timeout=8,
        )
        r.raise_for_status()
        return r.json().get("id", "")
    except Exception as e:
        logger.warning("Trajectory log failed: %s", e)
        return ""


def update_trajectory_outcome(
    trajectory_id: str,
    outcome: str,
    reply_text: str = "",
    latency_hours: float = 0.0,
) -> bool:
    """Update outcome when reply arrives. Call from reply classifier."""
    if not AIRTABLE_API_KEY or not AIRTABLE_BASE_ID:
        return False
    try:
        # Find record by trajectory_id
        r = requests.get(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{TRAJ_TABLE}",
            headers=_headers(),
            params={"filterByFormula": f'{{trajectory_id}}="{trajectory_id}"',
                    "maxRecords": 1},
            timeout=8,
        )
        records = r.json().get("records", [])
        if not records:
            return False

        record_id = records[0]["id"]
        requests.patch(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{TRAJ_TABLE}/{record_id}",
            headers=_headers(),
            json={"fields": {
                "outcome": outcome,
                "reply_preview": reply_text[:200] if reply_text else "",
                "outcome_latency_hours": latency_hours,
            }},
            timeout=8,
        )
        return True
    except Exception as e:
        logger.warning("Outcome update failed: %s", e)
        return False


def write_shared_memory(memories: list) -> int:
    """Write distilled shared memories to Airtable. Returns count written."""
    if not AIRTABLE_API_KEY or not AIRTABLE_BASE_ID or not memories:
        return 0
    written = 0
    for mem in memories:
        try:
            requests.post(
                f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{MEM_TABLE}",
                headers=_headers(),
                json={"fields": {
                    "defense_mode":       mem["defense_mode"],
                    "vertical":           mem["vertical"],
                    "bypass_strategy":    mem["bypass_strategy"],
                    "preferred_channel":  mem["preferred_channel"],
                    "n_trajectories":     mem["n_trajectories"],
                    "n_agents":           mem["n_agents"],
                    "n_models":           mem["n_models"],
                    "avg_contrastive_loss": mem["avg_contrastive_loss"],
                    "memory_strength":    mem["memory_strength"],
                    "word_count_signal":  mem["word_count_signal"],
                    "source_agents":      json.dumps(mem["source_agents"]),
                    "source_models":      json.dumps(mem["source_models"]),
                    "distilled_at":       datetime.now(timezone.utc).isoformat(),
                }},
                timeout=8,
            )
            written += 1
        except Exception as e:
            logger.warning("Shared memory write failed: %s", e)
    return written


# -- Read --

def retrieve_shared_memory(
    defense_mode: str,
    vertical: str = "",
    min_strength: float = 0.3,
    limit: int = 5,
) -> list:
    """
    Retrieve relevant shared memories for a given defense mode + vertical.
    Called by agents BEFORE generating outreach -- injects learned patterns.
    """
    if not AIRTABLE_API_KEY or not AIRTABLE_BASE_ID:
        return []
    try:
        formula = f'AND({{defense_mode}}="{defense_mode}", {{memory_strength}}>={min_strength})'
        if vertical:
            formula = f'AND({{defense_mode}}="{defense_mode}", FIND("{vertical}", {{vertical}})>0, {{memory_strength}}>={min_strength})'

        r = requests.get(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{MEM_TABLE}",
            headers=_headers(),
            params={
                "filterByFormula": formula,
                "sort[0][field]": "memory_strength",
                "sort[0][direction]": "desc",
                "maxRecords": limit,
            },
            timeout=8,
        )
        records = r.json().get("records", [])
        return [rec["fields"] for rec in records]
    except Exception as e:
        logger.warning("Shared memory retrieval failed: %s", e)
        return []


def get_all_trajectories(
    outcome_filter: str = "",
    agent_filter: str = "",
    limit: int = 500,
) -> list:
    """Fetch trajectories from Airtable for distillation."""
    if not AIRTABLE_API_KEY or not AIRTABLE_BASE_ID:
        return []
    try:
        params = {"maxRecords": limit}
        filters = []
        if outcome_filter:
            filters.append(f'{{outcome}}="{outcome_filter}"')
        if agent_filter:
            filters.append(f'{{agent}}="{agent_filter}"')
        if filters:
            params["filterByFormula"] = f'AND({", ".join(filters)})'

        r = requests.get(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{TRAJ_TABLE}",
            headers=_headers(),
            params=params,
            timeout=15,
        )
        records = r.json().get("records", [])
        return [Trajectory.from_dict(rec["fields"]) for rec in records]
    except Exception as e:
        logger.warning("Trajectory fetch failed: %s", e)
        return []


def get_memory_stats() -> dict:
    """Stats on the shared memory system."""
    if not AIRTABLE_API_KEY or not AIRTABLE_BASE_ID:
        return {}
    try:
        t_r = requests.get(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{TRAJ_TABLE}",
            headers=_headers(),
            params={"maxRecords": 2000, "fields[]": ["agent", "outcome",
                    "defense_mode", "vertical"]},
            timeout=10,
        )
        m_r = requests.get(
            f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{MEM_TABLE}",
            headers=_headers(),
            params={"maxRecords": 500, "fields[]": ["defense_mode", "memory_strength",
                    "n_agents", "source_agents"]},
            timeout=10,
        )
        trajs = t_r.json().get("records", [])
        mems  = m_r.json().get("records", [])

        outcome_dist = {}
        agent_dist   = {}
        for rec in trajs:
            f = rec["fields"]
            o = f.get("outcome", "?")
            a = f.get("agent", "?")
            outcome_dist[o] = outcome_dist.get(o, 0) + 1
            agent_dist[a]   = agent_dist.get(a, 0) + 1

        cross_agent_mems = [
            m for m in mems
            if m["fields"].get("n_agents", 0) >= 2
        ]
        avg_strength = (
            sum(m["fields"].get("memory_strength", 0) for m in mems) / len(mems)
            if mems else 0
        )

        hot_rate = outcome_dist.get("HOT", 0) / max(len(trajs), 1) * 100

        return {
            "total_trajectories": len(trajs),
            "total_shared_memories": len(mems),
            "cross_agent_memories": len(cross_agent_mems),
            "outcome_distribution": outcome_dist,
            "agent_distribution": agent_dist,
            "avg_memory_strength": round(avg_strength, 3),
            "hot_rate_pct": round(hot_rate, 1),
            "v2_trigger": f"{len(trajs)}/500 trajectories -- "
                          f"{'RUN tools/distill_v2.py' if len(trajs) >= 500 else 'collecting...'}",
        }
    except Exception as e:
        return {"error": str(e)}
