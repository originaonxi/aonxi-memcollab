"""
Aonxi MemCollab -- main interface.

Two functions agents use:

1. record(trajectory) -- log a completed interaction
   Call after every agent send + outcome

2. recall(defense_mode, vertical) -- retrieve shared memory before generating
   Call before PKM-calibrated message generation
   Returns: what worked across all agents for this defense mode + vertical

The compound effect:
  AROS logs 100 HOT replies for MOTIVE_INFERENCE in home_care
  ARIA logs 20 HOT replies for MOTIVE_INFERENCE with VCs
  Outreach Agent runs a new MOTIVE_INFERENCE prospect in edtech
  -> recall() returns: "PURE_DATA bypass, 80 words, open with number"
  -> Outreach Agent knows this before writing a single word
  -> No cold start. Collective intelligence from day one.
"""

import logging
from typing import Optional
from .trajectory import Trajectory, Outcome
from .shared_memory_store import (
    log_trajectory, update_trajectory_outcome,
    retrieve_shared_memory, get_memory_stats,
)
from .contrastive_memory import distill_shared_memory
from .shared_memory_store import get_all_trajectories, write_shared_memory

logger = logging.getLogger("aonxi.memcollab")


def record(trajectory: Trajectory) -> str:
    """
    Log a trajectory. Call after every agent interaction.
    Returns trajectory_id for later outcome update.
    """
    tid = log_trajectory(trajectory)
    if tid:
        logger.debug("Trajectory logged: %s (%s -> %s)",
                     trajectory.trajectory_id, trajectory.agent, trajectory.outcome)
    return tid


def update_outcome(
    trajectory_id: str,
    outcome: str,
    reply_text: str = "",
    latency_hours: float = 0.0,
) -> bool:
    """
    Update trajectory when reply arrives.
    Call from reply classifier (AROS runner.py, ARIA reply_processor.py).
    """
    return update_trajectory_outcome(trajectory_id, outcome, reply_text, latency_hours)


def recall(
    defense_mode: str,
    vertical: str = "",
    min_strength: float = 0.3,
) -> dict:
    """
    Retrieve shared memory for a given context.
    Returns the strongest distilled pattern, or empty dict if none found.

    Usage in any agent before generating outreach:
        memory = memcollab.recall(defense_mode="MOTIVE_INFERENCE", vertical="vc")
        if memory:
            # Inject into system prompt: f"Cross-agent memory: {memory['bypass_strategy']}
            #   worked {memory['n_trajectories']}x with {memory['memory_strength']:.0%} strength"
    """
    memories = retrieve_shared_memory(defense_mode, vertical, min_strength)
    if not memories:
        # Try without vertical filter
        memories = retrieve_shared_memory(defense_mode, "", min_strength)
    if not memories:
        return {}
    return memories[0]  # strongest memory first


def recall_all(
    defense_mode: str,
    vertical: str = "",
    min_strength: float = 0.2,
    limit: int = 3,
) -> list:
    """Retrieve top-N memories for richer context injection."""
    return retrieve_shared_memory(defense_mode, vertical, min_strength, limit)


def distill(batch_size: int = 500) -> dict:
    """
    Run nightly distillation: read trajectories -> contrastive distillation
    -> write shared memories.

    Schedule: run nightly after all agents have completed their daily runs.
    cron: 0 2 * * * python3 -c "from memcollab import distill; distill()"
    """
    logger.info("Starting MemCollab distillation run...")

    trajs = get_all_trajectories(limit=batch_size)
    if len(trajs) < 10:
        return {"status": "insufficient_data",
                "trajectories": len(trajs),
                "required": 10}

    memories = distill_shared_memory(trajs)
    written = write_shared_memory(memories) if memories else 0

    logger.info("Distillation complete: %d trajectories -> %d shared memories",
                len(trajs), written)

    return {
        "status": "complete",
        "trajectories_processed": len(trajs),
        "memories_distilled": len(memories),
        "memories_written": written,
        "top_memories": memories[:3] if memories else [],
    }


def stats() -> dict:
    """Current state of the shared memory system."""
    return get_memory_stats()


def build_memory_injection(defense_mode: str, vertical: str = "") -> str:
    """
    Build a memory injection string for agent system prompts.
    Adds cross-agent learned patterns to PKM context.

    Usage:
        system_prompt = base_prompt + memcollab.build_memory_injection(
            defense_mode=pkm_result["defense_mode"],
            vertical="home_care"
        )
    """
    memory = recall(defense_mode, vertical)
    if not memory:
        return ""

    strength_pct = int(memory.get("memory_strength", 0) * 100)
    n_traj = memory.get("n_trajectories", 0)
    n_agents = memory.get("n_agents", 0)
    bypass = memory.get("bypass_strategy", "")
    channel = memory.get("preferred_channel", "")
    word_count = int(memory.get("word_count_signal", 0))
    agents = memory.get("source_agents", [])

    if not bypass:
        return ""

    return (
        f"\n\nCROSS-AGENT MEMORY ({strength_pct}% confidence, "
        f"{n_traj} trajectories, {n_agents} agents -- {', '.join(agents)}):\n"
        f"For {defense_mode} prospects in {vertical or 'general'} vertical:\n"
        f"- Bypass strategy that worked: {bypass}\n"
        f"- Preferred channel: {channel}\n"
        f"- Effective message length: ~{word_count} words\n"
        f"Apply these patterns. They are learned from real outcomes, not assumptions.\n"
    )
