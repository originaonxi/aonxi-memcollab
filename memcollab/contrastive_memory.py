"""
Contrastive Trajectory Distillation for Aonxi MemCollab.

Based on MemCollab (arxiv 2603.23234):
  Loss = max(sim(correct_A, correct_B)) - max(sim(correct, incorrect))

  Step 1: Embed trajectories using to_embedding_text()
  Step 2: Cluster correct trajectories by cosine similarity
  Step 3: Identify cross-agent pairs (AROS correct + ARIA correct on same vertical)
  Step 4: Extract shared patterns (high sim between correct pairs)
  Step 5: Filter model artifacts (low sim between correct and incorrect)
  Step 6: Store distilled memories in Airtable Shared_Memory table

Applied to Aonxi:
  When AROS gets a HOT reply with MOTIVE_INFERENCE + PURE_DATA bypass,
  and ARIA also gets a HOT reply with MOTIVE_INFERENCE + PURE_DATA bypass,
  the contrastive distillation extracts: "MOTIVE_INFERENCE -> PURE_DATA = works"
  as a task-invariant memory that both agents (and Outreach Agent) can use.

  When AROS uses OVERLOAD_AVOIDANCE + 60-word cap and gets NOT_NOW,
  but a different message on same prospect type gets HOT,
  the contrastive loss identifies what differed -- and stores that too.

v1 (now): embedding-free version using structured feature comparison.
          Cosine similarity computed on feature vectors, not dense embeddings.
          No API calls, no ML training required. Runs on Airtable data.

v2 (500+ trajectories): Full MemCollab pipeline with dense embeddings.
          text-embedding-3-small -> cosine similarity graph -> cluster -> distill.
"""

import json
import math
import logging
import os
import random
import requests
from collections import defaultdict
from typing import Optional
from .trajectory import Trajectory, Outcome

logger = logging.getLogger("aonxi.memcollab.contrastive")

# -- Feature space for v1 similarity (no embeddings needed) --
# Each trajectory is encoded as a sparse feature vector
# Similarity = dot product / (norm_A * norm_B)

DEFENSE_MODES = [
    "MOTIVE_INFERENCE", "TACTIC_RECOGNITION", "OVERLOAD_AVOIDANCE",
    "SOCIAL_PROOF_SKEPTICISM", "AUTHORITY_DEFERENCE", "LOSS_AVERSION",
    "IDENTITY_THREAT", "TIMING_SKEPTICISM", "COMPLEXITY_FEAR", "PRICE_ANCHORING",
]

BYPASS_STRATEGIES = [
    "PURE_DATA", "ULTRA_SHORT", "AMPLIFICATION", "CREDIBILITY_FIRST",
    "TRIGGER_EVENT", "PEER_REFERENCE", "COST_OF_INACTION",
    "SPECIFICITY", "AUTONOMY_PRESERVE",
]

CHANNELS = ["whatsapp", "email", "linkedin", "sms"]
VERTICALS = ["home_care", "vc", "franchise", "saas", "cleaning", "healthcare",
             "fintech", "edtech", "manufacturing", "retail"]


def trajectory_to_feature_vector(t: Trajectory) -> list:
    """
    Convert trajectory to a sparse feature vector for v1 similarity.
    Dimensions:
      10: defense mode one-hot
      9:  bypass strategy one-hot
      4:  channel one-hot
      10: vertical one-hot
      5:  continuous features (awareness, confidence, word_count, latency, is_correct)
    Total: 38 dimensions
    """
    vec = []

    # Defense mode (10-dim one-hot)
    for mode in DEFENSE_MODES:
        vec.append(1.0 if t.defense_mode == mode else 0.0)

    # Bypass strategy (9-dim one-hot)
    for strat in BYPASS_STRATEGIES:
        vec.append(1.0 if strat.lower() in t.bypass_strategy.lower() else 0.0)

    # Channel (4-dim one-hot)
    for ch in CHANNELS:
        vec.append(1.0 if t.channel.lower() == ch else 0.0)

    # Vertical (10-dim one-hot)
    for vert in VERTICALS:
        vec.append(1.0 if vert.lower() in t.vertical.lower() else 0.0)

    # Continuous features (normalized 0-1)
    vec.append(t.awareness_score / 10.0)
    vec.append(t.pkm_confidence)
    vec.append(min(t.message_word_count / 200.0, 1.0))
    vec.append(1.0 if t.outcome_latency_hours < 24 else 0.0)  # fast reply signal
    vec.append(1.0 if t.is_correct() else 0.0)

    return vec


def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """Cosine similarity between two feature vectors."""
    if len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def contrastive_loss(
    traj_a: Trajectory,
    traj_b_correct: Trajectory,
    traj_b_incorrect: Trajectory,
    margin: float = 0.3,
) -> float:
    """
    MemCollab contrastive loss for one triplet.
    Loss = max(0, margin - sim(correct_A, correct_B) + sim(correct_A, incorrect_B))

    Lower loss = better distillation.
    Loss = 0 means correct trajectories are well-separated from incorrect ones.
    """
    vec_a = trajectory_to_feature_vector(traj_a)
    vec_b_correct = trajectory_to_feature_vector(traj_b_correct)
    vec_b_incorrect = trajectory_to_feature_vector(traj_b_incorrect)

    sim_correct = cosine_similarity(vec_a, vec_b_correct)
    sim_incorrect = cosine_similarity(vec_a, vec_b_incorrect)

    loss = max(0.0, margin - sim_correct + sim_incorrect)
    return round(loss, 4)


def distill_shared_memory(trajectories: list) -> list:
    """
    Run MemCollab distillation on a batch of trajectories.

    Returns list of SharedMemory objects -- distilled patterns that
    appear across multiple agents and are task-invariant.

    Algorithm:
      1. Split by outcome: correct, incorrect, neutral
      2. Group correct trajectories by (defense_mode, vertical)
      3. Find cross-agent pairs in same group
      4. Compute contrastive loss for each pair vs incorrect trajectories
      5. Patterns with loss < 0.1 = strong universal signal -> SharedMemory
    """
    correct = [t for t in trajectories if t.is_correct()]
    incorrect = [t for t in trajectories if t.is_incorrect()]

    if not correct or not incorrect:
        return []

    # Group correct by (defense_mode, vertical)
    groups = defaultdict(list)
    for t in correct:
        key = (t.defense_mode, t.vertical)
        groups[key].append(t)

    shared_memories = []

    for (defense_mode, vertical), group in groups.items():
        if len(group) < 2:
            continue

        # Find cross-agent pairs
        cross_agent_pairs = []
        for i, ta in enumerate(group):
            for tb in group[i+1:]:
                if ta.agent != tb.agent or ta.model_used != tb.model_used:
                    cross_agent_pairs.append((ta, tb))

        if not cross_agent_pairs:
            continue

        # Compute average contrastive loss across pairs
        losses = []
        for ta, tb in cross_agent_pairs[:10]:  # cap at 10 pairs
            if incorrect:
                inc = random.choice(incorrect)
                loss = contrastive_loss(ta, tb, inc)
                losses.append(loss)

        if not losses:
            continue

        avg_loss = sum(losses) / len(losses)
        n_agents = len(set(t.agent for t in group))
        n_models = len(set(t.model_used for t in group))
        avg_confidence = sum(t.pkm_confidence for t in group) / len(group)
        avg_awareness = sum(t.awareness_score for t in group) / len(group)

        # Strong universal signal: low loss + multiple agents
        strength = (1.0 - avg_loss) * (n_agents / 3.0) * avg_confidence
        if strength < 0.2:
            continue

        # Extract common bypass strategies
        bypass_counts = defaultdict(int)
        for t in group:
            for strat in BYPASS_STRATEGIES:
                if strat.lower() in t.bypass_strategy.lower():
                    bypass_counts[strat] += 1
        top_bypass = max(bypass_counts, key=bypass_counts.get) if bypass_counts else ""

        # Extract common channels
        channel_counts = defaultdict(int)
        for t in group:
            channel_counts[t.channel] += 1
        top_channel = max(channel_counts, key=channel_counts.get) if channel_counts else ""

        shared_memories.append({
            "defense_mode": defense_mode,
            "vertical": vertical,
            "bypass_strategy": top_bypass,
            "preferred_channel": top_channel,
            "n_trajectories": len(group),
            "n_agents": n_agents,
            "n_models": n_models,
            "avg_contrastive_loss": round(avg_loss, 4),
            "memory_strength": round(strength, 4),
            "avg_pkm_confidence": round(avg_confidence, 3),
            "avg_awareness_score": round(avg_awareness, 1),
            "word_count_signal": round(
                sum(t.message_word_count for t in group) / len(group), 0
            ),
            "source_agents": list(set(t.agent for t in group)),
            "source_models": list(set(t.model_used for t in group)),
        })

    # Sort by memory strength descending
    shared_memories.sort(key=lambda x: x["memory_strength"], reverse=True)
    return shared_memories
