"""
Trajectory: the atomic unit of shared memory in Aonxi MemCollab.

Based on MemCollab (arxiv 2603.23234):
  A trajectory = one complete reasoning path from input to outcome.
  Correct trajectories from different agents are compared.
  Shared patterns = task-invariant memory.
  Model-specific quirks = filtered out.

In Aonxi terms, one trajectory is:
  input:   prospect profile text
  pkm:     detected defense mode + confidence
  message: generated outreach (WhatsApp / email / LinkedIn)
  outcome: HOT / OBJECTION / NOT_NOW / UNSUBSCRIBE / NO_REPLY
  agent:   AROS / ARIA / OUTREACH
  model:   which model generated it (gemini / claude / grok / kimi)

The contrastive loss compares:
  correct_A vs correct_B  -> maximize similarity (task-invariant patterns)
  correct   vs incorrect  -> minimize similarity (filter noise)

Result: memory embeddings that capture what universally works,
        regardless of which agent generated it or which model ran it.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# -- Outcome labels --
class Outcome:
    HOT         = "HOT"         # positive reply, wants to meet
    OBJECTION   = "OBJECTION"   # engaged but has concern
    NOT_NOW     = "NOT_NOW"     # timing objection
    UNSUBSCRIBE = "UNSUBSCRIBE" # wants to be removed
    NO_REPLY    = "NO_REPLY"    # no response after 7 days
    MEETING     = "MEETING"     # meeting booked
    CLOSED      = "CLOSED"      # deal closed / investment committed

    # Correct outcomes (used in contrastive learning)
    CORRECT = {HOT, MEETING, CLOSED}
    # Incorrect outcomes
    INCORRECT = {UNSUBSCRIBE, NO_REPLY}
    # Neutral (not used in contrastive training)
    NEUTRAL = {OBJECTION, NOT_NOW}

    @classmethod
    def is_correct(cls, outcome: str) -> bool:
        return outcome in cls.CORRECT

    @classmethod
    def is_incorrect(cls, outcome: str) -> bool:
        return outcome in cls.INCORRECT


@dataclass
class Trajectory:
    """One complete agent interaction -- the unit of shared memory."""

    # Identity
    trajectory_id: str = ""
    agent: str = ""              # AROS / ARIA / OUTREACH
    model_used: str = ""         # gemini-flash-lite / claude-sonnet-4-6 / etc

    # Input
    profile_text: str = ""       # raw prospect/investor profile
    profile_hash: str = ""       # SHA256[:16] for dedup

    # PKM layer
    defense_mode: str = ""       # detected PKM mode
    pkm_confidence: float = 0.0  # 0.0 - 1.0
    awareness_score: int = 0     # 0-10
    bypass_strategy: str = ""
    forbidden_phrases: list = field(default_factory=list)

    # Generated message
    channel: str = ""            # whatsapp / email / linkedin / sms
    message_text: str = ""
    message_word_count: int = 0
    subject_line: str = ""       # for email

    # Outcome
    outcome: str = ""
    outcome_latency_hours: float = 0.0  # time to reply
    reply_text: str = ""

    # Context
    vertical: str = ""           # home_care / vc / franchise / saas / etc
    geography: str = ""          # india_blr / us_west / etc
    icp_tier: str = ""           # A / B / C

    # Metadata
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    from_cache: bool = False
    router_cluster: str = ""     # which task cluster was used

    def __post_init__(self):
        if not self.trajectory_id:
            raw = f"{self.agent}{self.profile_hash}{self.timestamp}"
            self.trajectory_id = hashlib.sha256(raw.encode()).hexdigest()[:20]
        if not self.profile_hash and self.profile_text:
            self.profile_hash = hashlib.sha256(
                self.profile_text.lower().strip().encode()
            ).hexdigest()[:16]
        if self.message_text and not self.message_word_count:
            self.message_word_count = len(self.message_text.split())

    def is_correct(self) -> bool:
        return Outcome.is_correct(self.outcome)

    def is_incorrect(self) -> bool:
        return Outcome.is_incorrect(self.outcome)

    def to_embedding_text(self) -> str:
        """
        Convert trajectory to text for embedding.
        Strips model-specific artifacts, keeps task-invariant signals.
        This is what gets embedded and compared in contrastive learning.
        """
        parts = [
            f"defense_mode:{self.defense_mode}",
            f"awareness:{self.awareness_score}",
            f"bypass:{self.bypass_strategy}",
            f"channel:{self.channel}",
            f"words:{self.message_word_count}",
            f"vertical:{self.vertical}",
            f"outcome:{self.outcome}",
        ]
        # Add key message signals but NOT full text (too model-specific)
        if self.message_text:
            words = self.message_text.lower().split()
            starts_with_i = words[0] == "i" if words else False
            has_number_open = any(c.isdigit() for c in self.message_text[:20])
            parts.append(f"starts_with_i:{starts_with_i}")
            parts.append(f"number_open:{has_number_open}")
            parts.append(f"subject_len:{len(self.subject_line.split()) if self.subject_line else 0}")
        return " | ".join(parts)

    def to_dict(self) -> dict:
        return {
            "trajectory_id": self.trajectory_id,
            "agent": self.agent,
            "model_used": self.model_used,
            "profile_hash": self.profile_hash,
            "defense_mode": self.defense_mode,
            "pkm_confidence": self.pkm_confidence,
            "awareness_score": self.awareness_score,
            "bypass_strategy": self.bypass_strategy,
            "channel": self.channel,
            "message_word_count": self.message_word_count,
            "outcome": self.outcome,
            "outcome_latency_hours": self.outcome_latency_hours,
            "vertical": self.vertical,
            "geography": self.geography,
            "icp_tier": self.icp_tier,
            "router_cluster": self.router_cluster,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
