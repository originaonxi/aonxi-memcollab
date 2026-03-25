# Aonxi MemCollab -- Cross-Agent Shared Memory

> Every win by AROS teaches ARIA. Every ARIA insight teaches the Outreach Agent.
> Collective intelligence. No cold starts. Compounds forever.

Based on **MemCollab: Cross-Agent Memory Collaboration via Contrastive Trajectory Distillation**
arxiv: 2603.23234 -- Yurui Chang, Yiran Wu, Qingyun Wu, Lu Lin

---

## The problem

AROS runs. Learns what works for home care in Arizona.
ARIA runs. Learns what works for Bessemer partners.
Outreach Agent runs. Starts from zero every time.

Three agents. Three memory banks. No sharing. Every new vertical is a cold start.

This is the problem MemCollab solves. Its math:
```
max(sim(correct_traj_A, correct_traj_B)) - max(sim(correct_traj, incorrect_traj))
```

Find what's universally true about successful outreach -- across different agents,
different models, different verticals -- and distill that into shared memory.
Filter out what's model-specific noise. Keep what's task-invariant signal.

---

## What this does for AROS + ARIA + Outreach Agent

**Before MemCollab:**
- ARIA books a meeting with a VC using MOTIVE_INFERENCE + PURE_DATA bypass
- AROS books a meeting with a SaaS founder using MOTIVE_INFERENCE + PURE_DATA bypass
- Outreach Agent handles a new edtech prospect with MOTIVE_INFERENCE
- **Outreach Agent starts from zero. No memory of what worked.**

**After MemCollab:**
- Both HOT trajectories logged to Airtable
- Nightly distillation runs contrastive learning across trajectories
- Cross-agent pattern extracted: "MOTIVE_INFERENCE + PURE_DATA + ~77 words = HOT"
- Outreach Agent calls `recall("MOTIVE_INFERENCE", "edtech")` before generating
- **Memory injection: "Cross-agent memory (87% confidence, 14 trajectories, 2 agents): PURE_DATA bypass worked. ~77 words."**
- Outreach Agent knows this before writing a single word

---

## Usage -- 3 functions
```python
from memcollab import record, recall, build_memory_injection
from memcollab import Trajectory, Outcome

# 1. After every agent send -- log the trajectory
traj = Trajectory(
    agent="AROS",
    model_used="claude-sonnet-4-6",
    profile_text="Sarah Chen, Partner at Bessemer...",
    defense_mode="MOTIVE_INFERENCE",
    pkm_confidence=0.91,
    awareness_score=9,
    bypass_strategy="PURE_DATA",
    channel="email",
    message_word_count=74,
    outcome=Outcome.HOT,
    vertical="vc",
    geography="us_east",
)
trajectory_id = record(traj)

# 2. When reply arrives -- update the outcome
from memcollab import update_outcome
update_outcome(trajectory_id, Outcome.MEETING, reply_text="Let's chat Tuesday", latency_hours=4.2)

# 3. Before generating outreach -- inject shared memory into system prompt
memory_context = build_memory_injection("MOTIVE_INFERENCE", vertical="vc")
system_prompt = base_pkm_prompt + memory_context
# -> "Cross-agent memory (87% confidence, 14 trajectories, AROS + ARIA):
#    PURE_DATA bypass worked. Preferred channel: email. ~77 words."
```

---

## The contrastive math (applied)

The contrastive distillation compares trajectory feature vectors:
```python
# Trajectory encoded as 38-dim feature vector:
# 10: defense mode (one-hot)
# 9:  bypass strategy (one-hot)
# 4:  channel (one-hot)
# 10: vertical (one-hot)
# 5:  continuous (awareness, confidence, word_count, reply_latency, is_correct)

# Contrastive loss for one triplet:
# loss = max(0, margin - sim(correct_A, correct_B) + sim(correct_A, incorrect_B))
# Low loss = correct trajectories cluster together, away from incorrect ones
# These clustered patterns = shared memories
```

No ML training required for v1. Feature vectors + cosine similarity = strong baseline.

v2 uses dense embeddings (text-embedding-3-small) for richer representation.
Trigger: 500 trajectories in Airtable -> run `tools/distill_v2.py`

---

## Nightly distillation
```bash
# Add to crontab -- runs after agents complete daily sends:
# 0 2 * * * cd ~/aonxi-memcollab && python3 -c "from memcollab import distill; print(distill())"

# Or run manually:
python3 -c "from memcollab import distill, stats; print(distill()); print(stats())"
```

---

## Airtable tables needed

Two new tables in your existing Airtable base:

**Trajectories** -- every agent interaction
`trajectory_id, agent, model_used, profile_hash, defense_mode, pkm_confidence, awareness_score, bypass_strategy, channel, message_word_count, outcome, outcome_latency_hours, vertical, geography, icp_tier, router_cluster, timestamp`

**Shared_Memory** -- distilled cross-agent patterns
`defense_mode, vertical, bypass_strategy, preferred_channel, n_trajectories, n_agents, n_models, avg_contrastive_loss, memory_strength, word_count_signal, source_agents, source_models, distilled_at`

---

## Integration into the full stack
```
AROS  --> safeguard --> router --> model --> memcollab.record()
ARIA  --> safeguard --> router --> model --> memcollab.record()
OUTREACH --> safeguard --> router --> model --> memcollab.record()

Reply arrives:
  reply_classifier -> memcollab.update_outcome()

Before generating:
  memcollab.recall() -> inject into system_prompt

Nightly:
  memcollab.distill() -> write to Shared_Memory

One Airtable base. Five tables:
  PKM_Cache - Router_Log - Safety_Traces - Trajectories - Shared_Memory
```

---

## The compound effect

At 10 trajectories: weak signal. Memories exist but low confidence.
At 100 trajectories: patterns emerge. Cross-agent memories strengthen.
At 500 trajectories: v2 embedding-based distillation. Auto-discovers
  patterns humans didn't define. This is MemCollab Stage 2.
At 1000+ trajectories: every new outreach benefits from collective
  intelligence across all previous agents, all previous verticals.
  **True cold-start elimination.**

---

## Part of the Aonxi AGI stack

- [AROS](https://github.com/originaonxi/aros-agent) -- revenue core
- [ARIA](https://github.com/originaonxi/ARIA) -- capital core
- [aonxi-outreach-agent](https://github.com/originaonxi/aonxi-outreach-agent)
- [aonxi-router](https://github.com/originaonxi/aonxi-router) -- multi-model routing
- [aonxi-safeguard](https://github.com/originaonxi/aonxi-safeguard) -- circuit safety
- **aonxi-memcollab** <-- this repo -- cross-agent shared memory

Every agent. Every interaction. Shared. Compounding.
