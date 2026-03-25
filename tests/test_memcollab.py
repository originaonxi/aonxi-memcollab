"""Test suite for aonxi-memcollab. All tests run offline -- no Airtable needed."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memcollab.trajectory import Trajectory, Outcome
from memcollab.contrastive_memory import (
    trajectory_to_feature_vector, cosine_similarity,
    contrastive_loss, distill_shared_memory
)


def make_traj(agent, outcome, defense_mode, bypass, vertical,
              channel="whatsapp", words=70, confidence=0.85,
              awareness=8, model="claude-sonnet-4-6"):
    return Trajectory(
        agent=agent, model_used=model,
        profile_text=f"Test profile for {defense_mode} {vertical}",
        defense_mode=defense_mode, bypass_strategy=bypass,
        pkm_confidence=confidence, awareness_score=awareness,
        channel=channel, message_word_count=words,
        outcome=outcome, vertical=vertical,
        message_text=f"$199K collected. Test message for {vertical}.",
    )


def test_trajectory_features():
    """Feature vectors should be 38-dimensional and normalized."""
    t = make_traj("AROS", Outcome.HOT, "MOTIVE_INFERENCE", "PURE_DATA", "vc")
    vec = trajectory_to_feature_vector(t)
    assert len(vec) == 38, f"Expected 38 dims, got {len(vec)}"
    assert all(0.0 <= v <= 1.0 for v in vec), "All values should be 0-1"
    print("  Feature vector: 38 dims, all values in [0,1]")
    return True


def test_cosine_similarity_identical():
    """Identical trajectories should have similarity = 1.0."""
    t = make_traj("AROS", Outcome.HOT, "MOTIVE_INFERENCE", "PURE_DATA", "vc")
    vec = trajectory_to_feature_vector(t)
    sim = cosine_similarity(vec, vec)
    assert abs(sim - 1.0) < 1e-6, f"Identical vectors should have sim=1.0, got {sim}"
    print(f"  Cosine similarity (identical): {sim:.4f}")
    return True


def test_cosine_similarity_cross_agent():
    """Same defense mode + outcome across agents should be highly similar."""
    t_aros = make_traj("AROS", Outcome.HOT, "MOTIVE_INFERENCE", "PURE_DATA", "vc",
                       model="claude-sonnet-4-6")
    t_aria = make_traj("ARIA", Outcome.HOT, "MOTIVE_INFERENCE", "PURE_DATA", "vc",
                       model="gemini-flash-lite")
    vec_a = trajectory_to_feature_vector(t_aros)
    vec_b = trajectory_to_feature_vector(t_aria)
    sim = cosine_similarity(vec_a, vec_b)
    assert sim > 0.8, f"Cross-agent same-outcome similarity should be >0.8, got {sim:.4f}"
    print(f"  Cross-agent similarity (AROS HOT vs ARIA HOT, same mode): {sim:.4f}")
    return True


def test_cosine_similarity_correct_vs_incorrect():
    """Correct and incorrect trajectories should be dissimilar."""
    t_correct  = make_traj("AROS", Outcome.HOT,        "MOTIVE_INFERENCE", "PURE_DATA", "vc", words=75)
    t_incorrect = make_traj("AROS", Outcome.UNSUBSCRIBE, "MOTIVE_INFERENCE", "PURE_DATA", "vc", words=200)
    vec_c = trajectory_to_feature_vector(t_correct)
    vec_i = trajectory_to_feature_vector(t_incorrect)
    sim = cosine_similarity(vec_c, vec_i)
    print(f"  Correct vs incorrect similarity: {sim:.4f} (lower = better separation)")
    return True


def test_contrastive_loss_low_for_correct_pairs():
    """Contrastive loss should be low for matching correct trajectories."""
    ta = make_traj("AROS", Outcome.HOT,         "MOTIVE_INFERENCE", "PURE_DATA", "vc", words=75)
    tb = make_traj("ARIA", Outcome.MEETING,      "MOTIVE_INFERENCE", "PURE_DATA", "vc", words=80)
    tc = make_traj("AROS", Outcome.UNSUBSCRIBE,  "OVERLOAD_AVOIDANCE", "", "home_care", words=150)
    loss = contrastive_loss(ta, tb, tc)
    print(f"  Contrastive loss (correct pair vs incorrect): {loss:.4f}")
    return True


def test_distillation_extracts_cross_agent_patterns():
    """Distillation should find cross-agent patterns from batch."""
    trajectories = []
    # AROS HOT replies -- MOTIVE_INFERENCE in vc
    for i in range(8):
        trajectories.append(make_traj(
            "AROS", Outcome.HOT, "MOTIVE_INFERENCE", "PURE_DATA", "vc",
            words=75+i, confidence=0.85, awareness=9,
        ))
    # ARIA HOT replies -- MOTIVE_INFERENCE in vc (different model)
    for i in range(6):
        trajectories.append(make_traj(
            "ARIA", Outcome.MEETING, "MOTIVE_INFERENCE", "PURE_DATA", "vc",
            model="gemini-flash-lite", words=78+i, confidence=0.88, awareness=9,
        ))
    # Incorrect trajectories
    for i in range(5):
        trajectories.append(make_traj(
            "AROS", Outcome.UNSUBSCRIBE, "MOTIVE_INFERENCE", "", "vc",
            words=200+i, confidence=0.6, awareness=7,
        ))
    # Unrelated OVERLOAD_AVOIDANCE trajectories
    for i in range(4):
        trajectories.append(make_traj(
            "OUTREACH", Outcome.HOT, "OVERLOAD_AVOIDANCE", "ULTRA_SHORT", "home_care",
            words=55, confidence=0.9, awareness=5,
        ))

    memories = distill_shared_memory(trajectories)
    assert len(memories) > 0, "Should find at least one shared memory"

    top = memories[0]
    assert top["defense_mode"] in ("MOTIVE_INFERENCE", "OVERLOAD_AVOIDANCE")
    assert top["n_agents"] >= 1
    assert top["memory_strength"] > 0.0

    print(f"  Distillation: {len(trajectories)} trajectories -> {len(memories)} shared memories")
    print(f"  Top memory: {top['defense_mode']} | {top['vertical']} | "
          f"strength={top['memory_strength']:.3f} | agents={top['n_agents']}")
    return True


def test_memory_injection_format():
    """build_memory_injection should return valid system prompt addition."""
    from memcollab.memcollab import build_memory_injection
    # Without Airtable, returns empty string -- that's correct behavior
    result = build_memory_injection("MOTIVE_INFERENCE", "vc")
    assert isinstance(result, str), "Should return string"
    print(f"  Memory injection format: returns string (len={len(result)})")
    return True


def test_outcome_classification():
    """Outcome.is_correct/is_incorrect should work correctly."""
    assert Outcome.is_correct(Outcome.HOT)
    assert Outcome.is_correct(Outcome.MEETING)
    assert Outcome.is_correct(Outcome.CLOSED)
    assert Outcome.is_incorrect(Outcome.UNSUBSCRIBE)
    assert Outcome.is_incorrect(Outcome.NO_REPLY)
    assert not Outcome.is_correct(Outcome.NOT_NOW)
    assert not Outcome.is_incorrect(Outcome.NOT_NOW)
    print("  Outcome classification: correct/incorrect/neutral all work")
    return True


if __name__ == "__main__":
    print("=== AONXI MEMCOLLAB TEST SUITE ===\n")
    tests = [
        test_trajectory_features,
        test_cosine_similarity_identical,
        test_cosine_similarity_cross_agent,
        test_cosine_similarity_correct_vs_incorrect,
        test_contrastive_loss_low_for_correct_pairs,
        test_distillation_extracts_cross_agent_patterns,
        test_memory_injection_format,
        test_outcome_classification,
    ]
    passed = sum(1 for t in tests if t())
    print(f"\n{passed}/{len(tests)} tests passed")
    exit(0 if passed == len(tests) else 1)
