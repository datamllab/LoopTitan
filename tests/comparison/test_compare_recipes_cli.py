"""compare_recipes.py: each action takes its own recipe count and says what to use instead."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def compare(*args):
    return subprocess.run([sys.executable, "scripts/compare_recipes.py", *args], cwd=ROOT,
                          capture_output=True, text=True)


def test_pair_with_recipes_points_to_compare():
    # pair is the fixed SMELT budget screen; two recipes are budget-matched by compare.
    result = compare("pair", "recipes/p1_moe.json", "recipes/p1_smelt.json")
    assert result.returncode == 2 and not result.stdout
    assert "pair takes no recipe arguments" in result.stderr
    assert "compare REFERENCE CANDIDATE" in result.stderr


def test_pair_without_recipes_is_the_fixed_screen():
    from moeloop.comparison import smelt_budget_pair

    result = compare("pair")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == json.loads(json.dumps(smelt_budget_pair(seq_len=2048)))


def test_inspect_supports_latentloop_residual():
    result = compare("inspect", "latentloop_residual", "--seq-len", "2048")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["recipe"]["name"] == "latentloop_residual"


def test_active_parameters_handles_dense_sampled_and_per_visit_owners():
    from moeloop.comparison import _active_parameters
    from moeloop.config import ModelConfig, TrainingRecipe
    from moeloop.costs import estimate_cost
    from moeloop.recipe_spec import RecipeSpec

    dense = RecipeSpec(
        name="dense",
        model=ModelConfig(vocab_size=64, dim=32, hidden_dim=64, num_heads=4, num_kv_heads=2,
                          num_experts=0, top_k=1, num_cells=2, num_visits=2, max_seq_len=32),
        training=TrainingRecipe(num_visits=2),
    )
    sampled = RecipeSpec(
        name="sampled",
        model=ModelConfig(vocab_size=64, dim=32, hidden_dim=48, num_heads=4, num_kv_heads=2,
                          num_experts=4, top_k=2, num_cells=2, num_visits=2, max_seq_len=32),
        training=TrainingRecipe(num_visits=2, sampled_visits=(1, 2)),
    )
    untied = RecipeSpec(
        name="untied",
        model=ModelConfig(vocab_size=64, dim=32, hidden_dim=48, num_heads=4, num_kv_heads=2,
                          num_experts=4, top_k=2, num_cells=4, num_visits=1, max_seq_len=32),
        training=TrainingRecipe(num_visits=1),
    )
    per_visit = RecipeSpec(
        name="per_visit",
        model=ModelConfig(vocab_size=64, dim=32, hidden_dim=48, num_heads=4, num_kv_heads=2,
                          num_experts=4, top_k=2, num_cells=2, num_visits=2,
                          attention_per_visit=True, norm_per_visit=True, max_seq_len=32),
        training=TrainingRecipe(num_visits=2),
    )
    costs = {s.name: estimate_cost(s, seq_len=32) for s in (dense, sampled, untied, per_visit)}
    active = _active_parameters(costs)
    assert active["dense"]["physical_non_embedding"] > 0
    assert active["dense"]["logical_visited_non_embedding"] > active["dense"]["physical_non_embedding"]
    assert active["sampled"]["logical_visited_non_embedding"] is None
    # Per-visit attention/norms have 4 total owners across 4 logical calls, matching the 4-layer untied model.
    assert active["per_visit"]["logical_visited_non_embedding"] == active["untied"]["logical_visited_non_embedding"]
