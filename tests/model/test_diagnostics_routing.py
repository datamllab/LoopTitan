"""Per-expert utilization shares and the routing headline metrics of ``flat_metrics``."""

import math

import torch

from moeloop.diagnostics import expert_utilization, flat_metrics, load_entropy


def test_utilization_and_entropy_of_uniform_collapsed_and_skewed_loads():
    uniform = torch.full((8,), 3.0)
    shares = expert_utilization(uniform)
    assert shares == [0.125] * 8 and math.isclose(sum(shares), 1.0)
    assert math.isclose(load_entropy(uniform) / math.log(8), 1.0)
    collapsed = torch.tensor([0.0, 5.0, 0.0, 0.0])
    shares = expert_utilization(collapsed)
    assert shares == [0.0, 1.0, 0.0, 0.0] and max(shares) == 1.0 and load_entropy(collapsed) == 0.0
    skewed = torch.tensor([2.0, 1.0, 1.0])
    shares = expert_utilization(skewed)
    assert shares == [0.5, 0.25, 0.25] and max(shares) == 0.5
    entropy = -(0.5 * math.log(0.5) + 0.5 * math.log(0.25))
    assert math.isclose(load_entropy(skewed), entropy)


def _result(routing=()):
    return {"logit_lens": [{"visit": 0, "ce": 2.0, "bpb": 0.9}],
            "residual": [{"visit": 0, "update_norm": 0.5, "relative_update": 0.25}],
            "routing": list(routing)}


def test_flat_metrics_reports_routing_headlines():
    bank = {"region": "core", "index": 1, "num_experts": 4, "visits": [0, 1, 2],
            "normalized_load_entropy": [1.0, 1.0, 0.5], "max_utilization": [0.25, 0.25, 0.5],
            "token_jaccard": [[1.0, 0.5, 0.25], [0.5, 1.0, 0.75], [0.25, 0.75, 1.0]]}
    metrics = flat_metrics(_result([bank]))
    assert metrics["routing_core_1_normalized_load_entropy_3"] == 0.5
    assert metrics["routing_core_1_max_utilization_1"] == 0.25
    assert metrics["routing_core_1_max_utilization_3"] == 0.5
    assert metrics["routing_core_1_token_jaccard_1_2"] == 0.5
    assert metrics["routing_core_1_token_jaccard_2_3"] == 0.75
    assert "routing_core_1_token_jaccard_1_3" not in metrics


def test_flat_metrics_without_routing_and_with_single_expert_bank():
    assert flat_metrics(_result()) == {"lens_ce_1": 2.0, "lens_bpb_1": 0.9,
                                      "update_norm_1": 0.5, "relative_update_1": 0.25}
    bank = {"region": "core", "index": 0, "num_experts": 1, "visits": [0],
            "normalized_load_entropy": [None], "max_utilization": [1.0], "token_jaccard": [[1.0]]}
    metrics = flat_metrics(_result([bank]))
    assert metrics["routing_core_0_max_utilization_1"] == 1.0
    assert "routing_core_0_normalized_load_entropy_1" not in metrics
