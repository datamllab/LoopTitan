"""flat_metrics projects a diagnostics result into the flat metrics.json record.

The synthetic dicts mirror the rows diagnose() returns: 0-based routing visits,
1-based residual visits, and None where a panel or a normalized value does not
exist (layer order, a single-expert bank, a split without a byte table).
"""
import pytest

pytest.importorskip("torch")

from moeloop.diagnostics import flat_metrics


def result(**panels):
    """A stack-order diagnostics result; ``panels`` override whole key families."""
    return {
        "logit_lens": [
            {"visit": 0, "ce": 3.5, "bpb": 0.9},
            {"visit": 1, "ce": 3.0, "bpb": 0.8},
        ],
        "residual": [
            {"visit": 0, "update_norm": 1.0, "state_norm": 4.0, "relative_update": 0.25, "cosine_previous": None},
            {"visit": 1, "update_norm": 0.8, "state_norm": 4.0, "relative_update": 0.2, "cosine_previous": 0.5},
        ],
        "routing": [
            {"region": "core", "index": 0, "num_experts": 4, "visits": [0, 1],
             "load_entropy": [1.2, 1.1], "normalized_load_entropy": [0.75, 0.5],
             "load_jaccard": [[1.0, 0.5], [0.5, 1.0]], "token_jaccard": [[1.0, 0.6], [0.6, 1.0]]},
            {"region": "core", "index": 1, "num_experts": 1, "visits": [0, 1],
             "load_entropy": [0.0, 0.0], "normalized_load_entropy": [None, None],
             "load_jaccard": [[1.0, 1.0], [1.0, 1.0]], "token_jaccard": [[1.0, 1.0], [1.0, 1.0]]},
        ],
        "effective_depth": [
            {"num_visits": 1, "ce": 3.5, "bpb": 0.9},
            {"num_visits": 2, "ce": 3.0, "bpb": 0.8},
        ],
        **panels,
    }


def test_every_panel_reaches_the_flat_record():
    metrics = flat_metrics(result())
    assert metrics["load_entropy_core_0_v0"] == 0.75 and metrics["load_entropy_core_0_v1"] == 0.5
    assert metrics["depth_ce_1"] == 3.5 and metrics["depth_ce_2"] == 3.0
    assert metrics["depth_bpb_1"] == 0.9 and metrics["depth_bpb_2"] == 0.8
    assert metrics["cosine_previous_2"] == 0.5
    # A single-expert bank has no normalized entropy; the Jaccard matrices stay in the full JSON.
    assert not any(name.startswith("load_entropy_core_1") for name in metrics)
    assert not any("jaccard" in name for name in metrics)
    # The keys of the previous record keep their names and values.
    assert metrics["lens_ce_1"] == 3.5 and metrics["lens_bpb_2"] == 0.8
    assert metrics["update_norm_1"] == 1.0 and metrics["relative_update_2"] == 0.2
    assert "cosine_previous_1" not in metrics  # visit 1 has no previous update


def test_layer_order_keeps_the_depth_curve_and_routing():
    metrics = flat_metrics(result(logit_lens=None, residual=None,
                                  effective_depth=[{"num_visits": 1, "ce": 4.0},
                                                   {"num_visits": 2, "ce": 3.8}]))
    assert metrics["depth_ce_1"] == 4.0 and metrics["depth_ce_2"] == 3.8
    assert metrics["load_entropy_core_0_v1"] == 0.5
    assert "depth_bpb_1" not in metrics  # no byte table: bpb is absent, not zero
    assert not any(name.startswith(("lens_", "update_norm_", "relative_update_", "cosine_previous_"))
                   for name in metrics)


def test_the_readout_block_is_unchanged():
    readout = {
        "native": {"ce": 3.0, "bpb": 0.8}, "first_visit": {"ce": 3.5, "bpb": 0.9},
        "terminal_only_mixture": {"ce": 3.0, "bpb": 0.8},
        "mixture": {"ce": 2.9, "bpb": 0.78, "weights": [0.2, 0.3, 0.5]},
        "control": {"ce": 3.1, "bpb": 0.82, "state_scale": 1.1, "temperature": 0.9},
        "per_token": {"top_20_share": 0.6, "quantiles": {"0.5": 0.1},
                      "frequency_quintiles": [0.1, 0.2, 0.3, 0.4, 0.5]},
    }
    metrics = flat_metrics(result(readout=readout))
    assert metrics["mixture_ce"] == 2.9 and metrics["mixture_weight_1"] == 0.3
    assert metrics["control_state_scale"] == 1.1 and metrics["control_temperature"] == 0.9
    assert metrics["top_20_share"] == 0.6 and metrics["quantile_0.5"] == 0.1
    assert metrics["frequency_quintile_5"] == 0.5
