"""Small explicit paired fine-tuning protocol; contains no Torch import."""

from .phase4_methods import (LIDAR_DISTILL_METHODS, BACKBONE_METHODS, BLOCKED_METHODS, NATIVE_HOOK_METHODS, SMALL_UPSAMPLER_CONTROL,
                             SMALL_UPSAMPLING_METHODS)
from .phase4_methods import DIRECT_CONTROLS
from .eval_conditions import HET_COVERAGE_LEVELS

METRIC_OFFSET_METHOD = "p_offset_metric"
ADAPTIVE_METRIC_METHOD = "p_offset_metric_local"
TOKEN_TEMPLATE_METHOD = "p_offset_token_template"
COVARIANCE_OFFSET_METHODS = ("p_offset_cov_constant", "p_offset_cov_geometry")
METRIC_OFFSET_METHODS = {METRIC_OFFSET_METHOD, ADAPTIVE_METRIC_METHOD, *COVARIANCE_OFFSET_METHODS}
CALIBRATED_OFFSET_METHODS = METRIC_OFFSET_METHODS | {TOKEN_TEMPLATE_METHOD}
INDEPENDENT_GATE_METHOD = "p_asym_independent"
RGB_DETAIL_METHODS = ("p_detail_uniform", "p_detail_geometry")
FACTORED_GATE_METHODS = ("p_gate_appearance", "p_gate_factored")
RANGE_CONTEXT_METHODS = ("p_context_fixed", "p_context_adaptive")
OBSERVATION_METHODS = ("p_state_uniform", "p_state_reason", "p_state_pool")

CALIBRATION_METHODS = ("p_calib_aux", "p_calib_se3", "p_calib_oracle")
PROPOSAL_METHODS = ("control", "p_lidar", "p_center", "p_offset", "p_geom", "p_imgdepth", "p_reject", "p_oneway",
                    "p_shared", "p_blind", "p_asym", "p_neighbor", "p_prior", "p_distill", METRIC_OFFSET_METHOD, ADAPTIVE_METRIC_METHOD,
                    INDEPENDENT_GATE_METHOD, TOKEN_TEMPLATE_METHOD, *COVARIANCE_OFFSET_METHODS,
                    *RGB_DETAIL_METHODS, *FACTORED_GATE_METHODS, *RANGE_CONTEXT_METHODS, *OBSERVATION_METHODS, *CALIBRATION_METHODS)

METHODS = ("control", "gate", "mean", "camera_dropout",
           "center_select", "center_weighted", "bilinear", "local_average",
           "local_attention", "valid_mask", "valid_pool", "valid_both",
           "whole_camera_dropout", "camera_dropout_half", "uniform_camera_dropout") + PROPOSAL_METHODS[1:] + NATIVE_HOOK_METHODS


def validate_protocol(protocol):
    fields = {"id", "epochs", "batch_size", "workers", "prefetch_factor", "seed",
              "max_lr", "block_lr_ratio", "gate_hidden", "camera_dropout", "methods"}
    if not fields.issubset(protocol) or set(protocol) - fields - {"profile_steps", "proposal_inputs", "proposal_training",
                                                                  "het_training", "checkpoint_epochs"}:
        raise ValueError(f"Training protocol keys must be {sorted(fields)}")
    for key in ("epochs", "batch_size", "prefetch_factor", "gate_hidden"):
        if not isinstance(protocol[key], int) or protocol[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(protocol["workers"], int) or protocol["workers"] < 0:
        raise ValueError("workers must be a nonnegative integer")
    if not isinstance(protocol.get("profile_steps", 0), int) or protocol.get("profile_steps", 0) < 0:
        raise ValueError("profile_steps must be a nonnegative integer")
    if not 0 < protocol["max_lr"] or not 0 < protocol["block_lr_ratio"] <= 1:
        raise ValueError("Positive learning rates required")
    if not 0 < protocol["camera_dropout"] < 1:
        raise ValueError("camera_dropout must be between zero and one")
    methods = protocol["methods"]
    if "checkpoint_epochs" in protocol:
        epochs = protocol["checkpoint_epochs"]
        if (not protocol.get("proposal_inputs") or set(methods) - {"control", "p_reject", "p_imgdepth"}
                or not isinstance(epochs, list) or not epochs
                or any(type(epoch) is not int or not 0 < epoch < protocol["epochs"] for epoch in epochs)
                or epochs != sorted(set(epochs))):
            raise ValueError("Adaptation snapshots need ordered interior epochs and the matched frozen-vision arms")
    if "het_training" in protocol and (protocol["het_training"] not in {*HET_COVERAGE_LEVELS, "random_one"}
                                       or protocol.get("proposal_inputs")):
        raise ValueError("Named Phase 5 training requires registered native image conditions")
    if LIDAR_DISTILL_METHODS.intersection(methods) and protocol.get("het_training") in {None, "none"}:
        raise ValueError("The Phase 5 LiDAR student requires a named teacher condition with images")
    if "proposal_inputs" in protocol and protocol["proposal_inputs"] is not True:
        raise ValueError("proposal_inputs must be true when supplied")
    if "proposal_training" in protocol and (
            not protocol.get("proposal_inputs") or protocol["proposal_training"] not in {"mixed", "alignment", "se3_calibration"}):
        raise ValueError("proposal_training requires proposal inputs and a known training distribution")
    if set(methods).intersection(CALIBRATION_METHODS) and protocol.get("proposal_training") != "se3_calibration":
        raise ValueError("SE(3) compensation requires the paired calibration-data protocol")
    if protocol.get("proposal_inputs"):
        if set(methods) - set(PROPOSAL_METHODS):
            raise ValueError("Proposal training requires its paired methods")
    elif set(methods).intersection(PROPOSAL_METHODS[1:]):
        raise ValueError("Proposal methods require paired proposal inputs")
    paired_proposal = (protocol.get("proposal_inputs") and len(methods) > 1
                       and all(DIRECT_CONTROLS.get(method) == methods[0] for method in methods[1:]))
    allowed_control = (methods and (methods[0] == "control" or paired_proposal
                       or (methods[0] == "b8_cross_ptv3_dinov2" and set(methods) <= BACKBONE_METHODS)
                       or (methods[0] == SMALL_UPSAMPLER_CONTROL and set(methods) <= SMALL_UPSAMPLING_METHODS)
                       or (methods[0] == "b1_grid_2x_linear"
                           and set(methods) <= {"b1_grid_2x_linear", "b1_diveup_l14_official"})))
    if (not allowed_control or len(set(methods)) != len(methods)
            or set(methods) - set(METHODS)):
        raise ValueError("Unique known methods required, beginning with their registered control")
    blocked = set(methods) & BLOCKED_METHODS.keys()
    if blocked:
        raise ValueError("Blocked training treatments: " + "; ".join(
            f"{method}: {BLOCKED_METHODS[method]}" for method in sorted(blocked)))
    return protocol


def sample_seed(*parts):
    """Seed integers only; never hash data, images, checkpoints or arrays."""
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value
