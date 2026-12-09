"""Deterministic, paired evidence removal and image-coordinate stress tests."""


RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
        "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
ALIGN = {"yaw_m1": -1., "yaw_p1": 1., "yaw_m3": -3., "yaw_p3": 3., "tx_020": 0.}
# Axis-angle in degrees around camera x, y, z, then translation in meters.
SE3_CONDITIONS = {
    "se3_yaw_m05": (0., -.5, 0., 0., 0., 0.),
    "se3_yaw_p05": (0., .5, 0., 0., 0., 0.),
    "se3_yaw_m3": (0., -3., 0., 0., 0., 0.),
    "se3_yaw_p3": (0., 3., 0., 0., 0., 0.),
    "se3_pitch_p2": (2., 0., 0., 0., 0., 0.),
    "se3_roll_m2": (0., 0., -2., 0., 0., 0.),
    "se3_tx_p020": (0., 0., 0., .2, 0., 0.),
    "se3_joint": (1.5, -2., .8, -.15, .1, .12),
}
QUALITY = ("dark", "blur", "sparse", "dark_sparse")
MISSING = {"triple_a": RING[::2], "triple_b": RING[1::2], "none": (),
           **{"only_" + c[4:].lower(): (c,) for c in RING}}
CONDITIONS = ("clean", *ALIGN, *QUALITY, *MISSING, *SE3_CONDITIONS)
HET_CONDITIONS = ("clean", "only_front", "only_back", "random_one", "triple_a", "triple_b", "none")
HET_COVERAGE_LEVELS = ("none", "front_center_50", "only_front", "front_three", "clean")
HET_EXTRA_CONDITIONS = ("front_center_50", "front_three")
UNIMODAL_DARK_CONDITIONS = ("uni_dark", "uni_dark_skip")
COMPETITIVE_SHIFT_X = {"clean_shift_m4": -4., "clean_shift_p4": 4.}
COMPETITIVE_DARK = "clean_dark"
REDESIGN_BLUR = "redesign_blur"
VISUAL_PLACEBOS = ("real", "within_camera", "camera_mean")


def proposal_condition_description(condition):
    result = {"proposal_condition": condition, "external": condition == "stf_val"}
    if condition in SE3_CONDITIONS:
        values = SE3_CONDITIONS[condition]
        result["synthetic_camera_frame"] = {"rotation_vector_deg": list(values[:3]),
                                            "translation_m": list(values[3:])}
    return result


def condition_description(camera_count=6, shift_x=0.0):
    subsets = {6: [0, 1, 2, 3, 4, 5], 3: [0, 2, 4], 1: [0], 0: []}
    if camera_count not in subsets:
        raise ValueError("Camera count must be 0, 1, 3 or 6")
    return {"camera_count": camera_count, "camera_indices": subsets[camera_count],
            "pixel_shift_x": float(shift_x),
            "interpretation": "fixed camera-index subset; image-coordinate shift, not physical SE(3)"}


def local_occlusion_description(pattern, fraction):
    return {"pattern": pattern, "fraction": fraction, "fill": "normalized_rgb_mean",
            "visibility": "mask_projected_points_inside_occluder", "seed_offset": 137}


class EvaluationAssignment:
    def __init__(self, original, camera_count=6, shift_x=0.0):
        self.original = original
        self.condition = condition_description(camera_count, shift_x)

    def prepare(self, data):
        import torch
        if data["image_mask"].shape[1] != 6:
            raise ValueError("Paired camera conditions expect the six nuScenes cameras")
        modified = dict(data)
        keep = torch.zeros(6, device=data["image_mask"].device, dtype=torch.bool)
        keep[self.condition["camera_indices"]] = True
        modified["lab_camera_keep"] = keep.expand_as(data["image_mask"])
        modified["image_mask"] = data["image_mask"] & keep[None]
        if self.condition["pixel_shift_x"]:
            coords = data["image_coord"].clone()
            coords[..., 0] += self.condition["pixel_shift_x"]
            modified["image_coord"] = coords
            modified["image_mask"] = (modified["image_mask"] & torch.isfinite(coords).all(-1)
                                      & (coords >= 0).all(-1))
        return modified

    def __call__(self, data, features, patch, missing=None):
        modified = self.prepare(data)
        if self.condition["pixel_shift_x"]:
            from .sampling import point_validity
            modified["image_mask"] = point_validity(modified, features, patch)
        result = self.original(modified, features, patch, missing)
        # The upstream backbone constructs Point(data) after assignment returns.
        if "lab_image_valid" in modified:
            data["lab_image_valid"] = modified["lab_image_valid"]
        return result
