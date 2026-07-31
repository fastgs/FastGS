from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scene.cameras import Camera


_EPS = 1e-12


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in: {path}")

    return payload


def load_candidate_payload(
    candidates_path: str | Path,
) -> dict[str, Any]:
    payload = load_json(candidates_path)

    candidates = payload.get("candidates")

    if not isinstance(candidates, list):
        raise ValueError(
            "Candidate JSON must contain a 'candidates' list."
        )

    if len(candidates) == 0:
        raise ValueError("Candidate JSON contains no candidates.")

    return payload


def load_colmap_intrinsics(
    colmap_poses_path: str | Path,
) -> dict[str, float | int]:
    payload = load_json(colmap_poses_path)

    intrinsics = payload.get("intrinsics")

    if not isinstance(intrinsics, dict):
        raise ValueError(
            "COLMAP poses JSON must contain an 'intrinsics' object."
        )

    required = {
        "width",
        "height",
        "fx",
        "fy",
        "cx",
        "cy",
    }

    missing = sorted(required - set(intrinsics))

    if missing:
        raise ValueError(
            f"COLMAP intrinsics are missing fields: {missing}"
        )

    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])

    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")

    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("Focal lengths must be positive.")

    return {
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
    }


def _validate_c2w(
    c2w: Any,
    name: str,
) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)

    if c2w.shape != (4, 4):
        raise ValueError(
            f"{name} must have shape (4, 4), "
            f"received {c2w.shape}."
        )

    if not np.all(np.isfinite(c2w)):
        raise ValueError(f"{name} contains non-finite values.")

    bottom_row = c2w[3]

    if not np.allclose(
        bottom_row,
        np.array([0.0, 0.0, 0.0, 1.0]),
        atol=1e-6,
    ):
        raise ValueError(
            f"{name} has an invalid homogeneous bottom row: "
            f"{bottom_row.tolist()}"
        )

    return c2w


def _extract_scene_target(
    candidate: dict[str, Any],
    candidates_payload: dict[str, Any],
) -> np.ndarray | None:
    candidate_target = candidate.get("look_at")

    if candidate_target is not None:
        target = np.asarray(
            candidate_target,
            dtype=np.float64,
        )

        if target.shape == (3,) and np.all(np.isfinite(target)):
            return target

    scene = candidates_payload.get("scene", {})

    if isinstance(scene, dict):
        for key in (
            "candidate_target",
            "center",
            "look_at",
        ):
            value = scene.get(key)

            if value is not None:
                target = np.asarray(
                    value,
                    dtype=np.float64,
                )

                if target.shape == (3,) and np.all(
                    np.isfinite(target)
                ):
                    return target

        generation = scene.get("candidate_generation")

        if isinstance(generation, dict):
            value = generation.get("fitted_circle_center")

            if value is not None:
                target = np.asarray(
                    value,
                    dtype=np.float64,
                )

                if target.shape == (3,) and np.all(
                    np.isfinite(target)
                ):
                    return target

    return None


def validate_candidate_alignment(
    candidate: dict[str, Any],
    candidates_payload: dict[str, Any],
    minimum_alignment: float = 0.5,
) -> float | None:
    """
    Validate that candidate local +Z points towards its intended target.

    Returns None when no target is available.
    """
    candidate_id = candidate.get("candidate_id", "unknown")

    c2w = _validate_c2w(
        candidate["c2w"],
        name=f"candidate_{candidate_id}.c2w",
    )

    target = _extract_scene_target(
        candidate=candidate,
        candidates_payload=candidates_payload,
    )

    if target is None:
        return None

    position = c2w[:3, 3]

    forward = np.asarray(
        c2w[:3, 2],
        dtype=np.float64,
    )

    forward_norm = float(np.linalg.norm(forward))

    if forward_norm < _EPS:
        raise ValueError(
            f"Candidate {candidate_id} has zero forward direction."
        )

    forward /= forward_norm

    direction_to_target = target - position
    target_distance = float(
        np.linalg.norm(direction_to_target)
    )

    if target_distance < _EPS:
        raise ValueError(
            f"Candidate {candidate_id} is located at its look-at target."
        )

    direction_to_target /= target_distance

    alignment = float(
        np.dot(
            forward,
            direction_to_target,
        )
    )

    if alignment < minimum_alignment:
        raise ValueError(
            f"Candidate {candidate_id} appears to face away from the "
            f"reconstruction: forward alignment={alignment:.6f}. "
            "Expected a value closer to +1."
        )

    return alignment


def select_candidates(
    candidates_payload: dict[str, Any],
    candidate_id: int | None = None,
    max_candidates: int | None = None,
) -> list[dict[str, Any]]:
    candidates = candidates_payload["candidates"]

    if candidate_id is not None:
        matches = [
            candidate
            for candidate in candidates
            if int(candidate["candidate_id"]) == int(candidate_id)
        ]

        if not matches:
            raise ValueError(
                f"Candidate ID {candidate_id} was not found."
            )

        return matches

    selected = list(candidates)

    if max_candidates is not None:
        if max_candidates < 1:
            raise ValueError(
                "max_candidates must be at least 1."
            )

        selected = selected[:max_candidates]

    return selected


def build_candidate_camera(
    candidate: dict[str, Any],
    intrinsics: dict[str, float | int],
    data_device: str = "cuda",
) -> Camera:
    """
    Convert a planner OpenCV-style c2w pose to FastGS Camera.

    FastGS stores R transposed relative to the conventional w2c
    rotation, matching its COLMAP data loader.
    """
    candidate_id = int(candidate["candidate_id"])

    c2w = _validate_c2w(
        candidate["c2w"],
        name=f"candidate_{candidate_id}.c2w",
    )

    w2c = np.linalg.inv(c2w)

    # FastGS Camera/getWorld2View2 expects R stored transposed.
    R = np.asarray(
        w2c[:3, :3].T,
        dtype=np.float32,
    )

    T = np.asarray(
        w2c[:3, 3],
        dtype=np.float32,
    )

    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])

    # FastGS uses a centred principal-point projection.
    expected_cx = width / 2.0
    expected_cy = height / 2.0

    principal_point_error = max(
        abs(cx - expected_cx),
        abs(cy - expected_cy),
    )

    if principal_point_error > 1.0:
        print(
            "[Warning] FastGS Camera assumes a centred principal "
            f"point, but received cx={cx:.3f}, cy={cy:.3f} "
            f"for {width}x{height}."
        )

    fov_x = 2.0 * math.atan(
        width / (2.0 * fx)
    )

    fov_y = 2.0 * math.atan(
        height / (2.0 * fy)
    )

    # Camera requires an image only to establish dimensions.
    dummy_image = torch.zeros(
        (3, height, width),
        dtype=torch.float32,
    )

    camera = Camera(
        colmap_id=-(candidate_id + 1),
        R=R,
        T=T,
        FoVx=fov_x,
        FoVy=fov_y,
        image=dummy_image,
        gt_alpha_mask=None,
        image_name=f"candidate_{candidate_id:04d}",
        uid=-(candidate_id + 1),
        data_device=data_device,
    )

    return camera