from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torchvision


def _json_safe(
    value: Any,
) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()

        return value.detach().cpu().tolist()

    if isinstance(value, torch.dtype):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item)
            for item in value
        ]

    return value


def save_render_image(
    render: torch.Tensor,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torchvision.utils.save_image(
        render.clamp(0.0, 1.0),
        output_path,
    )

    return output_path


def save_candidate_information(
    *,
    candidate_id: int,
    visible_indices: torch.Tensor,
    information_blocks: torch.Tensor,
    summary: dict[str, Any],
    output_path: str | Path,
    parameter_names: tuple[str, ...],
    c2w: list[list[float]],
    alignment: float | None,
) -> Path:
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "format_version": 1,
        "candidate_id": int(candidate_id),
        "parameter_names": list(
            parameter_names
        ),
        "block_size": int(
            len(parameter_names)
        ),
        "visible_indices": (
            visible_indices.long().contiguous()
        ),
        "information_blocks": (
            information_blocks.contiguous()
        ),
        "summary": _json_safe(summary),
        "camera": {
            "c2w": c2w,
            "forward_alignment": alignment,
        },
    }

    torch.save(
        payload,
        output_path,
    )

    return output_path


def save_metadata(
    metadata: dict[str, Any],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            _json_safe(metadata),
            file,
            indent=2,
        )

    return output_path

def save_prior_information(
    *,
    information_blocks: torch.Tensor,
    visibility_counts: torch.Tensor,
    parameter_names: tuple,
    num_training_cameras: int,
    estimator_samples: int,
    regularization: float,
    processed_camera_indices: list,
    output_path: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Save the accumulated per-Gaussian prior information matrix.
    """
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if information_blocks.ndim != 3:
        raise ValueError(
            "information_blocks must have shape [N, B, B]."
        )

    if visibility_counts.ndim != 1:
        raise ValueError(
            "visibility_counts must have shape [N]."
        )

    if (
        information_blocks.shape[0]
        != visibility_counts.shape[0]
    ):
        raise ValueError(
            "Information blocks and visibility counts disagree "
            "on the Gaussian count."
        )

    payload = {
        "format_version": 1,
        "description": (
            "FastGS renderer-level prior information using "
            "per-Gaussian block-diagonal approximation."
        ),
        "parameter_names": list(parameter_names),
        "block_size": int(len(parameter_names)),
        "num_gaussians": int(
            information_blocks.shape[0]
        ),
        "num_training_cameras": int(
            num_training_cameras
        ),
        "estimator_samples_per_camera": int(
            estimator_samples
        ),
        "regularization": float(
            regularization
        ),
        "processed_camera_indices": [
            int(index)
            for index in processed_camera_indices
        ],
        "information_blocks": (
            information_blocks.contiguous()
        ),
        "visibility_counts": (
            visibility_counts.contiguous()
        ),
        "metadata": _json_safe(
            extra_metadata or {}
        ),
    }

    torch.save(
        payload,
        output_path,
    )

    return output_path