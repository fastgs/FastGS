from __future__ import annotations

import gc
import json
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import torch

from arguments import (
    ModelParams,
    PipelineParams,
    get_combined_args,
)
from scene import GaussianModel, Scene
from utils.general_utils import safe_state

from renderer_information import (
    PARAMETER_NAMES,
    accumulate_visible_information_blocks_,
    estimate_candidate_information_blocks,
    save_metadata,
    save_prior_information,
    save_render_image,
)


def _resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float64": torch.float64,
    }

    if name not in mapping:
        raise ValueError(
            "Unsupported accumulation dtype: "
            f"{name}"
        )

    return mapping[name]


def _load_checkpoint(
    checkpoint_path: Path,
    *,
    expected_num_gaussians: int,
    expected_parameter_names: tuple,
    expected_estimator_samples: int,
) -> dict[str, Any] | None:
    """
    Load an unfinished prior accumulation so the computation can resume.
    """
    if not checkpoint_path.exists():
        return None

    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    blocks = payload.get(
        "information_blocks"
    )

    visibility_counts = payload.get(
        "visibility_counts"
    )

    processed_camera_indices = payload.get(
        "processed_camera_indices",
        [],
    )

    if blocks is None or visibility_counts is None:
        raise ValueError(
            "Prior checkpoint is missing required tensors."
        )

    if blocks.shape != (
        expected_num_gaussians,
        10,
        10,
    ):
        raise ValueError(
            "Prior checkpoint has unexpected block shape: "
            f"{tuple(blocks.shape)}"
        )

    if visibility_counts.shape != (
        expected_num_gaussians,
    ):
        raise ValueError(
            "Prior checkpoint has unexpected visibility-count shape."
        )

    saved_parameter_names = tuple(
        payload.get(
            "parameter_names",
            [],
        )
    )

    if saved_parameter_names != tuple(
        expected_parameter_names
    ):
        raise ValueError(
            "Prior checkpoint parameter names do not match "
            "the current implementation."
        )

    saved_samples = int(
        payload.get(
            "estimator_samples_per_camera",
            -1,
        )
    )

    if saved_samples != int(
        expected_estimator_samples
    ):
        raise ValueError(
            "Prior checkpoint was created with a different "
            "number of estimator samples."
        )

    return {
        "information_blocks": blocks,
        "visibility_counts": visibility_counts,
        "processed_camera_indices": [
            int(index)
            for index in processed_camera_indices
        ],
    }


def _save_checkpoint(
    *,
    checkpoint_path: Path,
    information_blocks: torch.Tensor,
    visibility_counts: torch.Tensor,
    processed_camera_indices: list[int],
    estimator_samples: int,
    loaded_iteration: int,
) -> None:
    """
    Save an intermediate accumulation after some training cameras.
    """
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "format_version": 1,
        "parameter_names": list(
            PARAMETER_NAMES
        ),
        "block_size": len(
            PARAMETER_NAMES
        ),
        "num_gaussians": int(
            information_blocks.shape[0]
        ),
        "loaded_iteration": int(
            loaded_iteration
        ),
        "estimator_samples_per_camera": int(
            estimator_samples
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
    }

    torch.save(
        payload,
        checkpoint_path,
    )


def _calculate_prior_summary(
    *,
    information_blocks: torch.Tensor,
    visibility_counts: torch.Tensor,
) -> dict[str, Any]:
    diagonal = torch.diagonal(
        information_blocks,
        dim1=1,
        dim2=2,
    )

    block_traces = diagonal.sum(
        dim=1
    )

    observed_mask = visibility_counts > 0

    num_observed = int(
        observed_mask.sum().item()
    )

    num_gaussians = int(
        information_blocks.shape[0]
    )

    if num_observed > 0:
        observed_traces = block_traces[
            observed_mask
        ]

        mean_observed_trace = float(
            observed_traces.mean().item()
        )

        minimum_observed_trace = float(
            observed_traces.min().item()
        )

        maximum_observed_trace = float(
            observed_traces.max().item()
        )
    else:
        mean_observed_trace = 0.0
        minimum_observed_trace = 0.0
        maximum_observed_trace = 0.0

    summary = {
        "num_gaussians": num_gaussians,
        "num_observed_gaussians": num_observed,
        "num_unobserved_gaussians": (
            num_gaussians - num_observed
        ),
        "observed_ratio": float(
            num_observed
            / max(num_gaussians, 1)
        ),
        "total_trace": float(
            block_traces.sum().item()
        ),
        "mean_trace_all_gaussians": float(
            block_traces.mean().item()
        ),
        "mean_trace_observed_gaussians": (
            mean_observed_trace
        ),
        "minimum_trace_observed_gaussians": (
            minimum_observed_trace
        ),
        "maximum_trace_observed_gaussians": (
            maximum_observed_trace
        ),
        "minimum_visibility_count": int(
            visibility_counts.min().item()
        ),
        "maximum_visibility_count": int(
            visibility_counts.max().item()
        ),
        "mean_visibility_count": float(
            visibility_counts.float()
            .mean()
            .item()
        ),
        "num_never_visible": int(
            (visibility_counts == 0)
            .sum()
            .item()
        ),
        "all_values_finite": bool(
            torch.isfinite(
                information_blocks
            )
            .all()
            .item()
        ),
        "minimum_diagonal": float(
            diagonal.min().item()
        ),
        "maximum_diagonal": float(
            diagonal.max().item()
        ),
    }

    return summary


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Compute FastGS renderer-level prior information "
            "from all existing training cameras."
        )
    )

    model = ModelParams(
        parser,
        sentinel=True,
    )

    pipeline_params = PipelineParams(
        parser
    )

    parser.add_argument(
        "--iteration",
        type=int,
        default=-1,
        help="FastGS model iteration to load.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Output directory for prior information."
        ),
    )

    parser.add_argument(
        "--estimator_samples",
        type=int,
        default=16,
        help=(
            "Number of random Rademacher probes "
            "used for each training camera."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )

    parser.add_argument(
        "--mult",
        type=float,
        default=0.5,
        help="FastGS compact-box multiplier.",
    )

    parser.add_argument(
        "--accumulation_dtype",
        choices=(
            "float32",
            "float64",
        ),
        default="float64",
        help=(
            "CPU dtype used while summing training-camera blocks. "
            "float64 is recommended for numerical stability."
        ),
    )

    parser.add_argument(
        "--regularization",
        type=float,
        default=1e-6,
        help=(
            "Diagonal regularization recorded for later "
            "uncertainty calculations. It is not added during "
            "raw information accumulation."
        ),
    )

    parser.add_argument(
        "--max_train_cameras",
        type=int,
        default=-1,
        help=(
            "Process at most this many training cameras. "
            "Use -1 for all cameras."
        ),
    )

    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=5,
        help=(
            "Save an intermediate checkpoint after this many "
            "newly processed cameras."
        ),
    )

    parser.add_argument(
        "--save_first_render",
        action="store_true",
        help=(
            "Save the predicted RGB render for the first "
            "processed training camera."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Discard an existing checkpoint and recompute "
            "the prior from the beginning."
        ),
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = get_combined_args(
        parser
    )

    safe_state(
        args.quiet
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for FastGS renderer information."
        )

    estimator_samples = int(
        getattr(
            args,
            "estimator_samples",
            16,
        )
    )

    if estimator_samples < 1:
        raise ValueError(
            "--estimator_samples must be at least 1."
        )

    checkpoint_every = int(
        getattr(
            args,
            "checkpoint_every",
            5,
        )
    )

    if checkpoint_every < 1:
        raise ValueError(
            "--checkpoint_every must be at least 1."
        )

    max_train_cameras = int(
        getattr(
            args,
            "max_train_cameras",
            -1,
        )
    )

    accumulation_dtype_name = getattr(
        args,
        "accumulation_dtype",
        "float64",
    )

    accumulation_dtype = _resolve_dtype(
        accumulation_dtype_name
    )

    output_root = Path(
        args.output
    )

    prior_dir = output_root / "prior"

    prior_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        prior_dir
        / "prior_checkpoint.pt"
    )

    prior_path = (
        prior_dir
        / "prior_information.pt"
    )

    metadata_path = (
        prior_dir
        / "prior_metadata.json"
    )

    first_render_path = (
        prior_dir
        / "first_training_render.png"
    )

    dataset = model.extract(
        args
    )

    pipeline = pipeline_params.extract(
        args
    )

    # We need the renderer to receive scales and rotations directly.
    pipeline.compute_cov3D_python = False

    print(
        "Loading FastGS model..."
    )

    gaussians = GaussianModel(
        dataset.sh_degree,
        optimizer_type="default",
    )

    scene = Scene(
        dataset,
        gaussians,
        load_iteration=args.iteration,
        shuffle=False,
    )

    loaded_iteration = int(
        scene.loaded_iter
    )

    training_cameras = list(
        scene.getTrainCameras()
    )

    if max_train_cameras > 0:
        training_cameras = training_cameras[
            :max_train_cameras
        ]

    if len(training_cameras) == 0:
        raise ValueError(
            "FastGS scene contains no training cameras."
        )

    num_gaussians = int(
        gaussians.get_xyz.shape[0]
    )

    print(
        f"Loaded iteration: {loaded_iteration}"
    )

    print(
        f"Number of Gaussians: {num_gaussians}"
    )

    print(
        "Training cameras selected: "
        f"{len(training_cameras)}"
    )

    print(
        "Estimator samples per camera: "
        f"{estimator_samples}"
    )

    print(
        "Prior accumulation dtype: "
        f"{accumulation_dtype_name}"
    )

    background_values = (
        [1.0, 1.0, 1.0]
        if dataset.white_background
        else [0.0, 0.0, 0.0]
    )

    background = torch.tensor(
        background_values,
        dtype=torch.float32,
        device="cuda",
    )

    checkpoint = None

    if (
        checkpoint_path.exists()
        and not args.overwrite
    ):
        print(
            f"Loading prior checkpoint: "
            f"{checkpoint_path}"
        )

        checkpoint = _load_checkpoint(
            checkpoint_path,
            expected_num_gaussians=(
                num_gaussians
            ),
            expected_parameter_names=(
                PARAMETER_NAMES
            ),
            expected_estimator_samples=(
                estimator_samples
            ),
        )

    if checkpoint is None:
        prior_blocks = torch.zeros(
            (
                num_gaussians,
                10,
                10,
            ),
            dtype=accumulation_dtype,
            device="cpu",
        )

        visibility_counts = torch.zeros(
            num_gaussians,
            dtype=torch.int32,
            device="cpu",
        )

        processed_camera_indices = []
    else:
        prior_blocks = checkpoint[
            "information_blocks"
        ].to(
            dtype=accumulation_dtype
        )

        visibility_counts = checkpoint[
            "visibility_counts"
        ].to(
            dtype=torch.int32
        )

        processed_camera_indices = list(
            checkpoint[
                "processed_camera_indices"
            ]
        )

    processed_set = set(
        processed_camera_indices
    )

    newly_processed = 0
    total_start = time.perf_counter()

    for camera_index, camera in enumerate(
        training_cameras
    ):
        if camera_index in processed_set:
            print(
                f"[{camera_index + 1}/"
                f"{len(training_cameras)}] "
                "Skipping already processed camera."
            )

            continue

        print()
        print(
            f"[{camera_index + 1}/"
            f"{len(training_cameras)}] "
            f"Training camera {camera_index}"
        )

        camera_start = time.perf_counter()

        result = (
            estimate_candidate_information_blocks(
                camera=camera,
                gaussians=gaussians,
                pipeline=pipeline,
                background=background,
                mult=float(args.mult),
                estimator_samples=(
                    estimator_samples
                ),
                seed=(
                    int(args.seed)
                    + camera_index * 100003
                ),
                block_dtype=torch.float32,
            )
        )

        accumulate_visible_information_blocks_(
            destination_blocks=prior_blocks,
            visibility_counts=visibility_counts,
            visible_indices=result[
                "visible_indices"
            ],
            visible_blocks=result[
                "information_blocks"
            ],
        )

        if (
            args.save_first_render
            and newly_processed == 0
            and not first_render_path.exists()
        ):
            save_render_image(
                render=result["render"],
                output_path=(
                    first_render_path
                ),
            )

        processed_camera_indices.append(
            camera_index
        )

        processed_set.add(
            camera_index
        )

        newly_processed += 1

        elapsed = (
            time.perf_counter()
            - camera_start
        )

        print(
            "  Visible Gaussians: "
            f"{result['summary']['num_visible_gaussians']}"
        )

        print(
            "  Camera information trace: "
            f"{result['summary']['trace_total']:.6e}"
        )

        print(
            f"  Elapsed: {elapsed:.2f} seconds"
        )

        del result

        gc.collect()
        torch.cuda.empty_cache()

        if (
            newly_processed % checkpoint_every
            == 0
        ):
            print(
                "  Saving prior checkpoint..."
            )

            _save_checkpoint(
                checkpoint_path=checkpoint_path,
                information_blocks=prior_blocks,
                visibility_counts=(
                    visibility_counts
                ),
                processed_camera_indices=(
                    processed_camera_indices
                ),
                estimator_samples=(
                    estimator_samples
                ),
                loaded_iteration=(
                    loaded_iteration
                ),
            )

    # Always save one final checkpoint before writing the final result.
    _save_checkpoint(
        checkpoint_path=checkpoint_path,
        information_blocks=prior_blocks,
        visibility_counts=visibility_counts,
        processed_camera_indices=(
            processed_camera_indices
        ),
        estimator_samples=(
            estimator_samples
        ),
        loaded_iteration=(
            loaded_iteration
        ),
    )

    summary = _calculate_prior_summary(
        information_blocks=prior_blocks,
        visibility_counts=visibility_counts,
    )

    if not summary["all_values_finite"]:
        raise RuntimeError(
            "Prior information contains non-finite values."
        )

    if summary["minimum_diagonal"] < -1e-6:
        raise RuntimeError(
            "Prior information contains a materially negative "
            "diagonal value."
        )

    total_elapsed = (
        time.perf_counter()
        - total_start
    )

    summary[
        "elapsed_seconds"
    ] = float(total_elapsed)

    summary[
        "num_processed_training_cameras"
    ] = int(
        len(processed_camera_indices)
    )

    output_path = save_prior_information(
        information_blocks=prior_blocks,
        visibility_counts=visibility_counts,
        parameter_names=PARAMETER_NAMES,
        num_training_cameras=len(
            processed_camera_indices
        ),
        estimator_samples=(
            estimator_samples
        ),
        regularization=float(
            args.regularization
        ),
        processed_camera_indices=(
            processed_camera_indices
        ),
        output_path=prior_path,
        extra_metadata={
            "model_path": dataset.model_path,
            "source_path": dataset.source_path,
            "loaded_iteration": (
                loaded_iteration
            ),
            "mult": float(
                args.mult
            ),
            "accumulation_dtype": (
                accumulation_dtype_name
            ),
            "summary": summary,
        },
    )

    metadata = {
        "format_version": 1,
        "description": (
            "FastGS renderer-level prior information "
            "from existing training cameras."
        ),
        "model_path": dataset.model_path,
        "source_path": dataset.source_path,
        "loaded_iteration": (
            loaded_iteration
        ),
        "num_gaussians": (
            num_gaussians
        ),
        "parameter_names": list(
            PARAMETER_NAMES
        ),
        "block_size": len(
            PARAMETER_NAMES
        ),
        "approximation": (
            "per-Gaussian 10x10 block diagonal"
        ),
        "estimator": (
            "Rademacher random-projection "
            "outer-product estimator"
        ),
        "estimator_samples_per_camera": (
            estimator_samples
        ),
        "regularization_for_later_scoring": (
            float(args.regularization)
        ),
        "accumulation_dtype": (
            accumulation_dtype_name
        ),
        "processed_camera_indices": (
            processed_camera_indices
        ),
        "prior_information_path": str(
            output_path
        ),
        "checkpoint_path": str(
            checkpoint_path
        ),
        "summary": summary,
    }

    save_metadata(
        metadata=metadata,
        output_path=metadata_path,
    )

    print()
    print(
        "Prior information computation completed."
    )

    print(
        "Processed training cameras: "
        f"{len(processed_camera_indices)}"
    )

    print(
        "Observed Gaussians: "
        f"{summary['num_observed_gaussians']}"
    )

    print(
        "Never-visible Gaussians: "
        f"{summary['num_never_visible']}"
    )

    print(
        "Total prior trace: "
        f"{summary['total_trace']:.6e}"
    )

    print(
        f"Elapsed: {total_elapsed:.2f} seconds"
    )

    print(
        f"Prior saved to: {output_path}"
    )

    print(
        f"Metadata saved to: {metadata_path}"
    )


if __name__ == "__main__":
    main()