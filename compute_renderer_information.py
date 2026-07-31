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
from gaussian_renderer import GaussianModel
from scene import Scene
from utils.general_utils import safe_state

from renderer_information import (
    PARAMETER_NAMES,
    build_candidate_camera,
    estimate_candidate_information_blocks,
    load_candidate_payload,
    load_colmap_intrinsics,
    save_candidate_information,
    save_metadata,
    save_render_image,
    select_candidates,
    validate_candidate_alignment,
)


def _resolve_block_dtype(
    name: str,
) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
    }

    if name not in mapping:
        raise ValueError(
            f"Unsupported block dtype: {name}"
        )

    return mapping[name]


def _load_existing_summary(
    metadata_path: Path,
) -> list[dict[str, Any]]:
    if not metadata_path.exists():
        return []

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    candidates = payload.get(
        "processed_candidates",
        []
    )

    if not isinstance(candidates, list):
        return []

    return candidates


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Compute renderer-level per-Gaussian 10x10 "
            "information blocks for FastGS candidate cameras."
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
        "--candidates",
        required=True,
        help="Path to planner outputs/candidates.json.",
    )

    parser.add_argument(
        "--colmap_poses",
        required=True,
        help="Path to planner outputs/colmap_poses.json.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for renderer information.",
    )

    parser.add_argument(
        "--candidate_id",
        type=int,
        default=None,
        help=(
            "Process only one candidate. Omit to process all."
        ),
    )

    parser.add_argument(
        "--max_candidates",
        type=int,
        default=None,
        help=(
            "Optional maximum number of candidates to process."
        ),
    )

    parser.add_argument(
        "--estimator_samples",
        type=int,
        default=16,
        help=(
            "Number of Rademacher probes used for each "
            "per-Gaussian information block."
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
        "--block_dtype",
        choices=("float32", "float16"),
        default="float32",
        help=(
            "Storage/accumulation dtype for information blocks."
        ),
    )

    parser.add_argument(
        "--save_renders",
        action="store_true",
        help="Save predicted RGB image for each candidate.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute candidates whose .pt output already exists.",
    )

    parser.add_argument(
        "--minimum_alignment",
        type=float,
        default=0.5,
        help=(
            "Minimum dot product between candidate +Z and "
            "direction towards its look-at target."
        ),
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = get_combined_args(parser)

    safe_state(args.quiet)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for FastGS renderer information."
        )

    if args.estimator_samples < 1:
        raise ValueError(
            "--estimator_samples must be at least 1."
        )

    output_root = Path(args.output)
    blocks_dir = output_root / "candidates"
    renders_dir = output_root / "renders"
    metadata_path = output_root / "metadata.json"

    blocks_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.save_renders:
        renders_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    dataset = model.extract(args)
    pipeline = pipeline_params.extract(args)

    # Required so raw scaling and rotation paths remain available
    # through the differentiable rasterizer.
    pipeline.compute_cov3D_python = False

    print("Loading FastGS model...")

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

    loaded_iteration = scene.loaded_iter

    print(
        f"Loaded iteration: {loaded_iteration}"
    )
    print(
        f"Number of Gaussians: "
        f"{gaussians.get_xyz.shape[0]}"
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

    candidates_payload = load_candidate_payload(
        args.candidates
    )

    intrinsics = load_colmap_intrinsics(
        args.colmap_poses
    )

    selected_candidates = select_candidates(
        candidates_payload=candidates_payload,
        candidate_id=(
            None
            if getattr(args, "candidate_id", -1) < 0
            else getattr(args, "candidate_id")
        ),
        max_candidates=getattr(args, "max_candidates", None),
    )

    block_dtype = _resolve_block_dtype(
        args.block_dtype
    )

    existing_summaries = {
        int(item["candidate_id"]): item
        for item in _load_existing_summary(
            metadata_path
        )
        if "candidate_id" in item
    }

    print(
        f"Candidates selected: "
        f"{len(selected_candidates)}"
    )
    print(
        f"Estimator samples per candidate: "
        f"{args.estimator_samples}"
    )
    print(
        f"Block parameter count: "
        f"{len(PARAMETER_NAMES)}"
    )
    print(
        f"Block dtype: {args.block_dtype}"
    )

    total_start = time.perf_counter()

    for selection_index, candidate in enumerate(
        selected_candidates,
        start=1,
    ):
        candidate_id = int(
            candidate["candidate_id"]
        )

        block_path = (
            blocks_dir
            / f"candidate_{candidate_id:04d}.pt"
        )

        render_path = (
            renders_dir
            / f"candidate_{candidate_id:04d}.png"
        )

        if (
            block_path.exists()
            and not args.overwrite
        ):
            print(
                f"[{selection_index}/"
                f"{len(selected_candidates)}] "
                f"Skipping candidate {candidate_id}: "
                "output already exists."
            )
            continue

        print()
        print(
            f"[{selection_index}/"
            f"{len(selected_candidates)}] "
            f"Candidate {candidate_id}"
        )

        alignment = validate_candidate_alignment(
            candidate=candidate,
            candidates_payload=candidates_payload,
            minimum_alignment=args.minimum_alignment,
        )

        if alignment is None:
            print(
                "  Forward alignment: unavailable "
                "(no look-at target found)"
            )
        else:
            print(
                f"  Forward alignment: "
                f"{alignment:.6f}"
            )

        camera = build_candidate_camera(
            candidate=candidate,
            intrinsics=intrinsics,
            data_device=dataset.data_device,
        )

        candidate_start = time.perf_counter()

        result = estimate_candidate_information_blocks(
            camera=camera,
            gaussians=gaussians,
            pipeline=pipeline,
            background=background,
            mult=float(args.mult),
            estimator_samples=int(
                args.estimator_samples
            ),
            seed=(
                int(args.seed)
                + candidate_id * 100003
            ),
            block_dtype=block_dtype,
        )

        elapsed = (
            time.perf_counter()
            - candidate_start
        )

        result["summary"]["elapsed_seconds"] = (
            float(elapsed)
        )

        output_path = save_candidate_information(
            candidate_id=candidate_id,
            visible_indices=result[
                "visible_indices"
            ],
            information_blocks=result[
                "information_blocks"
            ],
            summary=result["summary"],
            output_path=block_path,
            parameter_names=PARAMETER_NAMES,
            c2w=candidate["c2w"],
            alignment=alignment,
        )

        if args.save_renders:
            save_render_image(
                render=result["render"],
                output_path=render_path,
            )

        summary_entry = {
            "candidate_id": candidate_id,
            "output": str(output_path),
            "render": (
                str(render_path)
                if args.save_renders
                else None
            ),
            "forward_alignment": alignment,
            **result["summary"],
        }

        existing_summaries[
            candidate_id
        ] = summary_entry

        metadata = {
            "format_version": 1,
            "description": (
                "FastGS renderer-level per-Gaussian "
                "block-diagonal information."
            ),
            "model_path": dataset.model_path,
            "source_path": dataset.source_path,
            "loaded_iteration": loaded_iteration,
            "num_gaussians": int(
                gaussians.get_xyz.shape[0]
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
            "estimator_samples": int(
                args.estimator_samples
            ),
            "block_dtype": args.block_dtype,
            "mult": float(args.mult),
            "intrinsics": intrinsics,
            "candidates_path": str(
                Path(args.candidates).resolve()
            ),
            "colmap_poses_path": str(
                Path(args.colmap_poses).resolve()
            ),
            "processed_candidates": [
                existing_summaries[key]
                for key in sorted(
                    existing_summaries
                )
            ],
        }

        save_metadata(
            metadata=metadata,
            output_path=metadata_path,
        )

        print(
            f"  Visible Gaussians: "
            f"{result['summary']['num_visible_gaussians']}"
        )
        print(
            f"  Visibility ratio: "
            f"{result['summary']['visibility_ratio']:.4f}"
        )
        print(
            f"  Block tensor: "
            f"{result['summary']['block_shape']}"
        )
        print(
            f"  Total block trace: "
            f"{result['summary']['trace_total']:.6e}"
        )
        print(
            f"  Elapsed: {elapsed:.2f} seconds"
        )
        print(
            f"  Saved: {output_path}"
        )

        del camera
        del result

        gc.collect()
        torch.cuda.empty_cache()

    total_elapsed = (
        time.perf_counter()
        - total_start
    )

    print()
    print(
        "Renderer information computation completed."
    )
    print(
        f"Total elapsed: {total_elapsed:.2f} seconds"
    )
    print(
        f"Output directory: {output_root}"
    )
    print(
        f"Metadata: {metadata_path}"
    )


if __name__ == "__main__":
    main()