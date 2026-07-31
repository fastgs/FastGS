from __future__ import print_function

import argparse
import glob
import json
import os
import time

import torch


def load_torch_file(path):
    """
    Load a PyTorch file onto CPU.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            "File not found: {}".format(path)
        )

    return torch.load(
        path,
        map_location="cpu",
    )


def validate_prior(payload):
    """
    Validate the saved prior-information payload.

    Returns:
        Prior information blocks with shape [N, 10, 10].
    """
    required = {
        "information_blocks",
        "visibility_counts",
        "parameter_names",
        "num_training_cameras",
    }

    missing = required - set(payload.keys())

    if missing:
        raise ValueError(
            "Prior file is missing fields: {}".format(
                sorted(missing)
            )
        )

    blocks = payload["information_blocks"]

    if not isinstance(blocks, torch.Tensor):
        raise ValueError(
            "Prior information_blocks must be a torch.Tensor."
        )

    if blocks.ndim != 3:
        raise ValueError(
            "Prior information_blocks must have shape [N, B, B]."
        )

    if blocks.shape[1] != blocks.shape[2]:
        raise ValueError(
            "Prior information blocks must be square."
        )

    block_size = int(blocks.shape[1])

    if block_size != 10:
        raise ValueError(
            "Expected 10x10 prior blocks, received {}x{}.".format(
                block_size,
                block_size,
            )
        )

    if not torch.isfinite(blocks).all().item():
        raise ValueError(
            "Prior information contains non-finite values."
        )

    parameter_names = tuple(
        payload["parameter_names"]
    )

    if len(parameter_names) != block_size:
        raise ValueError(
            "Prior parameter_names length does not match block size."
        )

    return blocks


def discover_candidate_files(candidates_dir):
    """
    Find all candidate information files.
    """
    pattern = os.path.join(
        candidates_dir,
        "candidate_*.pt",
    )

    paths = sorted(
        glob.glob(pattern)
    )

    if not paths:
        raise FileNotFoundError(
            "No candidate_*.pt files found in: {}".format(
                candidates_dir
            )
        )

    return paths


def resolve_device(name):
    """
    Resolve CPU or CUDA scoring device.
    """
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable."
            )

        return torch.device("cuda")

    return torch.device("cpu")


def resolve_dtype(name):
    """
    Resolve scoring precision.
    """
    if name == "float32":
        return torch.float32

    if name == "float64":
        return torch.float64

    raise ValueError(
        "Unsupported score dtype: {}".format(name)
    )


def compute_metrics_for_blocks(
    blocks,
    regularization,
    batch_size,
    device,
    dtype,
    fixed_lambdas=None,
):
    """
    Calculate uncertainty and information metrics for information blocks.

    For each block F, the method:

        1. Symmetrises F.
        2. Computes its eigenvalues.
        3. Clamps tiny negative eigenvalues to zero.
        4. Adds diagonal regularisation.
        5. Computes:

           T uncertainty = trace((F + lambda I)^-1)

           D information = logdet(F + lambda I)

    Args:
        blocks:
            Tensor with shape [N, B, B].

        regularization:
            Relative regularisation coefficient used when fixed_lambdas
            is not provided.

        batch_size:
            Number of blocks processed in one eigendecomposition batch.

        device:
            CPU or CUDA.

        dtype:
            float32 or float64.

        fixed_lambdas:
            Optional per-block regularisers. When supplied, these values
            are used for both the prior and posterior calculation so the
            comparison is mathematically consistent.

    Returns:
        Dictionary containing per-block T uncertainty, D information,
        regularisers, and the minimum uncorrected eigenvalue.
    """
    if blocks.ndim != 3:
        raise ValueError(
            "blocks must have shape [N, B, B]."
        )

    if blocks.shape[1] != blocks.shape[2]:
        raise ValueError(
            "blocks must be square."
        )

    num_blocks = int(
        blocks.shape[0]
    )

    if num_blocks == 0:
        raise ValueError(
            "No information blocks were supplied."
        )

    if batch_size < 1:
        raise ValueError(
            "batch_size must be at least 1."
        )

    if fixed_lambdas is not None:
        if fixed_lambdas.ndim != 1:
            raise ValueError(
                "fixed_lambdas must have shape [N]."
            )

        if fixed_lambdas.shape[0] != num_blocks:
            raise ValueError(
                "fixed_lambdas length does not match the "
                "number of blocks."
            )

    t_uncertainty = torch.empty(
        num_blocks,
        dtype=torch.float64,
        device="cpu",
    )

    d_information = torch.empty(
        num_blocks,
        dtype=torch.float64,
        device="cpu",
    )

    output_lambdas = torch.empty(
        num_blocks,
        dtype=torch.float64,
        device="cpu",
    )

    minimum_raw_eigenvalue = float("inf")

    for start in range(
        0,
        num_blocks,
        batch_size,
    ):
        end = min(
            start + batch_size,
            num_blocks,
        )

        batch = blocks[start:end].to(
            device=device,
            dtype=dtype,
            non_blocking=True,
        )

        # Remove small asymmetries caused by floating-point accumulation.
        batch = 0.5 * (
            batch
            + batch.transpose(1, 2)
        )

        eigenvalues = torch.linalg.eigvalsh(
            batch
        )

        batch_minimum = float(
            eigenvalues.min().item()
        )

        minimum_raw_eigenvalue = min(
            minimum_raw_eigenvalue,
            batch_minimum,
        )

        # J^T J is theoretically positive semidefinite.
        # Small negative values are numerical/stochastic error.
        eigenvalues = torch.clamp(
            eigenvalues,
            min=0.0,
        )

        if fixed_lambdas is None:
            block_scale = eigenvalues.mean(
                dim=1
            )

            lambdas = (
                float(regularization)
                * (block_scale + 1.0)
            )
        else:
            lambdas = fixed_lambdas[
                start:end
            ].to(
                device=device,
                dtype=dtype,
                non_blocking=True,
            )

        regularized_eigenvalues = (
            eigenvalues
            + lambdas.unsqueeze(1)
        )

        if (
            regularized_eigenvalues <= 0
        ).any().item():
            raise RuntimeError(
                "A non-positive regularized eigenvalue "
                "was encountered."
            )

        batch_t_uncertainty = (
            1.0 / regularized_eigenvalues
        ).sum(dim=1)

        batch_d_information = torch.log(
            regularized_eigenvalues
        ).sum(dim=1)

        t_uncertainty[start:end] = (
            batch_t_uncertainty
            .detach()
            .double()
            .cpu()
        )

        d_information[start:end] = (
            batch_d_information
            .detach()
            .double()
            .cpu()
        )

        output_lambdas[start:end] = (
            lambdas
            .detach()
            .double()
            .cpu()
        )

        del batch
        del eigenvalues
        del regularized_eigenvalues
        if fixed_lambdas is None:
            del block_scale
        del batch_t_uncertainty
        del batch_d_information
        del lambdas

    return {
        "t_uncertainty": t_uncertainty,
        "d_information": d_information,
        "lambdas": output_lambdas,
        "minimum_raw_eigenvalue": (
            minimum_raw_eigenvalue
        ),
    }


def validate_candidate_payload(
    payload,
    prior_num_gaussians,
    expected_parameter_names,
):
    """
    Validate one sparse candidate-information file.

    Returns:
        visible_indices:
            Global Gaussian indices, shape [V].

        information_blocks:
            Candidate blocks, shape [V, 10, 10].
    """
    required = {
        "candidate_id",
        "visible_indices",
        "information_blocks",
        "parameter_names",
    }

    missing = required - set(payload.keys())

    if missing:
        raise ValueError(
            "Candidate file is missing fields: {}".format(
                sorted(missing)
            )
        )

    indices = payload[
        "visible_indices"
    ].long()

    blocks = payload[
        "information_blocks"
    ]

    if not isinstance(indices, torch.Tensor):
        raise ValueError(
            "visible_indices must be a torch.Tensor."
        )

    if not isinstance(blocks, torch.Tensor):
        raise ValueError(
            "information_blocks must be a torch.Tensor."
        )

    if indices.ndim != 1:
        raise ValueError(
            "visible_indices must have shape [V]."
        )

    if blocks.ndim != 3:
        raise ValueError(
            "Candidate information_blocks must have shape "
            "[V, 10, 10]."
        )

    if tuple(blocks.shape[1:]) != (10, 10):
        raise ValueError(
            "Candidate blocks must have shape [V, 10, 10]."
        )

    if int(blocks.shape[0]) != int(
        indices.shape[0]
    ):
        raise ValueError(
            "Candidate indices and blocks have different lengths."
        )

    if indices.numel() == 0:
        raise ValueError(
            "Candidate has no visible Gaussians."
        )

    if indices.min().item() < 0:
        raise ValueError(
            "Candidate contains a negative Gaussian index."
        )

    if (
        indices.max().item()
        >= prior_num_gaussians
    ):
        raise ValueError(
            "Candidate contains an out-of-range Gaussian index."
        )

    candidate_parameter_names = tuple(
        payload["parameter_names"]
    )

    if candidate_parameter_names != tuple(
        expected_parameter_names
    ):
        raise ValueError(
            "Candidate parameter ordering does not match the prior.\n"
            "Prior: {}\n"
            "Candidate: {}".format(
                tuple(expected_parameter_names),
                candidate_parameter_names,
            )
        )

    if not torch.isfinite(blocks).all().item():
        raise ValueError(
            "Candidate information contains non-finite values."
        )

    # Candidate generation should produce unique global indices.
    if (
        torch.unique(indices).numel()
        != indices.numel()
    ):
        raise ValueError(
            "Candidate visible_indices contains duplicate entries."
        )

    return indices, blocks


def score_candidate(
    candidate_path,
    prior_blocks,
    prior_t_uncertainty,
    prior_d_information,
    prior_lambdas,
    expected_parameter_names,
    batch_size,
    device,
    dtype,
):
    """
    Score one candidate against the current prior.

    T-optimal gain:
        Sum of prior variance minus posterior variance.

    D-optimal gain:
        Sum of posterior log-information minus prior log-information.
    """
    payload = load_torch_file(
        candidate_path
    )

    indices, candidate_blocks = (
        validate_candidate_payload(
            payload=payload,
            prior_num_gaussians=int(
                prior_blocks.shape[0]
            ),
            expected_parameter_names=(
                expected_parameter_names
            ),
        )
    )

    prior_visible_blocks = (
        prior_blocks.index_select(
            0,
            indices,
        )
    )

    candidate_blocks = candidate_blocks.to(
        dtype=prior_visible_blocks.dtype
    )

    posterior_blocks = (
        prior_visible_blocks
        + candidate_blocks
    )

    # Use the same regulariser for prior and posterior comparison.
    visible_lambdas = (
        prior_lambdas.index_select(
            0,
            indices,
        )
    )

    posterior_metrics = (
        compute_metrics_for_blocks(
            blocks=posterior_blocks,
            regularization=0.0,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            fixed_lambdas=visible_lambdas,
        )
    )

    prior_t = (
        prior_t_uncertainty.index_select(
            0,
            indices,
        )
    )

    prior_d = (
        prior_d_information.index_select(
            0,
            indices,
        )
    )

    t_per_gaussian = (
        prior_t
        - posterior_metrics[
            "t_uncertainty"
        ]
    )

    d_per_gaussian = (
        posterior_metrics[
            "d_information"
        ]
        - prior_d
    )

    # Tiny negative gains can arise from numerical precision.
    materially_negative_t = int(
        (
            t_per_gaussian < -1e-6
        ).sum().item()
    )

    materially_negative_d = int(
        (
            d_per_gaussian < -1e-6
        ).sum().item()
    )

    t_gain = float(
        t_per_gaussian.sum().item()
    )

    d_gain = float(
        d_per_gaussian.sum().item()
    )

    summary = payload.get(
        "summary",
        {},
    )

    result = {
        "candidate_id": int(
            payload["candidate_id"]
        ),
        "candidate_file": os.path.abspath(
            candidate_path
        ),
        "num_visible_gaussians": int(
            indices.numel()
        ),
        "t_opt_gain": t_gain,
        "d_opt_gain": d_gain,
        "candidate_trace": float(
            summary.get(
                "trace_total",
                0.0,
            )
        ),
        "forward_alignment": payload.get(
            "camera",
            {},
        ).get(
            "forward_alignment",
            None,
        ),
        "minimum_posterior_raw_eigenvalue": float(
            posterior_metrics[
                "minimum_raw_eigenvalue"
            ]
        ),
        "num_negative_t_gain_blocks": (
            materially_negative_t
        ),
        "num_negative_d_gain_blocks": (
            materially_negative_d
        ),
    }

    del payload
    del indices
    del candidate_blocks
    del prior_visible_blocks
    del posterior_blocks
    del visible_lambdas
    del posterior_metrics
    del prior_t
    del prior_d
    del t_per_gaussian
    del d_per_gaussian

    return result


def add_candidate_to_prior_(
    candidate_path,
    prior_blocks,
    prior_t_uncertainty,
    prior_d_information,
    prior_lambdas,
    expected_parameter_names,
    regularization,
    batch_size,
    device,
    dtype,
):
    """
    Add a chosen candidate to the current prior in place.

    Only Gaussian blocks visible in the selected candidate are updated.
    Their uncertainty, log-information, and regularisers are then
    recomputed for the next greedy selection step.
    """
    payload = load_torch_file(
        candidate_path
    )

    indices, candidate_blocks = (
        validate_candidate_payload(
            payload=payload,
            prior_num_gaussians=int(
                prior_blocks.shape[0]
            ),
            expected_parameter_names=(
                expected_parameter_names
            ),
        )
    )

    current_visible_prior = (
        prior_blocks.index_select(
            0,
            indices,
        )
    )

    updated_blocks = (
        current_visible_prior
        + candidate_blocks.to(
            dtype=prior_blocks.dtype
        )
    )

    prior_blocks.index_copy_(
        0,
        indices,
        updated_blocks,
    )

    # Since the current prior has changed, recalculate the per-block
    # regularisers and metrics for these affected Gaussian blocks.
    updated_metrics = (
        compute_metrics_for_blocks(
            blocks=updated_blocks,
            regularization=regularization,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            fixed_lambdas=None,
        )
    )

    prior_t_uncertainty.index_copy_(
        0,
        indices,
        updated_metrics[
            "t_uncertainty"
        ],
    )

    prior_d_information.index_copy_(
        0,
        indices,
        updated_metrics[
            "d_information"
        ],
    )

    prior_lambdas.index_copy_(
        0,
        indices,
        updated_metrics[
            "lambdas"
        ],
    )

    del payload
    del candidate_blocks
    del current_visible_prior
    del updated_blocks
    del updated_metrics

    return indices


def ranked_entries(
    results,
    objective,
):
    """
    Convert independent candidate results into an ordered ranking.
    """
    if objective == "t":
        score_key = "t_opt_gain"
        objective_name = "t_optimal"
    elif objective == "d":
        score_key = "d_opt_gain"
        objective_name = "d_optimal"
    else:
        raise ValueError(
            "Unknown objective: {}".format(
                objective
            )
        )

    ordered = sorted(
        results,
        key=lambda item: item[score_key],
        reverse=True,
    )

    entries = []

    for rank, item in enumerate(
        ordered,
        start=1,
    ):
        entry = dict(item)

        entry["rank"] = int(rank)
        entry["objective"] = objective_name
        entry["information_gain"] = float(
            item[score_key]
        )

        # Compatibility with the existing Viser viewer.
        entry["fisher_score"] = float(
            item[score_key]
        )

        entries.append(entry)

    return entries


def greedy_select(
    objective,
    top_k,
    candidate_paths,
    original_prior_blocks,
    original_prior_t,
    original_prior_d,
    original_prior_lambdas,
    expected_parameter_names,
    regularization,
    batch_size,
    device,
    dtype,
):
    """
    Select multiple candidates greedily.

    At every step:

        1. Score all remaining candidates against the current prior.
        2. Select the best candidate.
        3. Add its information to the prior.
        4. Rescore the remaining candidates at the next step.
    """
    if objective not in ("t", "d"):
        raise ValueError(
            "objective must be either 't' or 'd'."
        )

    current_prior_blocks = (
        original_prior_blocks.clone()
    )

    current_prior_t = (
        original_prior_t.clone()
    )

    current_prior_d = (
        original_prior_d.clone()
    )

    current_lambdas = (
        original_prior_lambdas.clone()
    )

    remaining = list(
        candidate_paths
    )

    selections = []

    for step in range(top_k):
        if not remaining:
            break

        print(
            "\nGreedy {} step {}/{}".format(
                objective.upper(),
                step + 1,
                top_k,
            )
        )

        step_results = []

        for index, candidate_path in enumerate(
            remaining,
            start=1,
        ):
            result = score_candidate(
                candidate_path=candidate_path,
                prior_blocks=current_prior_blocks,
                prior_t_uncertainty=(
                    current_prior_t
                ),
                prior_d_information=(
                    current_prior_d
                ),
                prior_lambdas=current_lambdas,
                expected_parameter_names=(
                    expected_parameter_names
                ),
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )

            step_results.append(result)

            print(
                "  [{}/{}] candidate {:02d}: "
                "T={:.6e}, D={:.6e}".format(
                    index,
                    len(remaining),
                    result["candidate_id"],
                    result["t_opt_gain"],
                    result["d_opt_gain"],
                )
            )

        score_key = (
            "t_opt_gain"
            if objective == "t"
            else "d_opt_gain"
        )

        best = max(
            step_results,
            key=lambda item: item[
                score_key
            ],
        )

        best_path = best[
            "candidate_file"
        ]

        add_candidate_to_prior_(
            candidate_path=best_path,
            prior_blocks=current_prior_blocks,
            prior_t_uncertainty=(
                current_prior_t
            ),
            prior_d_information=(
                current_prior_d
            ),
            prior_lambdas=current_lambdas,
            expected_parameter_names=(
                expected_parameter_names
            ),
            regularization=regularization,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

        selection = dict(best)

        selection["selection_step"] = (
            step + 1
        )

        selection["rank"] = (
            step + 1
        )

        selection["objective"] = (
            "t_optimal"
            if objective == "t"
            else "d_optimal"
        )

        selection["information_gain"] = float(
            best[score_key]
        )

        selection["fisher_score"] = float(
            best[score_key]
        )

        selections.append(
            selection
        )

        remaining = [
            path
            for path in remaining
            if os.path.abspath(path)
            != os.path.abspath(best_path)
        ]

        print(
            "Selected candidate {} with {} gain {:.6e}".format(
                best["candidate_id"],
                objective.upper(),
                best[score_key],
            )
        )

    return selections


def save_json(
    payload,
    path,
):
    """
    Save a JSON result file.
    """
    directory = os.path.dirname(
        path
    )

    if directory:
        os.makedirs(
            directory,
            exist_ok=True,
        )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Rank FastGS candidate views using posterior "
            "renderer-information gain."
        )
    )

    parser.add_argument(
        "--prior",
        required=True,
        help=(
            "Path to prior_information.pt."
        ),
    )

    parser.add_argument(
        "--candidates_dir",
        required=True,
        help=(
            "Directory containing candidate_*.pt files."
        ),
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        help=(
            "Directory for ranking JSON files."
        ),
    )

    parser.add_argument(
        "--regularization",
        type=float,
        default=1e-6,
        help=(
            "Relative block regularization coefficient."
        ),
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8192,
        help=(
            "Number of 10x10 blocks processed per batch."
        ),
    )

    parser.add_argument(
        "--device",
        choices=(
            "cpu",
            "cuda",
        ),
        default="cuda",
    )

    parser.add_argument(
        "--score_dtype",
        choices=(
            "float32",
            "float64",
        ),
        default="float64",
    )

    parser.add_argument(
        "--greedy_top_k",
        type=int,
        default=10,
        help=(
            "Number of greedily selected views per objective. "
            "Use 0 to disable greedy selection."
        ),
    )

    args = parser.parse_args()

    if args.regularization <= 0:
        raise ValueError(
            "--regularization must be greater than zero."
        )

    if args.batch_size < 1:
        raise ValueError(
            "--batch_size must be at least 1."
        )

    if args.greedy_top_k < 0:
        raise ValueError(
            "--greedy_top_k cannot be negative."
        )

    device = resolve_device(
        args.device
    )

    dtype = resolve_dtype(
        args.score_dtype
    )

    os.makedirs(
        args.output_dir,
        exist_ok=True,
    )

    print(
        "Loading prior information..."
    )

    prior_payload = load_torch_file(
        args.prior
    )

    prior_blocks = validate_prior(
        prior_payload
    ).double()

    parameter_names = tuple(
        prior_payload[
            "parameter_names"
        ]
    )

    candidate_paths = discover_candidate_files(
        args.candidates_dir
    )

    print(
        "Prior blocks: {}".format(
            tuple(prior_blocks.shape)
        )
    )

    print(
        "Training cameras: {}".format(
            prior_payload[
                "num_training_cameras"
            ]
        )
    )

    print(
        "Candidates found: {}".format(
            len(candidate_paths)
        )
    )

    print(
        "Parameters: {}".format(
            parameter_names
        )
    )

    print(
        "Scoring device: {}".format(
            device
        )
    )

    print(
        "Scoring dtype: {}".format(
            dtype
        )
    )

    print(
        "\nComputing regularized prior metrics..."
    )

    start_time = time.time()

    prior_metrics = compute_metrics_for_blocks(
        blocks=prior_blocks,
        regularization=(
            args.regularization
        ),
        batch_size=args.batch_size,
        device=device,
        dtype=dtype,
        fixed_lambdas=None,
    )

    prior_t = prior_metrics[
        "t_uncertainty"
    ]

    prior_d = prior_metrics[
        "d_information"
    ]

    prior_lambdas = prior_metrics[
        "lambdas"
    ]

    print(
        "Minimum prior raw eigenvalue: {:.6e}".format(
            prior_metrics[
                "minimum_raw_eigenvalue"
            ]
        )
    )

    print(
        "\nScoring all candidates against the fixed prior..."
    )

    independent_results = []

    for index, candidate_path in enumerate(
        candidate_paths,
        start=1,
    ):
        result = score_candidate(
            candidate_path=candidate_path,
            prior_blocks=prior_blocks,
            prior_t_uncertainty=prior_t,
            prior_d_information=prior_d,
            prior_lambdas=prior_lambdas,
            expected_parameter_names=(
                parameter_names
            ),
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
        )

        independent_results.append(
            result
        )

        print(
            "[{}/{}] candidate {:02d}: "
            "T gain={:.6e}, D gain={:.6e}, visible={}".format(
                index,
                len(candidate_paths),
                result["candidate_id"],
                result["t_opt_gain"],
                result["d_opt_gain"],
                result[
                    "num_visible_gaussians"
                ],
            )
        )

    t_ranking = ranked_entries(
        independent_results,
        objective="t",
    )

    d_ranking = ranked_entries(
        independent_results,
        objective="d",
    )

    independent_elapsed = (
        time.time()
        - start_time
    )

    combined_output = {
        "format_version": 1,
        "description": (
            "Posterior information-gain ranking using "
            "FastGS per-Gaussian 10x10 information blocks."
        ),
        "prior_path": os.path.abspath(
            args.prior
        ),
        "candidates_dir": os.path.abspath(
            args.candidates_dir
        ),
        "num_training_cameras": int(
            prior_payload[
                "num_training_cameras"
            ]
        ),
        "num_candidates": len(
            candidate_paths
        ),
        "parameter_names": list(
            parameter_names
        ),
        "block_size": 10,
        "regularization": float(
            args.regularization
        ),
        "scoring_device": str(
            device
        ),
        "score_dtype": str(
            dtype
        ),
        "independent_scoring_elapsed_seconds": float(
            independent_elapsed
        ),
        "t_optimal_ranking": (
            t_ranking
        ),
        "d_optimal_ranking": (
            d_ranking
        ),
    }

    save_json(
        combined_output,
        os.path.join(
            args.output_dir,
            "information_gain_rankings.json",
        ),
    )

    save_json(
        {
            "ranking_method": (
                "renderer_t_optimal_gain"
            ),
            "ranked_candidates": (
                t_ranking
            ),
        },
        os.path.join(
            args.output_dir,
            "t_optimal_ranked_candidates.json",
        ),
    )

    save_json(
        {
            "ranking_method": (
                "renderer_d_optimal_gain"
            ),
            "ranked_candidates": (
                d_ranking
            ),
        },
        os.path.join(
            args.output_dir,
            "d_optimal_ranked_candidates.json",
        ),
    )

    if args.greedy_top_k > 0:
        greedy_k = min(
            args.greedy_top_k,
            len(candidate_paths),
        )

        t_greedy = greedy_select(
            objective="t",
            top_k=greedy_k,
            candidate_paths=(
                candidate_paths
            ),
            original_prior_blocks=(
                prior_blocks
            ),
            original_prior_t=(
                prior_t
            ),
            original_prior_d=(
                prior_d
            ),
            original_prior_lambdas=(
                prior_lambdas
            ),
            expected_parameter_names=(
                parameter_names
            ),
            regularization=(
                args.regularization
            ),
            batch_size=(
                args.batch_size
            ),
            device=device,
            dtype=dtype,
        )

        save_json(
            {
                "selection_method": (
                    "greedy_renderer_t_optimal_gain"
                ),
                "ranked_candidates": (
                    t_greedy
                ),
                "selected_candidates": (
                    t_greedy
                ),
            },
            os.path.join(
                args.output_dir,
                "t_optimal_greedy_candidates.json",
            ),
        )

        d_greedy = greedy_select(
            objective="d",
            top_k=greedy_k,
            candidate_paths=(
                candidate_paths
            ),
            original_prior_blocks=(
                prior_blocks
            ),
            original_prior_t=(
                prior_t
            ),
            original_prior_d=(
                prior_d
            ),
            original_prior_lambdas=(
                prior_lambdas
            ),
            expected_parameter_names=(
                parameter_names
            ),
            regularization=(
                args.regularization
            ),
            batch_size=(
                args.batch_size
            ),
            device=device,
            dtype=dtype,
        )

        save_json(
            {
                "selection_method": (
                    "greedy_renderer_d_optimal_gain"
                ),
                "ranked_candidates": (
                    d_greedy
                ),
                "selected_candidates": (
                    d_greedy
                ),
            },
            os.path.join(
                args.output_dir,
                "d_optimal_greedy_candidates.json",
            ),
        )

    print()
    print(
        "Information-gain ranking completed."
    )

    print(
        "Output directory: {}".format(
            args.output_dir
        )
    )

    print(
        "\nTop T-optimal candidates:"
    )

    for item in t_ranking[:10]:
        print(
            "{:02d}. candidate_id={} "
            "T={:.6e} D={:.6e}".format(
                item["rank"],
                item["candidate_id"],
                item["t_opt_gain"],
                item["d_opt_gain"],
            )
        )

    print(
        "\nTop D-optimal candidates:"
    )

    for item in d_ranking[:10]:
        print(
            "{:02d}. candidate_id={} "
            "D={:.6e} T={:.6e}".format(
                item["rank"],
                item["candidate_id"],
                item["d_opt_gain"],
                item["t_opt_gain"],
            )
        )


if __name__ == "__main__":
    main()