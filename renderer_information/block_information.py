from __future__ import annotations

from typing import Any

import torch

from gaussian_renderer import render_fastgs


PARAMETER_NAMES = (
    "mean_x",
    "mean_y",
    "mean_z",
    "log_scale_x",
    "log_scale_y",
    "log_scale_z",
    "rotation_w",
    "rotation_x",
    "rotation_y",
    "rotation_z",
)


def _clear_parameter_gradients(
    gaussians: Any,
) -> None:
    """
    Clear stale accumulated gradients without changing parameters.
    """
    for parameter in (
        gaussians._xyz,
        gaussians._scaling,
        gaussians._rotation,
    ):
        parameter.grad = None


def _rademacher_like(
    tensor: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Draw independent values from {-1, +1}.
    """
    random_values = torch.randint(
        low=0,
        high=2,
        size=tensor.shape,
        device=tensor.device,
        generator=generator,
        dtype=torch.int8,
    )

    return (
        random_values.to(dtype=tensor.dtype)
        .mul_(2.0)
        .sub_(1.0)
    )


def _validate_gradient(
    gradient: torch.Tensor | None,
    expected_shape: torch.Size,
    name: str,
) -> torch.Tensor:
    if gradient is None:
        raise RuntimeError(
            f"Renderer returned no gradient for {name}."
        )

    if gradient.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected {name} gradient shape: "
            f"{tuple(gradient.shape)}; expected "
            f"{tuple(expected_shape)}."
        )

    if not torch.all(torch.isfinite(gradient)):
        invalid_count = int(
            (~torch.isfinite(gradient)).sum().item()
        )

        raise RuntimeError(
            f"{name} gradient contains {invalid_count} "
            "non-finite values."
        )

    return gradient


def _make_visibility_mask(
    render_result: dict[str, torch.Tensor],
    num_gaussians: int,
    device: torch.device,
) -> torch.Tensor:
    """
    FastGS returns visibility_filter as non-zero radius indices.
    Convert that into a dense Boolean mask.
    """
    mask = torch.zeros(
        num_gaussians,
        dtype=torch.bool,
        device=device,
    )

    visibility = render_result.get("visibility_filter")

    if visibility is None:
        radii = render_result.get("radii")

        if radii is None:
            raise RuntimeError(
                "Render result contains neither visibility_filter "
                "nor radii."
            )

        mask = radii > 0
        return mask

    visibility = visibility.reshape(-1).long()

    if visibility.numel() > 0:
        mask[visibility] = True

    return mask


def _gradient_statistics(
    gradient: torch.Tensor,
) -> dict[str, float | int]:
    detached = gradient.detach()

    return {
        "shape": list(detached.shape),
        "minimum": float(detached.min().item()),
        "maximum": float(detached.max().item()),
        "mean": float(detached.mean().item()),
        "mean_absolute": float(
            detached.abs().mean().item()
        ),
        "l2_norm": float(
            torch.linalg.vector_norm(detached).item()
        ),
        "num_nonzero": int(
            torch.count_nonzero(detached).item()
        ),
        "num_values": int(detached.numel()),
    }


def estimate_candidate_information_blocks(
    *,
    camera: Any,
    gaussians: Any,
    pipeline: Any,
    background: torch.Tensor,
    mult: float,
    estimator_samples: int,
    seed: int,
    block_dtype: torch.dtype = torch.float32,
    scaling_modifier: float = 1.0,
) -> dict[str, Any]:
    """
    Estimate per-Gaussian 10x10 renderer information blocks.

    For random output probe z:

        g_i = J_i^T z

    Therefore:

        E[g_i g_i^T] = J_i^T J_i

    The approximation ignores cross-Gaussian blocks while preserving
    all correlations between the 10 selected parameters belonging to
    the same Gaussian.
    """
    if estimator_samples < 1:
        raise ValueError(
            "estimator_samples must be at least 1."
        )

    if pipeline.compute_cov3D_python:
        raise ValueError(
            "Block estimation requires "
            "pipeline.compute_cov3D_python=False so scales and "
            "rotations are passed directly through the rasterizer."
        )

    num_gaussians = int(
        gaussians._xyz.shape[0]
    )

    if gaussians._xyz.shape != (num_gaussians, 3):
        raise ValueError(
            f"Unexpected _xyz shape: {gaussians._xyz.shape}"
        )

    if gaussians._scaling.shape != (num_gaussians, 3):
        raise ValueError(
            "Expected _scaling shape [N, 3], received "
            f"{tuple(gaussians._scaling.shape)}."
        )

    if gaussians._rotation.shape != (num_gaussians, 4):
        raise ValueError(
            "Expected _rotation shape [N, 4], received "
            f"{tuple(gaussians._rotation.shape)}."
        )

    if not gaussians._xyz.requires_grad:
        gaussians._xyz.requires_grad_(True)

    if not gaussians._scaling.requires_grad:
        gaussians._scaling.requires_grad_(True)

    if not gaussians._rotation.requires_grad:
        gaussians._rotation.requires_grad_(True)

    device = gaussians._xyz.device

    generator = torch.Generator(
        device=device,
    )
    generator.manual_seed(int(seed))

    information_blocks: torch.Tensor | None = None
    visible_indices: torch.Tensor | None = None
    reference_render: torch.Tensor | None = None
    gradient_stats: dict[str, Any] | None = None
    render_shape: list[int] | None = None

    for sample_index in range(estimator_samples):
        _clear_parameter_gradients(gaussians)

        # Re-render for every random probe. This avoids retaining one
        # very large CUDA autograd graph across multiple backward calls.
        render_result = render_fastgs(
            camera,
            gaussians,
            pipeline,
            background,
            mult,
            scaling_modifier,
        )

        rendered_rgb = render_result["render"]

        if rendered_rgb.ndim != 3:
            raise RuntimeError(
                "Expected rendered RGB shape [3, H, W], received "
                f"{tuple(rendered_rgb.shape)}."
            )

        if not torch.all(torch.isfinite(rendered_rgb)):
            raise RuntimeError(
                "Rendered RGB contains non-finite values."
            )

        if reference_render is None:
            reference_render = (
                rendered_rgb.detach().cpu()
            )

            render_shape = list(
                rendered_rgb.shape
            )

            visibility_mask = _make_visibility_mask(
                render_result=render_result,
                num_gaussians=num_gaussians,
                device=device,
            )

            visible_indices = torch.nonzero(
                visibility_mask,
                as_tuple=False,
            ).reshape(-1)

            if visible_indices.numel() == 0:
                raise RuntimeError(
                    "Candidate render contains no visible Gaussians."
                )

            information_blocks = torch.zeros(
                (
                    int(visible_indices.numel()),
                    10,
                    10,
                ),
                dtype=block_dtype,
                device=device,
            )

        probe = _rademacher_like(
            rendered_rgb,
            generator=generator,
        )

        scalar_projection = torch.sum(
            rendered_rgb * probe
        )

        gradients = torch.autograd.grad(
            outputs=scalar_projection,
            inputs=(
                gaussians._xyz,
                gaussians._scaling,
                gaussians._rotation,
            ),
            create_graph=False,
            retain_graph=False,
            allow_unused=True,
        )

        grad_xyz = _validate_gradient(
            gradients[0],
            gaussians._xyz.shape,
            "_xyz",
        )

        grad_scaling = _validate_gradient(
            gradients[1],
            gaussians._scaling.shape,
            "_scaling",
        )

        grad_rotation = _validate_gradient(
            gradients[2],
            gaussians._rotation.shape,
            "_rotation",
        )

        if gradient_stats is None:
            gradient_stats = {
                "xyz": _gradient_statistics(
                    grad_xyz
                ),
                "scaling": _gradient_statistics(
                    grad_scaling
                ),
                "rotation": _gradient_statistics(
                    grad_rotation
                ),
            }

        assert visible_indices is not None
        assert information_blocks is not None

        visible_gradient = torch.cat(
            (
                grad_xyz[visible_indices],
                grad_scaling[visible_indices],
                grad_rotation[visible_indices],
            ),
            dim=1,
        )

        if visible_gradient.shape[1] != 10:
            raise RuntimeError(
                "Combined renderer gradient must contain "
                "10 parameters per Gaussian."
            )

        # For each visible Gaussian:
        #
        # [10, 1] @ [1, 10] -> [10, 10]
        sample_blocks = (
            visible_gradient.unsqueeze(2)
            * visible_gradient.unsqueeze(1)
        )

        information_blocks.add_(
            sample_blocks.to(
                dtype=block_dtype
            )
        )

        del sample_blocks
        del visible_gradient
        del gradients
        del grad_xyz
        del grad_scaling
        del grad_rotation
        del scalar_projection
        del probe
        del rendered_rgb
        del render_result

    assert information_blocks is not None
    assert visible_indices is not None
    assert reference_render is not None
    assert gradient_stats is not None
    assert render_shape is not None

    information_blocks.div_(
        float(estimator_samples)
    )

    # Numerical symmetrisation. The outer products are theoretically
    # symmetric, but low-precision accumulation can create tiny drift.
    information_blocks = 0.5 * (
        information_blocks
        + information_blocks.transpose(1, 2)
    )

    diagonal = torch.diagonal(
        information_blocks,
        dim1=1,
        dim2=2,
    )

    if not torch.all(torch.isfinite(information_blocks)):
        invalid_count = int(
            (~torch.isfinite(information_blocks))
            .sum()
            .item()
        )

        raise RuntimeError(
            f"Information blocks contain {invalid_count} "
            "non-finite values."
        )

    minimum_diagonal = float(
        diagonal.min().item()
    )

    # Tiny negative values may occur with float16 accumulation, but
    # meaningful negative diagonal values indicate a failure.
    if minimum_diagonal < -1e-6:
        raise RuntimeError(
            "Information matrix contains a negative diagonal "
            f"value: {minimum_diagonal}"
        )

    block_trace = diagonal.sum(dim=1)

    summary = {
        "num_gaussians": num_gaussians,
        "num_visible_gaussians": int(
            visible_indices.numel()
        ),
        "visibility_ratio": float(
            visible_indices.numel()
            / max(num_gaussians, 1)
        ),
        "estimator_samples": int(
            estimator_samples
        ),
        "render_shape": render_shape,
        "block_shape": list(
            information_blocks.shape
        ),
        "block_dtype": str(
            information_blocks.dtype
        ),
        "trace_total": float(
            block_trace.sum().item()
        ),
        "trace_mean_visible": float(
            block_trace.mean().item()
        ),
        "trace_max_visible": float(
            block_trace.max().item()
        ),
        "minimum_diagonal": minimum_diagonal,
        "maximum_diagonal": float(
            diagonal.max().item()
        ),
        "num_nonzero_blocks": int(
            torch.count_nonzero(
                block_trace > 0
            ).item()
        ),
        "gradient_statistics_first_probe": (
            gradient_stats
        ),
    }

    result = {
        "visible_indices": (
            visible_indices.detach().cpu()
        ),
        "information_blocks": (
            information_blocks.detach().cpu()
        ),
        "render": reference_render,
        "summary": summary,
    }

    del diagonal
    del block_trace
    del information_blocks
    del visible_indices
    del reference_render

    _clear_parameter_gradients(gaussians)

    return result

def accumulate_visible_information_blocks_(
    *,
    destination_blocks: torch.Tensor,
    visibility_counts: torch.Tensor,
    visible_indices: torch.Tensor,
    visible_blocks: torch.Tensor,
) -> None:
    """
    Add one camera's visible per-Gaussian information blocks into
    a dense prior-information tensor.

    Args:
        destination_blocks:
            Dense prior tensor with shape [N, 10, 10].

        visibility_counts:
            Number of training cameras in which each Gaussian was visible,
            shape [N].

        visible_indices:
            Global Gaussian indices for the blocks returned by one render,
            shape [V].

        visible_blocks:
            Per-visible-Gaussian information blocks, shape [V, 10, 10].

    The tensors returned by estimate_candidate_information_blocks()
    are stored on CPU. This function therefore performs CPU accumulation.
    """
    if destination_blocks.ndim != 3:
        raise ValueError(
            "destination_blocks must have shape [N, B, B]."
        )

    if destination_blocks.shape[1:] != (10, 10):
        raise ValueError(
            "destination_blocks must have shape [N, 10, 10]."
        )

    if visibility_counts.ndim != 1:
        raise ValueError(
            "visibility_counts must have shape [N]."
        )

    if visibility_counts.shape[0] != destination_blocks.shape[0]:
        raise ValueError(
            "visibility_counts and destination_blocks disagree "
            "on the number of Gaussians."
        )

    visible_indices = visible_indices.long().cpu()
    visible_blocks = visible_blocks.cpu()

    if visible_indices.ndim != 1:
        raise ValueError(
            "visible_indices must have shape [V]."
        )

    if visible_blocks.ndim != 3:
        raise ValueError(
            "visible_blocks must have shape [V, 10, 10]."
        )

    if visible_blocks.shape[1:] != (10, 10):
        raise ValueError(
            "visible_blocks must have shape [V, 10, 10]."
        )

    if visible_blocks.shape[0] != visible_indices.shape[0]:
        raise ValueError(
            "visible_indices and visible_blocks have different "
            "numbers of visible Gaussians."
        )

    if visible_indices.numel() == 0:
        return

    if visible_indices.min().item() < 0:
        raise ValueError(
            "visible_indices contains a negative Gaussian index."
        )

    if (
        visible_indices.max().item()
        >= destination_blocks.shape[0]
    ):
        raise ValueError(
            "visible_indices contains an index outside the "
            "destination prior tensor."
        )

    destination_blocks.index_add_(
        dim=0,
        index=visible_indices,
        source=visible_blocks.to(
            dtype=destination_blocks.dtype
        ),
    )

    visibility_counts.index_add_(
        dim=0,
        index=visible_indices,
        source=torch.ones(
            visible_indices.shape[0],
            dtype=visibility_counts.dtype,
        ),
    )