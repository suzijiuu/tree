"""Bidirectional top2margin copied from the original Deephashing evaluator."""

import torch


def _max_excluding_self(scores: torch.Tensor, dim: int) -> torch.Tensor:
    if scores.shape[dim] <= 1:
        return torch.zeros_like(scores)

    # Keep the reduced axis: row values must broadcast as [N, 1], not [N].
    top2_vals, top2_idx = torch.topk(scores, k=2, dim=dim, largest=True, sorted=True)
    best_vals = top2_vals.select(dim, 0).unsqueeze(dim)
    second_vals = top2_vals.select(dim, 1).unsqueeze(dim)
    best_idx = top2_idx.select(dim, 0).unsqueeze(dim)

    index_range_shape = [1] * scores.ndim
    index_range_shape[dim] = scores.shape[dim]
    target_idx = torch.arange(scores.shape[dim], device=scores.device).view(index_range_shape)

    return torch.where(best_idx == target_idx, second_vals, best_vals)


def top2margin_association_from_avg_scores(avg_scores: torch.Tensor, margin_threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    row_other_max = _max_excluding_self(avg_scores, dim=1)
    col_other_max = _max_excluding_self(avg_scores, dim=0)
    row_margin = avg_scores - row_other_max
    col_margin = avg_scores - col_other_max
    margin_scores = row_margin + col_margin
    association = margin_scores >= float(margin_threshold)
    return association, margin_scores
