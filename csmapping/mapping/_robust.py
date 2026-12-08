"""Graduated non-convexity with a truncated least-squares loss.

Adapted from VectorMapMerge (80897e6).
"""

import torch


def gnc_regression_torch2(A, b, noise_bound=0.9):
    """
    PyTorch implementation of GNC-TLS.
    :param A: coefficient matrix (m, n)
    :param b: observation vectors (m, d)
    :param noise_bound: noise bound threshold
    :return: x: solution (n, d), weights: weight vector (m,)
    """
    params = {
        "gnc_factor": 1.4,
        "noise_bound": noise_bound,  # truncated threshold for TLS
        "max_iterations": 100,
        "cost_threshold": 1e-5,
    }
    assert A.shape[0] == b.shape[0], "A and b should have the same number of rows"
    assert params["gnc_factor"] > 1, "params.gnc_factor should be greater than 1"
    assert params["noise_bound"] != 0, "params.noise_bound should not be zero"

    # Prepare some variables
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meas_size, _ = A.shape
    _, dimension = b.shape
    prev_cost = float("inf")
    noise_bound_sq = params["noise_bound"] ** 2
    weights = torch.ones(dimension, meas_size).to(device)
    A = torch.tensor(A).float().to(device).unsqueeze(0).expand(dimension, -1, -1)
    b = torch.tensor(b).float().to(device).transpose(0, 1).unsqueeze(-1)

    # Loop for performing GNC-TLS
    x = torch.zeros(dimension, A.shape[-1], 1).to(device)
    # for i in tqdm(range(params["max_iterations"]), desc="GNC-TLS", leave=True):
    for i in range(params["max_iterations"]):
        # Fix weights and solve for x. Scaling rows equals multiplying by diag(weights), without
        # materialising the (dimension, m, m) diagonal matrix (about 5 GB for m = 25,000 samples).
        A_ = weights.unsqueeze(-1) * A
        b_ = weights.unsqueeze(-1) * b
        x_ = torch.linalg.lstsq(A_, b_, driver="gels").solution
        if torch.any(torch.isnan(x_)):
            break
        x = x_

        # Calculate residuals squared
        residuals_sq = (b - A @ x) ** 2

        if i == 0:
            # Initialize rule for mu
            max_residual = torch.max(residuals_sq, dim=1, keepdim=True).values
            mu = 1 / (2 * max_residual / noise_bound_sq - 1)  # [dimension, 1, 1]
            # Degenerate case: mu = -1 because max_residual is very small
            if (mu <= 0).any():
                # print("GNC-TLS terminated because maximum residual at initialization is very small.")
                break

        # Fix x and solve for weights in closed form
        th1 = (mu + 1) / mu * noise_bound_sq  # [dimension, 1, 1]
        th2 = mu / (mu + 1) * noise_bound_sq  # [dimension, 1, 1]

        # Calculate cost and update weights without for-loop
        cost_ = torch.sum(
            weights.unsqueeze(-1) * residuals_sq, dim=1, keepdim=True
        )  # [dimension, 1, 1]

        greater_mask = residuals_sq >= th1
        less_mask = residuals_sq <= th2
        between_mask = ~greater_mask & ~less_mask  # [dimension, meas_size, 1]

        weights = weights.unsqueeze(-1)
        weights[greater_mask] = 0
        weights[less_mask] = 1
        for d in range(dimension):
            weights[d, between_mask[d]] = (
                torch.sqrt(
                    noise_bound_sq
                    * mu[d]
                    * (mu[d] + 1)
                    / residuals_sq[d, between_mask[d]]
                )
                - mu[d]
            )

        weights = torch.clamp(weights, 0, 1)  # [dimension, meas_size, 1]
        weights = weights.squeeze(-1)
        # assert torch.all(weights >= 0) and torch.all(weights <= 1), "Weights are out of bounds"

        # Calculate cost
        cost_diff = torch.abs(cost_ - prev_cost)

        # Increase mu
        mu *= params["gnc_factor"]
        prev_cost = cost_

        if (cost_diff < params["cost_threshold"]).all():
            break

    x = x.detach().cpu().squeeze(-1).numpy()
    weights = torch.mean(weights, dim=0).detach().cpu().numpy()
    return x, weights
