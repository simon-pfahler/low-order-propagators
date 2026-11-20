"""Compute the optimal polynomial of an operator via linear regression.

Usage:
    linear_regression.py --operator=<name> --order=<n> --action=<name> --lattice_size=<str> --mass=<mass> [--n_samples=<n>] [--seed=<n>] [--output=<path>]

Options:
    --operator=<name>       Operator the polynomial is built from (see operators.py, e.g. "hopping")
    --order=<n>             Order of the polynomial (corresponds to the number of Operator layers)
    --action=<name>         Action name ("WilsonQuenched", "WilsonDynamic" or "Haar")
    --lattice_size=<str>    Lattice size string (e.g. "8c16")
    --mass=<mass>           Mass parameter value
    --n_samples=<n>         Number of random sample vectors per configuration [default: 10]
    --seed=<n>              Seed for the random sample vectors
    --output=<path>         Output path of the weights file (default: data/weights/weights_{order}layers_{action}_{lattice_size}_Operator_{operator}_m{mass}.pt)
"""

import os
import sys

import numpy as np
import qcd_ml
import torch
from docopt import docopt
from numpy.polynomial.chebyshev import cheb2poly
from operators import get_operator
from qcd_ml.qcd.dirac import dirac_wilson
from qcd_ml.util.linear_algebra import norm
from utility import get_config_paths

sys.path.insert(0, "scripts")


def estimate_spectral_radius(H, lattice_size, seed=1234, n_iters=50):
    old_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    v = torch.randn(*lattice_size, 4, 3, dtype=torch.cdouble)
    torch.random.set_rng_state(old_state)
    v = v / norm(v)
    radius = torch.tensor(1.0)
    for _ in range(n_iters):
        v = H(v)
        radius = norm(v)
        v = v / radius
    return radius.item()


def chebyshev_features(H, scale, u, order):
    feats = [u]
    if order >= 1:
        feats.append(H(u) / scale)
    for k in range(1, order):
        feats.append(2 * H(feats[k]) / scale - feats[k - 1])
    return feats


def optimal_polynomial_coefficients(
    operator_name,
    order,
    action,
    lattice_size_str,
    mass,
    n_samples=10,
    seed=None,
):
    lattice_size = (
        int(lattice_size_str.split("c")[0]),
        int(lattice_size_str.split("c")[0]),
        int(lattice_size_str.split("c")[0]),
        int(lattice_size_str.split("c")[1]),
    )

    config_paths = get_config_paths(action, lattice_size_str)
    Us = [torch.load(p, weights_only=True) for p in config_paths]
    ws = [dirac_wilson(U, mass) for U in Us]
    Hs = [get_operator(operator_name, U) for U in Us]

    if seed is not None:
        torch.manual_seed(seed)

    # Rescale the operator to spectral radius ~1
    scale = max(estimate_spectral_radius(H, lattice_size) for H in Hs)

    # Accumulate the normal equations
    gram = torch.zeros(order + 1, order + 1, dtype=torch.cdouble)
    rhs = torch.zeros(order + 1, dtype=torch.cdouble)
    n_total = 0
    for w, H in zip(ws, Hs):
        for _ in range(n_samples):
            v = torch.randn(*lattice_size, 4, 3, dtype=torch.cdouble)
            v = v / norm(v)
            feats = torch.stack(chebyshev_features(H, scale, w(v), order))
            gram += torch.einsum("a...,b...->ab", feats.conj(), feats)
            rhs += torch.einsum("a...,...->a", feats.conj(), v)
            n_total += 1

    if n_total <= order:
        print(
            f"Warning: only {n_total} samples for order {order}, "
            "the polynomial coefficients are underdetermined!"
        )

    cheb_coeffs = torch.linalg.lstsq(gram, rhs.unsqueeze(-1)).solution.squeeze(
        -1
    )

    mean_loss = 1 - (rhs.conj() @ cheb_coeffs).real.item() / n_total

    # Convert Chebyshev coefficients in H/scale to monomial coefficients in H
    mono_scaled = cheb2poly(cheb_coeffs.cpu().numpy())
    coeffs = torch.tensor(
        mono_scaled / scale ** np.arange(order + 1), dtype=torch.cdouble
    )
    coeffs = coeffs.real.to(torch.cdouble)

    return coeffs, mean_loss, scale


# Parse docopt arguments
args = docopt(__doc__)
operator_name = args["--operator"]
order = int(args["--order"])
action = args["--action"]
lattice_size_str = args["--lattice_size"]
mass = float(args["--mass"])
n_samples = int(args["--n_samples"])
seed = int(args["--seed"]) if args["--seed"] is not None else None
output = args["--output"]

print(
    f"Computing optimal polynomial of operator '{operator_name}' up to "
    f"order {order} (action={action}, lattice_size={lattice_size_str}, "
    f"mass={mass:.2f}, n_samples={n_samples})"
)

coeffs, mean_loss, scale = optimal_polynomial_coefficients(
    operator_name, order, action, lattice_size_str, mass, n_samples, seed
)

print(f"Spectral scale used for the fit: {scale:.4f}")
print(f"Optimal coefficients c_k of p(H) = sum_k c_k H^k:")
for k, c in enumerate(coeffs):
    print(f"  c_{k} = {c.item():.10e}")
print(f"Mean training loss ||p(H) W v - v||^2 per sample: {mean_loss:.6e}")

# Determine output path
if output is None:
    model_name = (
        f"{order}layers_{action}_{lattice_size_str}_Operator_{operator_name}"
    )
    if seed is not None:
        output = f"data/weights/seeded_weights_{model_name}_m{mass:.2f}_seed{seed}.pt"
    else:
        output = f"data/weights/weights_{model_name}_m{mass:.2f}.pt"

os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
torch.save({"weights": coeffs}, output)
print(f"Weights saved to {output}")
