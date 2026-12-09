"""Plot mass-dependence of approximation quality for different approximations of D^-1.

Usage:
    plot_approximation_quality.py --layers=<n> --action=<name> --lattice_size=<str> --model_action=<name> --model_lattice_size=<str>

Options:
    --layers=<n>                Number of layers of the model, or number of steps of the hopping expansion/Operator_hopping
    --action=<name>             Action name ("WilsonQuenched", "WilsonDynamic" or "Haar")
    --lattice_size=<str>        Lattice size string (e.g. "8c16")
    --model_action=<name>       Action the model was trained on
    --model_lattice_size=<str>  Lattice size the model was trained on
"""

import os
import re

import matplotlib.pyplot as plt
import torch
from docopt import docopt


def extract_mass(filename):
    try:
        mass = float(re.search(r"_m([+-]?\d+\.?\d*)\.pt", filename).group(1))
    except:
        raise ValueError(f"Mass not extractable from filename '{filename}'!")
    return mass


plt.style.use("scripts/customstyle.mplstyle")

# Parse docopt arguments
args = docopt(__doc__)
layers = int(args["--layers"])
action = args["--action"]
lattice_size_str = args["--lattice_size"]
model_action = args["--model_action"]
model_lattice_size_str = args["--model_lattice_size"]

means_hopping = []
stds_hopping = []
masses_hopping = []
means_HC = []
stds_HC = []
masses_HC = []
means_restricted = []
stds_restricted = []
masses_restricted = []
means_Operator = []
stds_Operator = []
masses_Operator = []

# Find all masses
masses = sorted(set(extract_mass(f) for f in os.listdir("data/Qs")))
masses.remove(-9.0)

# Aggregate all available Qs data
for mass in masses:
    # Hopping expansion
    hopping_path = f"data/Qs/Qs_{layers}layers_hopping_{action}_{lattice_size_str}_m{mass:.2f}.pt"
    if os.path.exists(hopping_path):
        data = torch.load(hopping_path, weights_only=True)

        masses_hopping.append(mass)
        means_hopping.append(torch.mean(data))
        stds_hopping.append(torch.std(data))

    # Operator (hopping)
    operator_path = f"data/Qs/Qs_{layers}layers_{model_action}_{model_lattice_size_str}_Operator_hopping_{action}_{lattice_size_str}_m{mass:.2f}.pt"
    if os.path.exists(operator_path):
        data = torch.load(operator_path, weights_only=True)
        masses_Operator.append(mass)
        means_Operator.append(torch.mean(data))
        stds_Operator.append(torch.std(data))

    # HC model
    hc_path = f"data/Qs/Qs_{layers}layers_{model_action}_{model_lattice_size_str}_HC_{action}_{lattice_size_str}_m{mass:.2f}.pt"
    if os.path.exists(hc_path):
        data = torch.load(hc_path, weights_only=True)
        masses_HC.append(mass)
        means_HC.append(torch.mean(data))
        stds_HC.append(torch.std(data))

    # Restricted model
    restricted_path = f"data/Qs/Qs_{layers}layers_{model_action}_{model_lattice_size_str}_restricted_{action}_{lattice_size_str}_m{mass:.2f}.pt"
    if os.path.exists(restricted_path):
        data = torch.load(restricted_path, weights_only=True)
        masses_restricted.append(mass)
        means_restricted.append(torch.mean(data))
        stds_restricted.append(torch.std(data))

# Create plot
plt.figure(figsize=(4.5, 2.3))

plt.errorbar(
    masses_hopping,
    means_hopping,
    yerr=stds_hopping,
    linestyle="none",
    color="#33bbee",
    capsize=5,
    marker="o",
    markerfacecolor="none",
    label="Hopping expansion",
)
plt.errorbar(
    masses_Operator,
    means_Operator,
    yerr=stds_Operator,
    linestyle="none",
    color="#ee3377",
    capsize=5,
    marker="^",
    markerfacecolor="none",
    label="Operator_hopping",
)
plt.errorbar(
    masses_restricted,
    means_restricted,
    yerr=stds_restricted,
    linestyle="none",
    color="#0077bb",
    capsize=5,
    marker="D",
    markerfacecolor="none",
    label="Restricted model",
)
plt.errorbar(
    masses_HC,
    means_HC,
    yerr=stds_HC,
    linestyle="none",
    color="#ee7733",
    capsize=5,
    marker="s",
    markerfacecolor="none",
    label="HC model",
)

plt.xlabel("Mass")
plt.ylabel("Approximation Error")
plt.title(
    f"Approximation Error vs Mass for {layers} layers\n"
    f"{action}, {lattice_size_str} volume\n"
    f"Trained on {model_action}, {model_lattice_size_str} volume"
)
plt.yscale("log")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.5)

plt.ylim(
    min(means_HC + means_restricted + means_hopping + means_Operator) / 1.3,
    1.3 * max(means_HC + means_restricted + means_Operator),
)

os.makedirs("plots/Qs/", exist_ok=True)

plt.savefig(
    f"plots/Qs/Qs_{layers}layers_{action}_{lattice_size_str}_{model_action}_{model_lattice_size_str}.pdf",
    bbox_inches="tight",
)

improvements_HC = torch.tensor(
    [
        min((eOperator - eHC) / eOperator, (eH - eHC) / eH)
        for eOperator, eH, eHC in zip(means_Operator, means_hopping, means_HC)
    ]
)
improvements_restricted = torch.tensor(
    [
        min((eOperator - eR) / eOperator, (eH - eR) / eH)
        for eOperator, eH, eR in zip(means_Operator, means_hopping, means_restricted)
    ]
)

threshold_idx = masses.index(-1.2)

print(
    f"Relative improvement between HC and best baseline: {100*torch.mean(improvements_HC):.2f}% ({100*torch.mean(improvements_HC[:threshold_idx]):.2f}% below m=-1.2, {100*torch.mean(improvements_HC[threshold_idx:]):.2f}% above m=-1.2)"
)
print(
    f"Relative improvement between restricted and best baseline: {100*torch.mean(improvements_restricted):.2f}% ({100*torch.mean(improvements_restricted[:threshold_idx]):.2f}% below m=-1.2, {100*torch.mean(improvements_restricted[threshold_idx:]):.2f}% above m=-1.2)"
)
