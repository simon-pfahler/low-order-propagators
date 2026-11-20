import torch
from qcd_ml.base.paths import PathBuffer
from utility import generators, model_paths


def hopping(U):
    path_buffers = [PathBuffer(U, path) for path in model_paths]

    def H(v):
        transported = [pb.v_transport(v) for pb in path_buffers]
        res = torch.zeros_like(v)
        for mu in range(4):
            w_plus = generators[0] + generators[mu + 1]
            w_minus = generators[0] - generators[mu + 1]
            res += torch.einsum(
                "ij,...jc->...ic", w_plus, transported[2 * mu + 1]
            )
            res += torch.einsum(
                "ij,...jc->...ic", w_minus, transported[2 * mu + 2]
            )
        return res

    return H


OPERATORS = {
    "hopping": hopping,
}


def get_operator(name, U):
    if name not in OPERATORS:
        raise ValueError(
            f"Operator '{name}' not supported! Available operators: {sorted(OPERATORS)}"
        )
    return OPERATORS[name](U)
