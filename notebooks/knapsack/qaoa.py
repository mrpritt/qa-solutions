"""Ideal knapsack QAOA. Qubit i is bit i of a statevector index."""
from fractions import Fraction
from math import ceil, sqrt
from random import Random

import torch


def strongly_correlated_knapsack(n, *, seed):
    if n < 1:
        raise ValueError("n must be positive")
    rng = Random(seed)
    w = [rng.randint(1, 1000) for _ in range(n)]
    return [weight + 100 for weight in w], w, max(1, sum(w) // 2)


def knapsack_ising(v, w, capacity, *, penalty_rule="incumbent"):
    """Return slack width, penalty, fields and couplings; omit the constant."""
    order = sorted(range(len(w)), key=lambda i: Fraction(v[i]) / w[i], reverse=True)
    remaining = capacity
    incumbent = 0
    for i in order:
        if w[i] <= remaining:
            remaining -= w[i]
            incumbent += v[i]

    target = Fraction(incumbent)
    min_weight = 0
    for i in order:
        if target <= v[i]:
            min_weight += ceil(target * w[i] / Fraction(v[i]))
            break
        min_weight += w[i]
        target -= Fraction(v[i])

    slack_bits = (capacity - min_weight).bit_length()
    coefficients = list(w) + [1 << j for j in range(slack_bits)]
    if penalty_rule == "incumbent":
        penalty = sum(v) - incumbent + 1
    elif penalty_rule == "repair":
        penalty = max(v) + 1
    else:
        raise ValueError(f"unknown penalty rule: {penalty_rule}")
    offset = sum(coefficients) / 2 - capacity
    h = [value / 2 - penalty * offset * a
         for value, a in zip(list(v) + [0] * slack_bits, coefficients)]
    zz = [(i, j, penalty * a * coefficients[j] / 2)
          for i, a in enumerate(coefficients) for j in range(i + 1, len(h))]
    return slack_bits, penalty, h, zz


class QAOA:
    def __init__(self, h, zz, *, device="cpu", dtype=torch.complex128):
        self.q = len(h)
        self.device = torch.device(device)
        self.dtype = dtype
        self.terms = [(i, None, value) for i, value in enumerate(h) if value]
        self.terms += [(i, j, value) for i, j, value in zz if value]
        real_dtype = torch.empty((), dtype=dtype).real.dtype
        self.sign = torch.tensor([1., -1.], dtype=real_dtype, device=self.device)
        self.parity = self.sign[:, None, None] * self.sign[None, None, :]

    def initial(self):
        size = 1 << self.q
        return torch.full((size,), 1 / sqrt(size), dtype=self.dtype, device=self.device)

    @staticmethod
    def blocks(state, i, j):
        if j is None:
            return state.reshape(-1, 2, 1 << i)
        return state.reshape(-1, 2, 1 << (j - i - 1), 2, 1 << i)

    def cost(self, state, gamma):
        for i, j, value in self.terms:
            signs = self.sign[:, None] if j is None else self.parity[..., None]
            state = (self.blocks(state, i, j) * torch.exp(-1j * gamma * value * signs)).flatten()
        return state

    def mixer(self, state, beta):
        beta = torch.as_tensor(beta, dtype=self.sign.dtype, device=self.device)
        c, s = torch.cos(beta), -1j * torch.sin(beta)
        for i in range(self.q):
            zero, one = self.blocks(state, i, None).unbind(dim=1)
            state = torch.stack((c * zero + s * one, s * zero + c * one), dim=1).flatten()
        return state

    def layer(self, state, beta, gamma):
        return self.mixer(self.cost(state, gamma), beta)

    def energy(self, state):
        return self.expected_energy(state.abs().square())

    def expected_energy(self, probabilities):
        energy = probabilities.new_zeros(())
        for i, j, value in self.terms:
            blocks = self.blocks(probabilities, i, j)
            if j is None:
                expectation = blocks[:, 0, :].sum() - blocks[:, 1, :].sum()
            else:
                expectation = (blocks[:, 0, :, 0, :].sum() + blocks[:, 1, :, 1, :].sum()
                               - blocks[:, 1, :, 0, :].sum() - blocks[:, 0, :, 1, :].sum())
            energy = energy + value * expectation
        return energy
