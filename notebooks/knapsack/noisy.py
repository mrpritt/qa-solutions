"""Gate-level depolarizing trajectories for the ideal PyTorch QAOA circuit."""
from random import Random

import torch


class NoisyQAOA:
    def __init__(self, model):
        self.model = model

    def gate_counts(self, depth):
        model = self.model
        clocks = [1] * model.q  # Initial Hadamards.
        cx = 0
        for _ in range(depth):
            for i, j, _ in model.terms:
                if j is None:
                    clocks[i] += 1
                else:
                    start = max(clocks[i], clocks[j])
                    clocks[i] = clocks[j] = start + 3  # CX, Rz, CX.
                    cx += 2
            clocks = [max(clocks) + 1] * model.q  # Mixer layer barrier.
        return max(clocks), cx

    def trajectory(self, betas, gammas, epsilon, rng):
        model = self.model
        state = model.initial()
        # The actual state is X^x Z^z |state>, up to global phase.
        x = z = 0

        def depolarize(i, j=None):
            nonlocal x, z
            # D_e(rho) = (1-e)rho + e I/d ⊗ Tr_gate(rho).
            if rng.random() >= (epsilon / 10 if j is None else epsilon):
                return
            codes = rng.getrandbits(2 if j is None else 4)
            for k in (i,) if j is None else (i, j):
                x ^= (codes & 1) << k
                z ^= ((codes >> 1) & 1) << k
                codes >>= 2

        def cx_frame(i, j):
            nonlocal x, z
            x ^= ((x >> i) & 1) << j
            z ^= ((z >> j) & 1) << i

        for i in range(model.q):
            depolarize(i)
        for beta, gamma in zip(betas, gammas):
            for i, j, value in model.terms:
                if j is None:
                    signs = model.sign[:, None]
                    flip = (x >> i) & 1
                else:
                    cx_frame(i, j)
                    depolarize(i, j)
                    signs = model.parity[..., None]
                    flip = (x >> j) & 1
                angle = (-1 if flip else 1) * gamma * value
                state = (model.blocks(state, i, j) * torch.exp(-1j * angle * signs)).flatten()
                depolarize(i if j is None else j)
                if j is not None:
                    cx_frame(i, j)
                    depolarize(i, j)
            # Z frame errors reverse the mixer angle; X frame errors commute.
            beta = torch.as_tensor(beta, dtype=model.sign.dtype, device=model.device)
            c, s = torch.cos(beta), -1j * torch.sin(beta)
            for i in range(model.q):
                r = -s if z >> i & 1 else s
                zero, one = model.blocks(state, i, None).unbind(1)
                state = torch.stack((c * zero + r * one, r * zero + c * one), dim=1).flatten()
                depolarize(i)
        probabilities = state.abs().square()
        if x:
            dims = [model.q - 1 - i for i in range(model.q) if x >> i & 1]
            probabilities = probabilities.view((2,) * model.q).flip(dims).flatten()
        return probabilities

    def distribution(self, betas, gammas, epsilon, count, seed):
        if count < 1:
            raise ValueError('at least one trajectory is required')
        result = torch.zeros(1 << self.model.q, dtype=self.model.sign.dtype, device=self.model.device)
        # Independent fixed seeds also allow matched noise across angle choices.
        rng = Random(seed)
        for _ in range(count):
            result.add_(self.trajectory(betas, gammas, epsilon, rng))
        return result / count
