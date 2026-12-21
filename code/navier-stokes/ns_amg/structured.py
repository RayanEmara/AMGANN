"""Batched element quadrature for a tensor product of rectangular cells."""

import numpy as np
from skfem import asm

from .fem import Discretization, exact, forcing, load


class StructuredDiscretization(Discretization):
    """Use the same assembled operators and quadrature as the reference path."""

    block_cells = 512

    def __init__(self, config):
        super().__init__(config)
        # The tensor mesh uses [lower left, upper left, upper right, lower
        # right] on every cell. Physical gradients scale inversely with the
        # local side lengths, while integration scales with cell area.
        mesh = self.velocity.mesh
        vertices = mesh.p[:, mesh.t]
        width = vertices[0, 3] - vertices[0, 0]
        height = vertices[1, 1] - vertices[1, 0]
        if (not np.array_equal(vertices[0, [0, 3]], vertices[0, [1, 2]])
                or not np.array_equal(vertices[1, [0, 1]], vertices[1, [3, 2]])
                or np.any(width <= 0) or np.any(height <= 0)):
            raise ValueError("Structured quadrature requires axis-aligned rectangles")
        self.variable_cells = not (np.allclose(width, width[0], rtol=1e-12, atol=0)
                                   and np.allclose(height, height[0], rtol=1e-12, atol=0))
        self.gradient_x_scale = (width[0] / width)[:, None]
        self.gradient_y_scale = (height[0] / height)[:, None]
        self.area_scale = (width * height / (width[0] * height[0]))[:, None]

        self.velocity_nodes = np.ascontiguousarray(self.velocity.element_dofs.T, dtype=np.intp)
        self.pressure_nodes = np.ascontiguousarray(self.pressure.element_dofs.T, dtype=np.intp)
        values = np.stack([np.asarray(phi[0])[0] for phi in self.velocity.basis])
        gradients = [np.stack([phi[0].grad[axis, 0] for phi in self.velocity.basis])
                     for axis in (0, 1)]
        self.velocity_transform = np.concatenate([values, *gradients], axis=1)
        self.pressure_values = np.stack([np.asarray(phi[0])[0] for phi in self.pressure.basis])
        self.load_transform = np.ascontiguousarray(values.T * self.velocity.dx[0, :, None])
        coords = self.velocity.global_coordinates()
        self.reference_u, self.reference_v, self.reference_p = exact(coords, 0, *self.flow_modes)
        if not np.array_equal(self.velocity.X, self.pressure.X):
            raise ValueError("Structured diagnostics require matching quadrature coordinates")

        # The manufactured forcing is e^-t times its linear part plus e^-2t
        # times its convective part. Project both spatial loads once, using
        # the same forcing and quadrature as the reference implementation.
        def assembled_forcing(t):
            return np.array([asm(load, self.velocity, value=f)[self.free]
                             for f in forcing(coords, t, config.viscosity, *self.flow_modes)])

        at_zero = assembled_forcing(0)
        at_half = assembled_forcing(np.log(2.0))
        self.linear_force = 4 * at_half - at_zero
        self.convective_force = 2 * at_zero - 4 * at_half

    def _blocks(self):
        nelements = self.velocity_nodes.shape[0]
        for first in range(0, nelements, self.block_cells):
            yield slice(first, min(first + self.block_cells, nelements))

    def _velocity_at_quadrature(self, full, s):
        values = full[self.velocity_nodes[s]] @ self.velocity_transform
        field, gx, gy = np.split(values, 3, axis=1)
        if self.variable_cells:
            gx *= self.gradient_x_scale[s]
            gy *= self.gradient_y_scale[s]
        return field, gx, gy

    def momentum_rhs(self, u, v, t):
        full_u, full_v = self.expand(u), self.expand(v)
        local_u = np.empty(self.velocity_nodes.shape)
        local_v = np.empty_like(local_u)
        for s in self._blocks():
            uh, ux, uy = self._velocity_at_quadrature(full_u, s)
            vh, vx, vy = self._velocity_at_quadrature(full_v, s)
            local_u[s] = (uh * ux + vh * uy) @ self.load_transform
            local_v[s] = (uh * vx + vh * vy) @ self.load_transform
            if self.variable_cells:
                local_u[s] *= self.area_scale[s]
                local_v[s] *= self.area_scale[s]
        indices = self.velocity_nodes.ravel()
        cu = np.bincount(indices, weights=local_u.ravel(), minlength=self.velocity.N)[self.free]
        cv = np.bincount(indices, weights=local_v.ravel(), minlength=self.velocity.N)[self.free]
        decay = np.exp(-t)
        fu, fv = decay * (self.linear_force + decay * self.convective_force)
        return (self.lump * u / self.config.dt + fu - cu,
                self.lump * v / self.config.dt + fv - cv)

    def diagnostics(self, u, v, p, t):
        full_u, full_v = self.expand(u), self.expand(v)
        decay = np.exp(-t)
        velocity_error = pressure_error = divergence_squared = energy = 0.0
        for s in self._blocks():
            uh, ux, _ = self._velocity_at_quadrature(full_u, s)
            vh, _, vy = self._velocity_at_quadrature(full_v, s)
            ph = p[self.pressure_nodes[s]] @ self.pressure_values
            dx = self.velocity.dx[s]
            velocity_error += np.sum(((uh - decay * self.reference_u[s])**2
                                      + (vh - decay * self.reference_v[s])**2) * dx)
            pressure_error += np.sum((ph - decay * self.reference_p[s])**2 * self.pressure.dx[s])
            divergence_squared += np.sum((ux + vy)**2 * dx)
            energy += np.sum((uh**2 + vh**2) * dx)
        return {
            "time": t,
            "velocity_l2_error": float(np.sqrt(velocity_error)),
            "pressure_l2_error": float(np.sqrt(pressure_error)),
            "weak_divergence": float(np.linalg.norm(self.bx @ u + self.by @ v)),
            "divergence_l2": float(np.sqrt(divergence_squared)),
            "kinetic_energy": float(0.5 * energy),
        }
