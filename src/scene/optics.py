"""Geometric-optics functions shared by the forward and reverse tracers."""

import numpy as np

from ..math.vector import Vector


def total_internal_reflection(incident_ray: Vector, surface_normal: Vector, n1: float, n2: float):
    # Determine if incident angle >= critical angle
    # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
    if n2 >= n1:
        return np.zeros(incident_ray.x.shape, dtype=bool)

    cos_theta_i = -incident_ray.dot(surface_normal)
    theta_i = np.arccos(np.clip(cos_theta_i, -1.0, 1.0))
    critical_angle = np.arcsin(np.clip(n2 / n1, -1.0, 1.0))

    return theta_i > critical_angle


def reflection_transmission_weights(incident_ray: Vector, surface_normal: Vector, n1: float, n2: float):
    # Ray weightings for reflected and refracted components assuming unpolarized source (fresnel equations)
    # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
    n = n1 / n2
    cos_theta_i = -incident_ray.dot(surface_normal)
    # clipped: past the critical angle the transmitted ray does not exist, and the raw
    # sqrt yields nan - `fork_weights` needs these finite to overwrite them with r=1, t=0.
    sin_theta_t_squared = np.clip((n ** 2) * (1 - cos_theta_i**2), 0.0, 1.0)
    cos_theta_t = np.sqrt(1 - sin_theta_t_squared)
    perpendicular_component = ((n1 * cos_theta_i - n2 * cos_theta_t) / (n1 * cos_theta_i + n2 * cos_theta_t)) ** 2
    parallel_component = ((n2 * cos_theta_i - n1 * cos_theta_t) / (n2 * cos_theta_i + n1 * cos_theta_t)) ** 2
    r = (perpendicular_component + parallel_component) / 2
    t = 1 - r
    return r.astype(np.float32), t.astype(np.float32)


def fork_weights(incident_ray: Vector, surface_normal: Vector, n1: float, n2: float):
    """The Fresnel weights (reflect, transmit) of one fork, TIR folded in.

    A wall between two indices splits what it is given: what it reflects is
    `r`, what it lets through is `t`, and `r + t = 1` - so the two forks of one
    surface carry that surface's whole share of the light, no more. Past the
    critical angle there is no transmitted ray to weight: the wall reflects
    everything, which is the `Reflect (TIR)` row of the state tabulation, and
    NO transmission fork is taken - neither the wall a ray leaves nor the wall
    it enters (see `ReverseTrace`). A wall with no index boundary is the other
    limit: `r` is 0, `t` is 1, and the reflection fork is not taken at all - the
    tabulation's `Transmit (Brewster or Index-matched)`.
    """
    total = total_internal_reflection(incident_ray, surface_normal, n1, n2)
    reflect, transmit = reflection_transmission_weights(incident_ray, surface_normal, n1, n2)
    return np.where(total, 1.0, reflect), np.where(total, 0.0, transmit)


def reflected_ray(incident_ray: Vector, surface_normal_at_intersection: Vector) -> Vector:
    # Reflected ray unit vector
    # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
    return incident_ray - surface_normal_at_intersection * 2 * incident_ray.dot(surface_normal_at_intersection)


def transmitted_ray(incident_ray: Vector, surface_normal: Vector, n1: float, n2: float) -> Vector:
    # Refracted ray unit vector
    # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
    n = n1 / n2
    cos_theta_i = -incident_ray.dot(surface_normal)
    sin_theta_t_squared = (n ** 2) * (1 - cos_theta_i**2)
    term1 = n * incident_ray
    term2 = n * cos_theta_i - np.sqrt(1 - sin_theta_t_squared)
    term3 = term2 * surface_normal
    transmitted_ray = term3 + term1
    return transmitted_ray.norm()
