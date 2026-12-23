"""The reverse trace: detector-to-source recursion, gathering light on the way back.

`Scene.raytrace()` delegates here when `REVERSE_TRACE` is set. The recursion
implements the `Reflect`, `Transmit` and `End` vertices of the state tabulation
(see src/state_machine/state-tabulation.md).
"""

from functools import reduce
from typing import NamedTuple
import numpy as np
from numpy.typing import NDArray
import logging

from ..math.vector import Vector
from ..math.tools import extract
from ..element.detector import Detector
from ..element.source import Source
from ..utilities.logconfig import (
    trace,
    extend_path,
    most_recent_origin,
    ORIGIN,
    LEG,
    CONTEXT,
    INTERSECT,
    SHADERS,
    TERMINATION,
    R_EXT,
    R_INT,
    T_IN,
    T_OUT,
    INFINITY_TARGET,
)
from . import limits, optics
logger = logging.getLogger(__name__)


class RayContribution(NamedTuple):
    """What one leg's subtree hands back up to the vertex that forked it.

    A reverse trace walks rays from the detector toward the sources and gathers
    light on the way back, so a leg reports four things about the rays it walked.
    The two masks are per-ray and live in the index space of the `hit` mask that
    spawned the leg:

        rays         the bundle of rays this subtree carries back, as the detector models scored them
        contributed  `rays` is nonzero: this subtree is a term of the pixel sum
        sources      the `End` vertex's own visibility data, shaped as a detector
                     model wants it, so the parent can shade the transition ending here

    A detector model belongs to a TRANSITION, not to a surface, and the tabulation
    assigns it there: a `Reflect` transition carries the Reflection shader, a
    `Transmit` transition the Transmission shader. Each wall therefore owns the
    shader for what crosses it, and a volume traversed straight - `T_IN` and then
    `T_OUT` - is shaded at both of its walls.

    `contributed` is what makes a trace log mean something. A detector model is
    called ONLY where one of these says the light is real, so the `SHADERS` records
    of a trace are exactly the terms summed into the data set, and a leg that never
    reaches an `End` vertex runs no model at all - it is geometry the tree walked,
    and nothing more. The ray bundle is never used as a proxy for that: the models return
    shading factors, and a shading factor scored onto nothing is not light.

    `reached_source` is the proof a PARENT shades on, and it is deliberately not
    `contributed`. It says a ray's route ENDED AT a source - the chain is complete -
    and it propagates up through every fork, unioned with the child's own. The
    difference between the two is a colour: a glass that passes no red under a lamp
    that emits no green has a complete chain whose rays are tinted to zero, so
    `contributed` is false where `reached_source` is true. A wall shaded on
    `contributed` alone would skip its tint in that scene, and a volume crossed
    straight would log ONE `transmission_model` row where the tabulation says two -
    which is the bug that made the refraction examples render their glass black.
    A term of the pixel sum is allowed to be zero; a missing transition is not.
    """

    rays: Vector
    contributed: NDArray[np.bool_]
    reached_source: NDArray[np.bool_]
    sources: list


def place_mask(mask: NDArray[np.bool_], cond: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Scatter a subset's per-ray mask out to all rays, as `Vector.place` does."""
    placed = np.zeros(cond.shape, dtype=bool)
    np.place(placed, cond, mask)
    return placed


def relabel_mask(mask: NDArray[np.bool_], from_mask: NDArray[np.bool_], to_mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Re-express one fork's per-ray mask in another fork's index space.

    A child leg runs in the index space of the mask that spawned it, so its masks
    arrive in that space. Two forks of one surface can be different subsets - the
    `T_OUT` fork is cancelled ray-by-ray wherever total internal reflection rules -
    and the model that shades the surface needs one space for both. Scatter out to
    all rays, then take the target subset; the identity when both forks are the
    same subset, which is every ray of every scene that does not total-reflect.
    """
    return np.extract(to_mask, place_mask(mask, from_mask))


def relabel_vector(rays: Vector, from_mask: NDArray[np.bool_], to_mask: NDArray[np.bool_]) -> Vector:
    """`relabel_mask` for a `Vector`, in the same two steps."""
    return rays.place(from_mask).extract(to_mask)


def relabel_contribution(contribution: RayContribution, from_mask: NDArray[np.bool_], to_mask: NDArray[np.bool_]) -> tuple:
    """Re-express a leg's whole answer - its sources, its proof, its ray bundle - in another fork's index space."""
    sources = [dict(entry, intersection_point_illuminated=relabel_mask(entry['intersection_point_illuminated'], from_mask, to_mask))
               for entry in contribution.sources]
    reached = relabel_mask(contribution.reached_source, from_mask, to_mask)
    rays = relabel_vector(contribution.rays, from_mask, to_mask)
    return sources, reached, rays


def dark_contribution(shape) -> RayContribution:
    """A contribution that carries nothing: no rays, no proof, no sources.

    The answer of a fork total internal reflection cancels ray by ray, and the
    standing value of a wall whose fork was never taken - either way the caller's
    `reached_source` union and relabel are no-ops and no wall shades on it. Its
    arrays are full-space rather than fork-space, which `place` tolerates: the
    entries it consumes in order are all zero.
    """
    zeros = np.zeros(shape, dtype=bool)
    return RayContribution(rays=Vector(np.zeros(shape), np.zeros(shape), np.zeros(shape)),
                           contributed=zeros, reached_source=zeros, sources=[])


def carries_light(rays: Vector) -> bool:
    """True when a ray bundle has anything in it, anywhere.

    The `src:` field of a `SHADERS` record counts the terms one call shades: the
    sources of the chain's `End` vertex, plus the arriving rays when they are not
    all zero. It is a count of terms, not a claim that any of them is bright - a
    source whose light the tint annihilates is still a term of the sum.
    """
    return bool((rays.x != 0).any() or (rays.y != 0).any() or (rays.z != 0).any())


class ReverseTrace:
    """One reverse trace of a Scene: walk each detector's pixel rays back to the sources."""

    def __init__(self, scene) -> None:
        self.scene = scene
        self.start_mask: NDArray[np.bool_] = None

    def run(self):

        # reverse ray trace, from detector to source
        for source in self.scene.sources:

            # ray debugger
            self.scene.ray_debugger_reverse.add_element(source, color=(0,50,150))

        for detector in self.scene.detectors:

            detector.pixels = detector.create_screen_coord()
            pixel_rays = detector._compute_initial_ray_directions(detector.pixels)

            # rays valid from `start`
            self.start_mask = detector.start_mask(detector.pixels, pixel_rays)

            # ray debugger
            detector_pointing_dir: Vector = detector.position + detector.pointing_direction
            self.scene.ray_debugger_reverse.add_point(detector.position, color=(0, 255, 0))
            self.scene.ray_debugger_reverse.add_vector(start_point=detector.position, end_point=detector_pointing_dir, color=(255, 0, 0))
            self.scene.ray_debugger_reverse.add_point(detector.pixels, color=(255,0,0))

            detector_label = detector.node_id
            trace(logger, ORIGIN, detector_label, detector.node_id, "init_trace", n=pixel_rays.x.size)
            detector._reverse_trace_data = self._recursive_path_trace(detector=detector, origin=detector.pixels, direction=pixel_rays, bounce=0, transmission_depth=0, recursion_enum="START", path=detector_label).rays

    def _recursive_path_trace(self, detector: Detector, origin: Vector, direction: Vector, bounce: int, transmission_depth: int, recursion_enum: str, source: Source = None, path: str = "") -> RayContribution:

        self.scene.counter += 1
        from_label = most_recent_origin(path)
        trace(logger, LEG, from_label, recursion_enum, "reverse_leg", hop=self.scene.counter, b=bounce, d=transmission_depth, path=path)

        rays = Vector(np.zeros(direction.x.shape), np.zeros(direction.y.shape), np.zeros(direction.z.shape))

        # The `End` vertex of the state tabulation, here: the sources in direct view from this vertex.
        end: NDArray[np.bool_] = np.zeros(direction.x.shape, dtype=bool)
        end_sources: list = []

        #
        # End: source illumination
        #

        for source in self.scene.sources:

            # for reverse traces, check to see if ray `origin` is in direct view of a source.

            direction_to_source: Vector = source.center - origin
            direction_to_source_unit: Vector = direction_to_source.norm()
            intersections_blocking_source: list[NDArray[np.float64]] = [element.intersect(origin, direction_to_source_unit) for element in self.scene.elements]
            minimum_distances_with_standoff: NDArray[np.float64] = reduce(np.minimum, intersections_blocking_source)
            distances_to_source = direction_to_source.magnitude()
            intersection_point_illuminated: NDArray[np.bool_] = minimum_distances_with_standoff >= distances_to_source

            # rays that can "see" the source
            intersection_point_illuminated = intersection_point_illuminated & source.end_mask(origin, direction_to_source_unit)

            if recursion_enum == 'START':
                ray_intersects_detector_surface = detector.pointing_direction.dot(direction_to_source) > 0
                intersection_point_illuminated = intersection_point_illuminated & ray_intersects_detector_surface

                # rays valid from `start`
                intersection_point_illuminated = intersection_point_illuminated & self.start_mask

            if np.sum(intersection_point_illuminated) < 1:
                continue

            trace(logger, CONTEXT, from_label, source.node_id, "query_visibility", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=intersection_point_illuminated)

            direction_to_source_minima: Vector = direction_to_source.extract(intersection_point_illuminated)
            origin_point_illuminated: Vector = origin.extract(intersection_point_illuminated)
            intersection_to_source: Vector = origin_point_illuminated + direction_to_source_minima

            self.scene.ray_debugger_reverse.add_vector(start_point=origin_point_illuminated, end_point=intersection_to_source, color=(255,0,255)) # to sources

            end_sources.append({'source': source, 'direction_to_source_unit': direction_to_source_unit, 'intersection_point_illuminated': intersection_point_illuminated})
            end |= intersection_point_illuminated

        # `reached_source`: the rays whose route ended at an `End` vertex, growing
        # with every child that reached one. See `RayContribution`
        reached_source: NDArray[np.bool_] = end.copy()

        #
        # emission
        #

        # The Emission shader belongs to the START vertex's `End` alone (state tabulation)
        if recursion_enum == 'START' and end_sources:
            ray_data = detector._emission_model(detector.pointing_direction, end_sources)
            trace(logger, SHADERS, from_label, detector.node_id, "emission_model", hop=self.scene.counter, b=bounce, d=transmission_depth, src=len(end_sources))
            # `ray_data` is scored over every ray of this leg: multiply by `end`, do not `place`.
            rays += ray_data * end

        #
        # reflections and transmissions
        #

        distances: list[NDArray[np.float64]] = [element.intersect(origin, direction) for element in self.scene.elements]
        minimum_distances: NDArray[np.float64] = reduce(np.minimum, distances)

        # a leg with no geometry in front of it escapes to infinity and stops here
        escaped_rays: NDArray[np.bool_] = minimum_distances == limits.INFINITE
        if np.any(escaped_rays):
            trace(logger, TERMINATION, from_label, INFINITY_TARGET, "ray_escaped", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=escaped_rays)

        for element, distance in zip(self.scene.elements, distances):

            hit: NDArray[np.bool_] = (minimum_distances != limits.INFINITE) & (distance == minimum_distances)

            if np.any(hit):

                start_point: Vector = origin.extract(hit)
                incident_ray: Vector = direction.extract(hit)
                ray_travel_distance: NDArray[np.float64] = extract(hit, distance)

                intersection_point: Vector = start_point + incident_ray * ray_travel_distance

                #
                # this wall, and the two media it divides
                #

                inside_a_volume: bool = recursion_enum in ['TRANS-IN', 'SUBSURF-REFLECT']
                surface_normal_at_intersection: Vector = element.compute_inward_normal(intersection_point) if inside_a_volume else element.compute_outward_normal(intersection_point)

                # the medium the ray is IN, and the medium it heads INTO at this wall
                n_from, n_to = (element.refractive_index, self.scene.refractive_index) if inside_a_volume else (self.scene.refractive_index, element.refractive_index)

                # An OPAQUE element has no refractive index in this framework: its reflection
                # weight is 1, and its look is the surface model's job.
                if element.transparent:
                    reflect_weight, transmit_weight = optics.fork_weights(incident_ray, surface_normal_at_intersection, n_from, n_to)
                else:
                    reflect_weight, transmit_weight = 1.0, 1.0

                #
                # transmission from volume
                #

                beyond: RayContribution = dark_contribution(hit.shape)
                exit_fork_mask: NDArray[np.bool_] = hit

                if inside_a_volume and transmission_depth < limits.MAX_TRANSMISSION_DEPTH:
                    beyond, exit_fork_mask = self._transmit_fork(
                        detector, source, element, path, hit, incident_ray,
                        surface_normal_at_intersection, intersection_point,
                        n_from, n_to, T_OUT, from_label, bounce, transmission_depth)

                    # the fork's proof joins this leg's, in this leg's index space
                    reached_source |= place_mask(beyond.reached_source, exit_fork_mask)

                elif inside_a_volume:
                    # inside a volume, but the transmission budget is spent: this fork dies here
                    trace(logger, TERMINATION, from_label, element.node_id, "transmit_budget_exhausted", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit)

                #
                # transmission into volume
                #

                if (element.transparent and not inside_a_volume) and transmission_depth < limits.MAX_TRANSMISSION_DEPTH:
                    entering, enter_fork_mask = self._transmit_fork(
                        detector, source, element, path, hit, incident_ray,
                        surface_normal_at_intersection, intersection_point,
                        n_from, n_to, T_IN, from_label, bounce, transmission_depth)

                    # the fork's proof joins this leg's, in this leg's index space
                    reached_source |= place_mask(entering.reached_source, enter_fork_mask)

                    #
                    # transmission INTO the volume: the Transmission shader's other hop
                    #

                    # A volume is crossed by TWO `Transmit` transitions - this `T_IN` hop and the
                    # `T_OUT` hop below - so one traversal carries two `transmission_model` records.
                    # The gate is `reached_source`, like the far wall's (see `RayContribution`);
                    # the child's fork-space data is relabeled into this surface's index space.
                    entering_sources, entering_reached, entering_rays = relabel_contribution(entering, enter_fork_mask, hit)

                    if np.any(entering_reached):

                        # This hop ends at the wall it crossed; the far wall's call measures the in-volume path.
                        tinted_rays = detector._transmission_model(
                            element, intersection_point, intersection_point,
                            entering_sources, entering_rays, hit)
                        trace(logger, SHADERS, from_label, element.node_id, "transmission_model", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit, src=len(entering_sources) + int(carries_light(entering_rays)))
                        rays += (tinted_rays * transmit_weight).place(hit)

                elif element.transparent and not inside_a_volume:
                    # transparent, but the transmission budget is spent: this fork dies here
                    trace(logger, TERMINATION, from_label, element.node_id, "transmit_budget_exhausted", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit)

                #
                # transmission FROM the volume: the Transmission shader at the wall it leaves
                #

                if inside_a_volume:

                    self.scene.ray_debugger_reverse.add_vector(start_point=start_point, end_point=intersection_point, color=(255,0,0) if recursion_enum == 'SUBSURF-REFLECT' else (0,255,255)) # subsurface (red) / transmitted (cyan)

                    # The exit fork's data, relabeled into this surface's index space; a wall whose
                    # fork total-reflects every ray yields all-empty and runs no model.
                    beyond_sources, beyond_reached, beyond_rays = relabel_contribution(beyond, exit_fork_mask, hit)

                    # Runs only where light crossed: the gate is `reached_source`, not the
                    # rays that arrived (see `RayContribution`).
                    if np.any(beyond_reached):

                        tinted_rays = detector._transmission_model(element, start_point, intersection_point, beyond_sources, beyond_rays, hit)
                        trace(logger, SHADERS, from_label, element.node_id, "transmission_model", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit, src=len(beyond_sources) + int(carries_light(beyond_rays)))
                        rays += (tinted_rays * transmit_weight).place(hit)


                #
                # surface and subsurface reflection
                #

                if not inside_a_volume:
                    self.scene.ray_debugger_reverse.add_vector(start_point=start_point, end_point=intersection_point, color=(0,0,255)) # a leg in the surrounding medium (blue): the sensor's first leg, and every leg that has left a volume - not only reflections

                if bounce >= limits.BOUNCE_COUNT:
                    # the bounce budget is spent at this surface, so this leg ends here
                    trace(logger, TERMINATION, from_label, element.node_id, "bounces_exhausted", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit)

                # This mask is every ray of `hit` except at an index-matched surface, which
                # reflects nothing (`r` is 0) and so forks no reflection leg (state tabulation).
                takes_reflect: NDArray[np.bool_] = np.broadcast_to(np.asarray(reflect_weight) > 0, incident_ray.x.shape)
                reflect_fork_mask: NDArray[np.bool_] = place_mask(takes_reflect, hit)

                if bounce < limits.BOUNCE_COUNT and np.any(takes_reflect):

                    intersection_point_with_standoff: Vector = intersection_point + surface_normal_at_intersection * self.scene.standoff_distance
                    direction_to_origin_unit: Vector = (detector.position - intersection_point).norm()

                    traversal = R_INT if inside_a_volume else R_EXT
                    e = "SUBSURF-REFLECT" if inside_a_volume else "SURF-REFLECT"

                    # Every leg is logged, contributing or dead; a leg that found no source runs no model.
                    trace(logger, INTERSECT, from_label, element.node_id, traversal, hop=self.scene.counter, b=bounce, d=transmission_depth, mask=reflect_fork_mask)

                    reflected_ray = optics.reflected_ray(incident_ray, surface_normal_at_intersection)
                    reflected = self._recursive_path_trace(detector, intersection_point_with_standoff.extract(takes_reflect), reflected_ray.extract(takes_reflect), bounce + 1, transmission_depth, recursion_enum=e, source=source, path=extend_path(path, traversal, element.node_id))

                    # the fork's proof joins this leg's, in this leg's index space
                    reached_source |= place_mask(reflected.reached_source, reflect_fork_mask)

                    # The child's answer, relabeled into this surface's index space.
                    # This term is gated on `contributed`: its VALUE is the rays the leg carried.
                    # The highlight of a source seen BY a reflection leg is README roadmap 14.
                    reflected_contributed: NDArray[np.bool_] = relabel_mask(reflected.contributed, reflect_fork_mask, hit)
                    reflected_rays: Vector = relabel_vector(reflected.rays, reflect_fork_mask, hit)

                    if np.any(reflected_contributed):

                        #
                        # reflection of the light the bounce brought back
                        #

                        shaded_rays = detector._reflection_model(element,
                                                                intersection_point,
                                                                surface_normal_at_intersection,
                                                                incident_ray * -1,
                                                                [{'source': element,
                                                                  'direction_to_source_unit': reflected_ray,
                                                                  'intersection_point_illuminated': reflected_contributed}],
                                                                hit)


                        trace(logger, SHADERS, from_label, element.node_id, "reflection_model", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit, src=1)
                        rays += (shaded_rays * reflected_rays * reflect_weight).place(hit)

                    # Second, check for direct illumination from sources at this surface
                    for source in self.scene.sources:

                        # only call reflection model if the point of reflection is illuminated. otherwise cast a shadow.

                        direction_to_source: Vector = source.center - intersection_point
                        direction_to_source_unit: Vector = direction_to_source.norm()
                        intersections_blocking_source: list[NDArray[np.float64]] = [element.intersect(intersection_point_with_standoff, direction_to_source_unit) for element in self.scene.elements]
                        minimum_distances_with_standoff: NDArray[np.float64] = reduce(np.minimum, intersections_blocking_source)
                        distances_to_source = direction_to_source.magnitude()
                        intersection_point_illuminated: NDArray[np.bool_] = minimum_distances_with_standoff >= distances_to_source

                        if np.sum(intersection_point_illuminated) < 1:
                            continue

                        # the leg departs this surface on a visibility query, so `from:` is the
                        # element being shaded: this record is the shadow test's pass/fail marker
                        trace(logger, CONTEXT, element.node_id, source.node_id, "query_visibility", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=intersection_point_illuminated)

                        self.scene.intersection_map.append({'source': source, 'direction_to_source_unit': direction_to_source_unit, 'intersection_point_illuminated': intersection_point_illuminated})

                    if self.scene.intersection_map:

                        #
                        # reflection
                        #

                        direct_illum_rays = detector._reflection_model(element,
                                                                intersection_point,
                                                                surface_normal_at_intersection,
                                                                direction_to_origin_unit,
                                                                self.scene.intersection_map,
                                                                hit)
                        trace(logger, SHADERS, from_label, element.node_id, "reflection_model", hop=self.scene.counter, b=bounce, d=transmission_depth, mask=hit, src=len(self.scene.intersection_map))
                        rays += (direct_illum_rays * reflect_weight).place(hit)

                    self.scene.intersection_map.clear()

        # `contributed`: the rays here are nonzero; `reached_source`: a route through here ended at a source.
        contributed: NDArray[np.bool_] = (rays.x != 0) | (rays.y != 0) | (rays.z != 0)

        return RayContribution(rays=rays, contributed=contributed,
                               reached_source=reached_source, sources=end_sources)

    def _transmit_fork(self, detector, source, element, path, hit, incident_ray,
                       surface_normal_at_intersection, intersection_point,
                       n_from, n_to, traversal, from_label, bounce, transmission_depth) -> tuple[RayContribution, NDArray[np.bool_]]:
        """Walk one transmission fork across a wall: TIR-gated, logged, recursed.

        Returns (contribution, fork_mask). The tabulation offers `Reflect (TIR)`
        at ANY translucent wall, not only at the wall a ray leaves: a volume LESS
        dense than the medium around it total-reflects at its entrance too, and
        past the critical angle no ray takes the fork - no INTERSECT record is
        logged, the contribution is `dark_contribution` and the mask is `hit`
        itself, so the caller's `reached_source` union and relabel are no-ops.
        A sphere denser than the air around it never reaches that angle at its
        far wall (entering one, sin(theta_t) = sin(theta_i)/n <= 1/n =
        sin(theta_critical), and the internal incidence at every wall equals
        theta_t), so the guard is silent for the spheres of the refraction tests;
        the void in water of `tests/test_reverse_trace_forks.py` is the geometry
        that spends it.
        """
        forks: NDArray[np.bool_] = ~optics.total_internal_reflection(incident_ray, surface_normal_at_intersection, n_from, n_to)

        if not np.any(forks):
            return dark_contribution(hit.shape), hit

        # The transmitted direction is computed for fork-taking rays only: past the
        # critical angle it does not exist, and the raw sqrt yields nan.
        intersection_point_with_standoff: Vector = (intersection_point - surface_normal_at_intersection * self.scene.standoff_distance).extract(forks)
        transmitted = optics.transmitted_ray(incident_ray.extract(forks), surface_normal_at_intersection.extract(forks), n_from, n_to)
        fork_mask: NDArray[np.bool_] = place_mask(forks, hit)

        trace(logger, INTERSECT, from_label, element.node_id, traversal, hop=self.scene.counter, b=bounce, d=transmission_depth, mask=fork_mask)

        child = self._recursive_path_trace(
            detector, intersection_point_with_standoff, transmitted,
            bounce, transmission_depth + 1,
            recursion_enum="TRANS-OUT" if traversal == T_OUT else "TRANS-IN",
            source=source, path=extend_path(path, traversal, element.node_id))
        return child, fork_mask
