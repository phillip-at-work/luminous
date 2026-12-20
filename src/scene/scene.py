from functools import reduce
from typing import NamedTuple
import numpy as np
from numpy.typing import NDArray
import time
import atexit

from ..math.vector import Vector
from ..math.tools import extract
from ..element.detector import Detector
from ..element.element import Element
from ..element.source import Source
from ..utilities.ray_debugger import NullRayDebugger, ConcreteRayDebugger

from ..utilities.logconfig import (
    setup_logging,
    trace,
    extend_path,
    most_recent_origin,
    read_log_table,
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
import logging
logger = logging.getLogger(__name__)

INFINITE = 1.0e39
BOUNCE_COUNT = 10
MAX_TRANSMISSION_DEPTH = 50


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


class Scene:

    def __init__(self, reverse_trace=True, index_of_refraction=1, log_level=logging.CRITICAL, log_file="luminous.log", standoff_distance=1e-5) -> None:
        setup_logging(level=log_level, log_file=log_file)
        self.log_file = log_file
        self.start_time = None
        self.refractive_index = index_of_refraction
        self.REVERSE_TRACE = reverse_trace
        self.elements = list()
        self.detectors = list()
        self.sources = list()
        self.elements_and_detectors = list()
        self.intersection_map = list()
        self.ray_debugger_reverse = NullRayDebugger()
        self.ray_debugger_forward = NullRayDebugger()
        self.counter = 0
        self.standoff_distance = standoff_distance

    def show_trace(self, types=None) -> str:
        """Print this scene's trace table to the terminal, and return the string."""
        table = read_log_table(self.log_file, types=types)
        print(table)
        return table

    def elaspsed_time(self):
        if self.start_time is None:
            raise ValueError('Timer has not been started. Call `elapsted_time` after calling `raytrace`.')
        return time.perf_counter() - self.start_time

    def attach_ray_debugger(self, path="./results", filename="debug_ray_trace", display_3d_plot=True):
        self.ray_debugger_reverse = ConcreteRayDebugger()
        self.ray_debugger_forward = ConcreteRayDebugger()

        def plot_ray_trace_wrap_user_args():
            self.ray_debugger_reverse.plot(path=path, filename=filename, display_3d_plot=display_3d_plot)
            self.ray_debugger_forward.plot(path=path, filename=filename, display_3d_plot=display_3d_plot)
        atexit.register(plot_ray_trace_wrap_user_args)

    def __iadd__(self, obj):

        self._check_identity(obj)

        if isinstance(obj, Element):
            self.elements.append(obj)
            if self.REVERSE_TRACE:
                self.ray_debugger_reverse.add_element(obj, color=(255,215,0)) # scene elements (gold)
            else:
                self.ray_debugger_forward.add_element(obj, color=(255,215,0)) # scene elements (gold)
        elif isinstance(obj, Source):
            self.sources.append(obj)
        elif isinstance(obj, Detector):
            self.detectors.append(obj)
        else:
            raise TypeError("Only Elements, Sources, and Detectors can be added to Scenes!")

        return self

    def _check_identity(self, obj) -> None:
        """Reject a node this Scene cannot name, or has already named twice."""
        if not hasattr(obj, 'node_id'):
            return

        node_id = obj.node_id
        if node_id is None:
            raise ValueError(
                f"{type(obj).__name__} has no `node_id`; a blank id erases the `from` and "
                "`target` cells of every record it appears in, so no ray can be traced back to it"
            )

        for existing in self.elements + self.sources + self.detectors:
            if existing.node_id == node_id:
                raise ValueError(
                    f"node_id {node_id!r} is already used by a {type(existing).__name__} "
                    "in this Scene; trace records name nodes by id, so ids must be unique"
                )

    def raytrace(self):
        self.start_time = time.perf_counter()

        self.elements_and_detectors = self.elements + self.detectors

        # reverse ray trace, from detector to source
        if self.REVERSE_TRACE:

            for source in self.sources:

                # ray debugger
                self.ray_debugger_reverse.add_element(source, color=(0,50,150))

            for detector in self.detectors:

                detector.pixels = detector.create_screen_coord()
                pixel_rays = detector._compute_initial_ray_directions(detector.pixels)

                # ray debugger
                detector_pointing_dir: Vector = detector.position + detector.pointing_direction
                self.ray_debugger_reverse.add_point(detector.position, color=(0, 255, 0))
                self.ray_debugger_reverse.add_vector(start_point=detector.position, end_point=detector_pointing_dir, color=(255, 0, 0))
                self.ray_debugger_reverse.add_point(detector.pixels, color=(255,0,0))

                detector_label = detector.node_id
                trace(logger, ORIGIN, detector_label, detector.node_id, "init_trace", n=pixel_rays.x.size)
                detector._reverse_trace_data = self._reverse_recursive_path_trace(detector=detector, origin=detector.pixels, direction=pixel_rays, bounce=0, transmission_depth=0, recursion_enum="START", path=detector_label).rays

        # forward ray trace, from source to detector
        if not self.REVERSE_TRACE:

            # TODO
            # intersection-finding in path trace should detect SceneElements and Detectors
            # making it unnecessary to have a nested loop
            # would instead iterate over sources only.
            # probably still iterate over detectors once just to plot ray debugging

            for source in self.sources:

                source.pixels = source.create_screen_coord()
                pixel_rays = source._compute_initial_ray_directions(source.pixels)

                # ray debugger
                self.ray_debugger_reverse.add_point(source.pixels, color=(255,0,0))
            
                for detector in self.detectors:

                    detector.compute_surface_definition()
                    detector.pixels = source.pixels

                    # ray debugger
                    source_pointing_dir: Vector = source.position + source.pointing_direction
                    self.ray_debugger_reverse.add_point(source.position, color=(0, 255, 100))
                    self.ray_debugger_reverse.add_vector(start_point=source.position, end_point=source_pointing_dir, color=(255, 100, 0))
                    self.ray_debugger_reverse.add_point(source.pixels, color=(255,100,0))
                    self.ray_debugger_reverse.add_element(detector, color=(0,50,150))

                    source_label = source.node_id
                    trace(logger, ORIGIN, source_label, detector.node_id, "init_trace", n=pixel_rays.x.size)
                    self._forward_recursive_path_trace(detector=detector, origin=source.pixels, direction=pixel_rays, bounce=0, recursion_enum="START", source=source, path=source_label)

    def _forward_recursive_path_trace(self, detector: Detector, origin: Vector, direction: Vector, bounce: int, recursion_enum: str, source: Source = None, path: str = ""):

            self.counter += 1
            from_label = most_recent_origin(path)
            trace(logger, LEG, from_label, recursion_enum, "forward_leg", hop=self.counter, b=bounce, path=path)

            #
            # detection
            #

            # if not self.REVERSE_TRACE:

            #     for detector in self.detectors:
                    
            #         # for reverse traces, check to see if ray `origin` is in direct view of a source.

            #         direction_to_detector: Vector = source.center - origin
            #         direction_to_source_unit: Vector = direction_to_detector.norm()
            #         intersections_blocking_source: list[NDArray[np.float64]] = [element.intersect(origin, direction_to_source_unit) for element in self.elements]
            #         minimum_distances_with_standoff: NDArray[np.float64] = reduce(np.minimum, intersections_blocking_source)
            #         distances_to_source = direction_to_detector.magnitude()
            #         intersection_point_illuminated: NDArray[np.bool_] = minimum_distances_with_standoff >= distances_to_source

            #         if recursion_enum == 'START':
            #             ray_intersects_detector_surface = detector.pointing_direction.dot(direction_to_detector) > 0
            #             intersection_point_illuminated = intersection_point_illuminated & ray_intersects_detector_surface

            #         if np.sum(intersection_point_illuminated) < 1:
            #             continue

            #         direction_to_source_minima: Vector = direction_to_detector.extract(intersection_point_illuminated)
            #         origin_point_illuminated: Vector = origin.extract(intersection_point_illuminated)
            #         intersection_to_source: Vector = origin_point_illuminated + direction_to_source_minima

            #         self.ray_debugger_reverse.add_vector(start_point=origin_point_illuminated, end_point=intersection_to_source, color=(255,0,255)) # to sources

            #         self.intersection_map.append({'source': source, 'direction_to_source_unit': direction_to_source_unit, 'intersection_point_illuminated': intersection_point_illuminated})

            #         # # store rays for forward tracing
            #         # r = (origin_point_illuminated - intersection_to_source).norm()
            #         # source._enqueue_rays(origin=intersection_to_source, direction=r, detector=detector)

            #
            # reflections and transmissions
            #

            # TODO _reflection_model operates on the detector.pixels data structure directly
            # the boolean array indicating detector intersections will simply mask this data structure
            # and then detector.view_data will do the final integration
            # but this intersection logic will probably also need to independently record the ray trajectories?

            # TODO or I guess I can just do [detector.intersect(origin, direction) for detector in self.detectors]
            # does this suggeset I don't need a nested for loop `for source... for detector`?
            # I think I can avoid the nested for loop if I can know what type of detector I'm pointed at, so I can call the correct detector
            # but I suppose the expense of calling ~1-20 detectors is less than the ugly code it would generate here?
            # also - how can I allow to detectors to occupy the same space or allow rays to pass through detectors to hit other detectors

            # TODO conduct this calculation with self.elements + self.detectors?
            # possible to distinguish between object type SceneElement versus Detector?
            # if so, process `hit` as `hit_element` and then `hit_detector`?


            distances: list[NDArray[np.float64]] = [item.intersect(origin, direction) for item in self.elements_and_detectors]
            minimum_distances: NDArray[np.float64] = reduce(np.minimum, distances)
            
            for item, distance in zip(self.elements_and_detectors, distances):

                hit: NDArray[np.bool_] = (minimum_distances != INFINITE) & (distance == minimum_distances)

                # hit_detector: NDArray[np.bool_] = (minimum_distances != INFINITE) & (distance == minimum_distances) & (item is Detector)
                # hit_element: NDArray[np.bool_] = (minimum_distances != INFINITE) & (distance == minimum_distances) & (item is SceneElement)

                # if np.any(hit_detector):
                    # new intersection logic for detector
                # if np.any(hit_element):
                    # existing logic

                if np.any(hit):

                    start_point: Vector = origin.extract(hit)
                    incident_ray: Vector = direction.extract(hit)
                    ray_travel_distance: NDArray[np.float64] = extract(hit, distance)

                    intersection_point: Vector = start_point + incident_ray * ray_travel_distance
                
                    #
                    # transmission from volume
                    #

                    if recursion_enum in ['TRANS-IN', 'SUBSURF-REFLECT'] and bounce < BOUNCE_COUNT:

                        surface_normal_at_intersection: Vector = element.compute_inward_normal(intersection_point)
                        intersection_point_with_standoff: Vector = intersection_point - surface_normal_at_intersection * self.standoff_distance
                        
                        transmitted_ray = self._transmitted_ray(
                                incident_ray,
                                surface_normal_at_intersection,
                                element.refractive_index,
                                self.refractive_index
                            )
                        
                        trace(logger, INTERSECT, from_label, item.node_id, T_OUT, hop=self.counter, b=bounce, mask=hit)

                        self._forward_recursive_path_trace(detector, intersection_point_with_standoff, transmitted_ray, bounce, recursion_enum="TRANS-OUT", source=source, path=extend_path(path, T_OUT, item.node_id))

                    elif recursion_enum in ['TRANS-IN', 'SUBSURF-REFLECT']:
                        # inside a volume, but the bounce budget is spent: this fork dies here
                        trace(logger, TERMINATION, from_label, item.node_id, "bounces_exhausted", hop=self.counter, b=bounce, mask=hit)

                    #
                    # transmission into volume
                    #

                    if (element.transparent and recursion_enum not in ['TRANS-IN', 'SUBSURF-REFLECT']) and bounce < BOUNCE_COUNT:
                            
                        surface_normal_at_intersection: Vector = element.compute_outward_normal(intersection_point)
                        intersection_point_with_standoff: Vector = intersection_point - surface_normal_at_intersection * self.standoff_distance
                        
                        transmitted_ray = self._transmitted_ray(
                                incident_ray,
                                surface_normal_at_intersection,
                                self.refractive_index,
                                element.refractive_index
                            )
                        
                        trace(logger, INTERSECT, from_label, item.node_id, T_IN, hop=self.counter, b=bounce, mask=hit)

                        self._forward_recursive_path_trace(detector, intersection_point_with_standoff, transmitted_ray, bounce, recursion_enum="TRANS-IN", source=source, path=extend_path(path, T_IN, item.node_id))

                    elif element.transparent and recursion_enum not in ['TRANS-IN', 'SUBSURF-REFLECT']:
                        trace(logger, TERMINATION, from_label, item.node_id, "bounces_exhausted", hop=self.counter, b=bounce, mask=hit)

                    #
                    # surface and subsurface reflection
                    #

                    if bounce < BOUNCE_COUNT:

                        if recursion_enum == 'SUBSURF-REFLECT' or recursion_enum == 'TRANS-IN':

                            if recursion_enum == 'SUBSURF-REFLECT':
                                color = (255,0,0) # subsurface reflected ray (red)
                            elif recursion_enum == 'TRANS-IN':
                                color = (0,255,255) # transmitted ray (cyan)

                            self.ray_debugger_reverse.add_vector(start_point=start_point, end_point=intersection_point, color=color)
                            surface_normal_at_intersection: Vector = element.compute_inward_normal(intersection_point)
                            #
                            # transmission
                            #
                            detector._transmission_model(element, start_point, intersection_point, hit)
                            trace(logger, SHADERS, from_label, item.node_id, "transmission_model", hop=self.counter, b=bounce, mask=hit)

                        else:

                            self.ray_debugger_reverse.add_vector(start_point=start_point, end_point=intersection_point, color=(0,0,255)) # surface reflected ray (blue)
                            surface_normal_at_intersection: Vector = element.compute_outward_normal(intersection_point)

                        intersection_point_with_standoff: Vector = intersection_point + surface_normal_at_intersection * self.standoff_distance
                        direction_to_origin_unit: Vector = (detector.position - intersection_point).norm()

                        #
                        # reflection
                        #
                        detector._reflection_model(element,
                                                    intersection_point,
                                                    surface_normal_at_intersection,
                                                    direction_to_origin_unit,
                                                    self.intersection_map,
                                                    hit)
                        trace(logger, SHADERS, from_label, item.node_id, "reflection_model", hop=self.counter, b=bounce, mask=hit, src=len(self.intersection_map))

                        reflected_ray = self._reflected_ray(incident_ray, surface_normal_at_intersection)

                        traversal = R_INT if recursion_enum in ["TRANS-IN", "SUBSURF-REFLECT"] else R_EXT
                        e = "SUBSURF-REFLECT" if recursion_enum in ["TRANS-IN", "SUBSURF-REFLECT"] else "SURF-REFLECT"
                        trace(logger, INTERSECT, from_label, item.node_id, traversal, hop=self.counter, b=bounce, mask=hit)

                        self._forward_recursive_path_trace(detector, intersection_point_with_standoff, reflected_ray, bounce + 1, recursion_enum=e, source=source, path=extend_path(path, traversal, item.node_id))

                        # NOTE not sure if the existing `transmission from volume` is sufficient to allow rays to transmit and reflect for enum `SUBSURF-REFLECT`

                    else:
                        trace(logger, TERMINATION, from_label, item.node_id, "bounces_exhausted", hop=self.counter, b=bounce, mask=hit)

    def _reverse_recursive_path_trace(self, detector: Detector, origin: Vector, direction: Vector, bounce: int, transmission_depth: int, recursion_enum: str, source: Source = None, path: str = "") -> RayContribution:

        self.counter += 1
        from_label = most_recent_origin(path)
        trace(logger, LEG, from_label, recursion_enum, "reverse_leg", hop=self.counter, b=bounce, d=transmission_depth, path=path)

        rays = Vector(np.zeros(direction.x.shape), np.zeros(direction.y.shape), np.zeros(direction.z.shape))

        # `End` of the state tabulation, at this vertex: the sources in direct view
        # from here, and the rays that see them. It seeds `reached_source`, the
        # proof the parent shades on, and it gates the START vertex's emission.
        end: NDArray[np.bool_] = np.zeros(direction.x.shape, dtype=bool)
        end_sources: list = []

        #
        # End: source illumination
        #

        for source in self.sources:

            # for reverse traces, check to see if ray `origin` is in direct view of a source.

            direction_to_source: Vector = source.center - origin
            direction_to_source_unit: Vector = direction_to_source.norm()
            intersections_blocking_source: list[NDArray[np.float64]] = [element.intersect(origin, direction_to_source_unit) for element in self.elements]
            minimum_distances_with_standoff: NDArray[np.float64] = reduce(np.minimum, intersections_blocking_source)
            distances_to_source = direction_to_source.magnitude()
            intersection_point_illuminated: NDArray[np.bool_] = minimum_distances_with_standoff >= distances_to_source

            if recursion_enum == 'START':
                ray_intersects_detector_surface = detector.pointing_direction.dot(direction_to_source) > 0
                intersection_point_illuminated = intersection_point_illuminated & ray_intersects_detector_surface

            if np.sum(intersection_point_illuminated) < 1:
                continue

            trace(logger, CONTEXT, from_label, source.node_id, "query_visibility", hop=self.counter, b=bounce, d=transmission_depth, mask=intersection_point_illuminated)

            direction_to_source_minima: Vector = direction_to_source.extract(intersection_point_illuminated)
            origin_point_illuminated: Vector = origin.extract(intersection_point_illuminated)
            intersection_to_source: Vector = origin_point_illuminated + direction_to_source_minima

            self.ray_debugger_reverse.add_vector(start_point=origin_point_illuminated, end_point=intersection_to_source, color=(255,0,255)) # to sources

            end_sources.append({'source': source, 'direction_to_source_unit': direction_to_source_unit, 'intersection_point_illuminated': intersection_point_illuminated})
            end |= intersection_point_illuminated

            # # store rays for forward tracing
            # r = (origin_point_illuminated - intersection_to_source).norm()
            # source._enqueue_rays(origin=intersection_to_source, direction=r, detector=detector)

        # The proof this leg's PARENT shades on: the rays of this leg whose route
        # ended at an `End` vertex. It begins as `end` - a source in direct view from
        # here - and grows with every child that reached one. It is not `contributed`:
        # a tint may annihilate the light it is given (a glass that passes no red under
        # a lamp that emits no green), and a chain that is complete but dark is still
        # complete. See `RayContribution`.
        reached_source: NDArray[np.bool_] = end.copy()

        #
        # emission
        #

        # the sensor's own term, and the state tabulation gives the Emission shader to
        # the `End` of the START vertex alone: a bounce vertex gathers light through the
        # surface model of the wall it struck, never through an emission of its own
        if recursion_enum == 'START' and end_sources:
            ray_data = detector._emission_model(detector.pointing_direction, end_sources)
            trace(logger, SHADERS, from_label, detector.node_id, "emission_model", hop=self.counter, b=bounce, d=transmission_depth, src=len(end_sources))
            # `ray_data` is scored over every ray of this leg, so the mask is a
            # multiplier here, not a `place`: the rays that see no source get zero,
            # and the ones that do keep their own value, in their own slot.
            rays += ray_data * end

        #
        # reflections and transmissions
        #

        distances: list[NDArray[np.float64]] = [element.intersect(origin, direction) for element in self.elements]
        minimum_distances: NDArray[np.float64] = reduce(np.minimum, distances)

        # a leg with no geometry in front of it escapes to infinity and stops here
        escaped_rays: NDArray[np.bool_] = minimum_distances == INFINITE
        if np.any(escaped_rays):
            trace(logger, TERMINATION, from_label, INFINITY_TARGET, "ray_escaped", hop=self.counter, b=bounce, d=transmission_depth, mask=escaped_rays)
        
        for element, distance in zip(self.elements, distances):

            hit: NDArray[np.bool_] = (minimum_distances != INFINITE) & (distance == minimum_distances)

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
                n_from, n_to = (element.refractive_index, self.refractive_index) if inside_a_volume else (self.refractive_index, element.refractive_index)

                # Fresnel governs a wall only where there is an index boundary. An OPAQUE
                # element has no refractive index in this framework, so a reflection off it
                # carries all of the light it gathers: its look is the surface model's job.
                if element.transparent:
                    reflect_weight, transmit_weight = self._fork_weights(incident_ray, surface_normal_at_intersection, n_from, n_to)
                else:
                    reflect_weight, transmit_weight = 1.0, 1.0

                #
                # transmission from volume
                #

                beyond: RayContribution = dark_contribution(hit.shape)
                exit_fork_mask: NDArray[np.bool_] = hit

                if inside_a_volume and transmission_depth < MAX_TRANSMISSION_DEPTH:
                    beyond, exit_fork_mask = self._transmit_fork(
                        detector, source, element, path, hit, incident_ray,
                        surface_normal_at_intersection, intersection_point,
                        n_from, n_to, T_OUT, from_label, bounce, transmission_depth)

                    # the fork's proof joins this leg's, in this leg's index space
                    reached_source |= place_mask(beyond.reached_source, exit_fork_mask)

                elif inside_a_volume:
                    # inside a volume, but the transmission budget is spent: this fork dies here
                    trace(logger, TERMINATION, from_label, element.node_id, "transmit_budget_exhausted", hop=self.counter, b=bounce, d=transmission_depth, mask=hit)

                #
                # transmission into volume
                #

                if (element.transparent and not inside_a_volume) and transmission_depth < MAX_TRANSMISSION_DEPTH:
                    entering, enter_fork_mask = self._transmit_fork(
                        detector, source, element, path, hit, incident_ray,
                        surface_normal_at_intersection, intersection_point,
                        n_from, n_to, T_IN, from_label, bounce, transmission_depth)

                    # the fork's proof joins this leg's, in this leg's index space
                    reached_source |= place_mask(entering.reached_source, enter_fork_mask)

                    #
                    # transmission INTO the volume: the Transmission shader's other hop
                    #

                    # The tabulation assigns the Transmission shader to the `Transmit`
                    # transition, and a volume is crossed by TWO of them - the hop in
                    # (`T_IN`, shaded here) and the hop out (`T_OUT`, shaded by the
                    # block below). Each wall therefore tints the light that crosses
                    # it, and one traversal of one element carries two
                    # `transmission_model` records: the pair of walls.
                    #
                    # The gate is the far wall's gate for the far wall's reason: the shader
                    # runs where light crosses, and light crosses where the chain on the far
                    # side of this wall ENDED AT a source - the `End` vertex at the far end
                    # of the volume, a bounce gathered beyond it, a source in direct view of
                    # the vertex just inside this wall. The proof is `reached_source`, not
                    # the rays that arrived: a tint can annihilate what it is given (a
                    # glass that passes no red under a lamp that emits no green), and the
                    # transition still happened and its term still belongs in the sum. A leg
                    # sealed inside a volume that finds no source has no light to tint, mints
                    # nothing, and the wall it entered runs no model at all.
                    #
                    # The child's data arrives in the fork's index space, so it is
                    # re-expressed in this surface's space first: the identity when every
                    # ray entered, which is every ray of every scene that does not
                    # total-reflect at an entrance.
                    entering_sources, entering_reached, entering_rays = relabel_contribution(entering, enter_fork_mask, hit)

                    if np.any(entering_reached):

                        # This hop ends at the wall it crossed, so the segment it owns is
                        # that wall alone; the path travelled INSIDE the volume is measured
                        # by the far wall's own call, which owns the segment between walls.
                        tinted_rays = detector._transmission_model(
                            element, intersection_point, intersection_point,
                            entering_sources, entering_rays, hit)
                        trace(logger, SHADERS, from_label, element.node_id, "transmission_model", hop=self.counter, b=bounce, d=transmission_depth, mask=hit, src=len(entering_sources) + int(carries_light(entering_rays)))
                        rays += (tinted_rays * transmit_weight).place(hit)

                elif element.transparent and not inside_a_volume:
                    # transparent, but the transmission budget is spent: this fork dies here
                    trace(logger, TERMINATION, from_label, element.node_id, "transmit_budget_exhausted", hop=self.counter, b=bounce, d=transmission_depth, mask=hit)

                #
                # transmission FROM the volume: the Transmission shader at the wall it leaves
                #

                if inside_a_volume:

                    self.ray_debugger_reverse.add_vector(start_point=start_point, end_point=intersection_point, color=(255,0,0) if recursion_enum == 'SUBSURF-REFLECT' else (0,255,255)) # subsurface (red) / transmitted (cyan)

                    # the exit fork's data, in this surface's index space: the sources in
                    # direct view of the exit vertex - the `End` vertex of the chain - and
                    # the light the fork gathered from whatever it struck beyond that wall.
                    # A wall whose fork total-reflects every ray carries a dark contribution,
                    # so all three come out empty and no model runs.
                    beyond_sources, beyond_reached, beyond_rays = relabel_contribution(beyond, exit_fork_mask, hit)

                    # the Transmission shader tints light that crosses this volume, so it
                    # runs only where light crosses it: the far vertex has a source in view,
                    # or the leg beyond that wall gathered light from what it struck. The
                    # proof is `reached_source` and not the rays that arrived, because a
                    # tint can annihilate what it is given and the crossing still happened.
                    # A leg sealed inside a volume that finds no source has nothing to tint,
                    # and runs no model at all.
                    if np.any(beyond_reached):

                        tinted_rays = detector._transmission_model(element, start_point, intersection_point, beyond_sources, beyond_rays, hit)
                        trace(logger, SHADERS, from_label, element.node_id, "transmission_model", hop=self.counter, b=bounce, d=transmission_depth, mask=hit, src=len(beyond_sources) + int(carries_light(beyond_rays)))
                        rays += (tinted_rays * transmit_weight).place(hit)


                #
                # surface and subsurface reflection
                #

                if not inside_a_volume:
                    self.ray_debugger_reverse.add_vector(start_point=start_point, end_point=intersection_point, color=(0,0,255)) # a leg in the surrounding medium (blue): the sensor's first leg, and every leg that has left a volume - not only reflections

                if bounce >= BOUNCE_COUNT:
                    # the bounce budget is spent at this surface, so this leg ends here
                    trace(logger, TERMINATION, from_label, element.node_id, "bounces_exhausted", hop=self.counter, b=bounce, d=transmission_depth, mask=hit)

                # A fork that carries no light is not taken. The tabulation lists the
                # transitions a surface offers, and `Transmit (Brewster or Index-matched)`
                # is one of them: a wall whose index equals the medium around it reflects
                # exactly nothing (`r` is 0), and no row of the table offers such a
                # surface `Reflect`. So it forks no reflection leg, and no
                # `reflection_model` runs there to log a term of zero energy. An OPAQUE
                # wall carries the scalar weight 1 by definition, and a wall of any other
                # index reflects something at every angle, so this mask is every ray of
                # `hit` everywhere except at an index-matched surface.
                takes_reflect: NDArray[np.bool_] = np.broadcast_to(np.asarray(reflect_weight) > 0, incident_ray.x.shape)
                reflect_fork_mask: NDArray[np.bool_] = place_mask(takes_reflect, hit)

                if bounce < BOUNCE_COUNT and np.any(takes_reflect):

                    intersection_point_with_standoff: Vector = intersection_point + surface_normal_at_intersection * self.standoff_distance
                    direction_to_origin_unit: Vector = (detector.position - intersection_point).norm()

                    traversal = R_INT if inside_a_volume else R_EXT
                    e = "SUBSURF-REFLECT" if inside_a_volume else "SURF-REFLECT"

                    # the tree is walked and logged in full, contributing legs and dead ones
                    # alike: the log is the shape of the trace, and a leg that found no
                    # source is a fact about the scene worth reading. What it does not do,
                    # finding no source, is run a model.
                    trace(logger, INTERSECT, from_label, element.node_id, traversal, hop=self.counter, b=bounce, d=transmission_depth, mask=reflect_fork_mask)

                    reflected_ray = self._reflected_ray(incident_ray, surface_normal_at_intersection)
                    reflected = self._reverse_recursive_path_trace(detector, intersection_point_with_standoff.extract(takes_reflect), reflected_ray.extract(takes_reflect), bounce + 1, transmission_depth, recursion_enum=e, source=source, path=extend_path(path, traversal, element.node_id))

                    # the fork's proof joins this leg's, in this leg's index space
                    reached_source |= place_mask(reflected.reached_source, reflect_fork_mask)

                    # the child's answer, in this surface's index space: the identity when
                    # every ray of this hit reflects, which is every ray of every scene
                    # whose walls are not index-matched.
                    #
                    # This term is gated on `contributed`, not on `reached_source`, and it
                    # is the one place in the reverse tracer that is: the term's VALUE is
                    # the rays the leg carried, so where it carried none there is no
                    # term to record. A leg that reached a source at a bounce vertex carries
                    # the source's visibility, not its rays - the Emission shader belongs
                    # to the sensor's `End` vertex alone - and shading that is worth nothing
                    # is a row that lies. The highlight of a source seen by a reflection leg
                    # is the shader call that would need the leg's SOURCE list, and that is
                    # unimplemented (README roadmap).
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


                        trace(logger, SHADERS, from_label, element.node_id, "reflection_model", hop=self.counter, b=bounce, d=transmission_depth, mask=hit, src=1)
                        rays += (shaded_rays * reflected_rays * reflect_weight).place(hit)

                    # Second, check for direct illumination from sources at this surface
                    for source in self.sources:

                        # only call reflection model if the point of reflection is illuminated. otherwise cast a shadow.

                        direction_to_source: Vector = source.center - intersection_point
                        direction_to_source_unit: Vector = direction_to_source.norm()
                        intersections_blocking_source: list[NDArray[np.float64]] = [element.intersect(intersection_point_with_standoff, direction_to_source_unit) for element in self.elements]
                        minimum_distances_with_standoff: NDArray[np.float64] = reduce(np.minimum, intersections_blocking_source)
                        distances_to_source = direction_to_source.magnitude()
                        intersection_point_illuminated: NDArray[np.bool_] = minimum_distances_with_standoff >= distances_to_source

                        if np.sum(intersection_point_illuminated) < 1:
                            continue

                        # the leg departs this surface on a visibility query, so `from:` is the
                        # element being shaded: this record is the shadow test's pass/fail marker
                        trace(logger, CONTEXT, element.node_id, source.node_id, "query_visibility", hop=self.counter, b=bounce, d=transmission_depth, mask=intersection_point_illuminated)

                        self.intersection_map.append({'source': source, 'direction_to_source_unit': direction_to_source_unit, 'intersection_point_illuminated': intersection_point_illuminated})

                    if self.intersection_map:

                        #
                        # reflection
                        #

                        direct_illum_rays = detector._reflection_model(element,
                                                                intersection_point,
                                                                surface_normal_at_intersection,
                                                                direction_to_origin_unit,
                                                                self.intersection_map,
                                                                hit)
                        trace(logger, SHADERS, from_label, element.node_id, "reflection_model", hop=self.counter, b=bounce, d=transmission_depth, mask=hit, src=len(self.intersection_map))
                        rays += (direct_illum_rays * reflect_weight).place(hit)

                    self.intersection_map.clear()

                    # NOTE not sure if the existing `transmission from volume` is sufficient to allow rays to transmit and reflect for enum `SUBSURF-REFLECT`

        # what this vertex is worth, and what it proves about the light:
        # `contributed` says light reached this vertex from below, and
        # `reached_source` - this leg's `end` view unioned with every child's own -
        # says a route through here ENDED AT a source. The parent shades the
        # transition that made this leg on the strength of `reached_source`, and
        # weights its term with `rays`.
        contributed: NDArray[np.bool_] = (rays.x != 0) | (rays.y != 0) | (rays.z != 0)

        return RayContribution(rays=rays, contributed=contributed,
                               reached_source=reached_source, sources=end_sources)


    def _total_internal_reflection(self, incident_ray: Vector, surface_normal: Vector, n1: float, n2: float) -> bool:
        # Determine if incident angle >= critical angle
        # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
        if n2 >= n1:
            return np.zeros(incident_ray.x.shape, dtype=bool)
        
        cos_theta_i = -incident_ray.dot(surface_normal)
        theta_i = np.arccos(np.clip(cos_theta_i, -1.0, 1.0))
        critical_angle = np.arcsin(np.clip(n2 / n1, -1.0, 1.0))
        
        return theta_i > critical_angle

    def _fork_weights(self, incident_ray: Vector, surface_normal: Vector, n1: float, n2: float):
        """The Fresnel weights (reflect, transmit) of one fork, TIR folded in.

        A wall between two indices splits what it is given: what it reflects is
        `r`, what it lets through is `t`, and `r + t = 1` - so the two forks of one
        surface carry that surface's whole share of the light, no more. Past the
        critical angle there is no transmitted ray to weight: the wall reflects
        everything, which is the `Reflect (TIR)` row of the state tabulation, and
        NO transmission fork is taken - neither the wall a ray leaves nor the wall
        it enters (see `_reverse_recursive_path_trace`). A wall with no index
        boundary is the other limit: `r` is 0, `t` is 1, and the reflection fork is
        not taken at all - the tabulation's `Transmit (Brewster or Index-matched)`.
        """
        total_internal_reflection = self._total_internal_reflection(incident_ray, surface_normal, n1, n2)
        reflect, transmit = self._reflection_transmission_weights(incident_ray, surface_normal, n1, n2)
        return np.where(total_internal_reflection, 1.0, reflect), np.where(total_internal_reflection, 0.0, transmit)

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
        forks: NDArray[np.bool_] = ~self._total_internal_reflection(incident_ray, surface_normal_at_intersection, n_from, n_to)

        if not np.any(forks):
            return dark_contribution(hit.shape), hit

        # the transmitted direction is computed only for the rays that take the
        # fork: past the critical angle it does not exist, and the square root of
        # a negative would yield nan for rays this fork discards a line later
        intersection_point_with_standoff: Vector = (intersection_point - surface_normal_at_intersection * self.standoff_distance).extract(forks)
        transmitted_ray = self._transmitted_ray(incident_ray.extract(forks), surface_normal_at_intersection.extract(forks), n_from, n_to)
        fork_mask: NDArray[np.bool_] = place_mask(forks, hit)

        trace(logger, INTERSECT, from_label, element.node_id, traversal, hop=self.counter, b=bounce, d=transmission_depth, mask=fork_mask)

        child = self._reverse_recursive_path_trace(
            detector, intersection_point_with_standoff, transmitted_ray,
            bounce, transmission_depth + 1,
            recursion_enum="TRANS-OUT" if traversal == T_OUT else "TRANS-IN",
            source=source, path=extend_path(path, traversal, element.node_id))
        return child, fork_mask

    def _reflected_ray(self, incident_ray: Vector, surface_normal_at_intersection: Vector) -> Vector:
        # Reflected ray unit vector
        # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
        return incident_ray - surface_normal_at_intersection * 2 * incident_ray.dot(surface_normal_at_intersection)
    
    def _transmitted_ray(self, incident_ray: Vector, surface_normal: Vector, n1: float, n2: float) -> Vector:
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
    
    def _reflection_transmission_weights(self, incident_ray: Vector, surface_normal: Vector, n1: float, n2: float):
        # Ray weightings for reflected and refracted components assuming unpolarized source (fresnel equations)
        # REF: [de Greve, 2006, Reflections and Refractions in Ray Tracing]
        n = n1 / n2
        cos_theta_i = -incident_ray.dot(surface_normal)
        # clipped: past the critical angle sin^2 theta_t is over 1, the transmitted ray
        # does not exist, and the raw sqrt yields nan - `_fork_weights` overwrites these
        # rays with r = 1, t = 0, and needs the arithmetic below to stay finite to do it
        sin_theta_t_squared = np.clip((n ** 2) * (1 - cos_theta_i**2), 0.0, 1.0)
        cos_theta_t = np.sqrt(1 - sin_theta_t_squared)
        perpendicular_component = ((n1 * cos_theta_i - n2 * cos_theta_t) / (n1 * cos_theta_i + n2 * cos_theta_t)) ** 2
        parallel_component = ((n2 * cos_theta_i - n1 * cos_theta_t) / (n2 * cos_theta_i + n1 * cos_theta_t)) ** 2
        r = (perpendicular_component + parallel_component) / 2
        t = 1 - r
        return r.astype(np.float32), t.astype(np.float32)