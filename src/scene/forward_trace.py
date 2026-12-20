"""The forward trace: source-to-detector recursion.

`Scene.raytrace()` delegates here when `REVERSE_TRACE` is unset. This tracer is
unverified - no test and no example exercises it end to end (README roadmap 10);
it is kept in working, importable shape only.
"""

from functools import reduce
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
    INTERSECT,
    SHADERS,
    TERMINATION,
    R_EXT,
    R_INT,
    T_IN,
    T_OUT,
)
from . import limits, optics
logger = logging.getLogger(__name__)


class ForwardTrace:
    """One forward trace of a Scene: walk each source's rays out to the detectors."""

    def __init__(self, scene) -> None:
        self.scene = scene

    def run(self):

        # forward ray trace, from source to detector

        # TODO
        # intersection-finding in path trace should detect SceneElements and Detectors
        # making it unnecessary to have a nested loop
        # would instead iterate over sources only.
        # probably still iterate over detectors once just to plot ray debugging

        for source in self.scene.sources:

            source.pixels = source.create_screen_coord()
            pixel_rays = source._compute_initial_ray_directions(source.pixels)

            # ray debugger
            self.scene.ray_debugger_forward.add_point(source.pixels, color=(255,0,0))

            for detector in self.scene.detectors:

                detector.compute_surface_definition()
                detector.pixels = source.pixels

                # ray debugger
                source_pointing_dir: Vector = source.position + source.pointing_direction
                self.scene.ray_debugger_forward.add_point(source.position, color=(0, 255, 100))
                self.scene.ray_debugger_forward.add_vector(start_point=source.position, end_point=source_pointing_dir, color=(255, 100, 0))
                self.scene.ray_debugger_forward.add_point(source.pixels, color=(255,100,0))
                self.scene.ray_debugger_forward.add_element(detector, color=(0,50,150))

                source_label = source.node_id
                trace(logger, ORIGIN, source_label, detector.node_id, "init_trace", n=pixel_rays.x.size)
                self._recursive_path_trace(detector=detector, origin=source.pixels, direction=pixel_rays, bounce=0, recursion_enum="START", source=source, path=source_label)

    def _recursive_path_trace(self, detector: Detector, origin: Vector, direction: Vector, bounce: int, recursion_enum: str, source: Source = None, path: str = ""):

        self.scene.counter += 1
        from_label = most_recent_origin(path)
        trace(logger, LEG, from_label, recursion_enum, "forward_leg", hop=self.scene.counter, b=bounce, path=path)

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

        distances: list[NDArray[np.float64]] = [item.intersect(origin, direction) for item in self.scene.elements_and_detectors]
        minimum_distances: NDArray[np.float64] = reduce(np.minimum, distances)

        for item, distance in zip(self.scene.elements_and_detectors, distances):

            hit: NDArray[np.bool_] = (minimum_distances != limits.INFINITE) & (distance == minimum_distances)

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

                if recursion_enum in ['TRANS-IN', 'SUBSURF-REFLECT'] and bounce < limits.BOUNCE_COUNT:

                    surface_normal_at_intersection: Vector = element.compute_inward_normal(intersection_point)
                    intersection_point_with_standoff: Vector = intersection_point - surface_normal_at_intersection * self.scene.standoff_distance

                    transmitted_ray = optics.transmitted_ray(
                            incident_ray,
                            surface_normal_at_intersection,
                            element.refractive_index,
                            self.scene.refractive_index
                        )

                    trace(logger, INTERSECT, from_label, item.node_id, T_OUT, hop=self.scene.counter, b=bounce, mask=hit)

                    self._recursive_path_trace(detector, intersection_point_with_standoff, transmitted_ray, bounce, recursion_enum="TRANS-OUT", source=source, path=extend_path(path, T_OUT, item.node_id))

                elif recursion_enum in ['TRANS-IN', 'SUBSURF-REFLECT']:
                    # inside a volume, but the bounce budget is spent: this fork dies here
                    trace(logger, TERMINATION, from_label, item.node_id, "bounces_exhausted", hop=self.scene.counter, b=bounce, mask=hit)

                #
                # transmission into volume
                #

                if (element.transparent and recursion_enum not in ['TRANS-IN', 'SUBSURF-REFLECT']) and bounce < limits.BOUNCE_COUNT:

                    surface_normal_at_intersection: Vector = element.compute_outward_normal(intersection_point)
                    intersection_point_with_standoff: Vector = intersection_point - surface_normal_at_intersection * self.scene.standoff_distance

                    transmitted_ray = optics.transmitted_ray(
                            incident_ray,
                            surface_normal_at_intersection,
                            self.scene.refractive_index,
                            element.refractive_index
                        )

                    trace(logger, INTERSECT, from_label, item.node_id, T_IN, hop=self.scene.counter, b=bounce, mask=hit)

                    self._recursive_path_trace(detector, intersection_point_with_standoff, transmitted_ray, bounce, recursion_enum="TRANS-IN", source=source, path=extend_path(path, T_IN, item.node_id))

                elif element.transparent and recursion_enum not in ['TRANS-IN', 'SUBSURF-REFLECT']:
                    trace(logger, TERMINATION, from_label, item.node_id, "bounces_exhausted", hop=self.scene.counter, b=bounce, mask=hit)

                #
                # surface and subsurface reflection
                #

                if bounce < limits.BOUNCE_COUNT:

                    if recursion_enum == 'SUBSURF-REFLECT' or recursion_enum == 'TRANS-IN':

                        if recursion_enum == 'SUBSURF-REFLECT':
                            color = (255,0,0) # subsurface reflected ray (red)
                        elif recursion_enum == 'TRANS-IN':
                            color = (0,255,255) # transmitted ray (cyan)

                        self.scene.ray_debugger_forward.add_vector(start_point=start_point, end_point=intersection_point, color=color)
                        surface_normal_at_intersection: Vector = element.compute_inward_normal(intersection_point)
                        #
                        # transmission
                        #
                        detector._transmission_model(element, start_point, intersection_point, hit)
                        trace(logger, SHADERS, from_label, item.node_id, "transmission_model", hop=self.scene.counter, b=bounce, mask=hit)

                    else:

                        self.scene.ray_debugger_forward.add_vector(start_point=start_point, end_point=intersection_point, color=(0,0,255)) # surface reflected ray (blue)
                        surface_normal_at_intersection: Vector = element.compute_outward_normal(intersection_point)

                    intersection_point_with_standoff: Vector = intersection_point + surface_normal_at_intersection * self.scene.standoff_distance
                    direction_to_origin_unit: Vector = (detector.position - intersection_point).norm()

                    #
                    # reflection
                    #
                    detector._reflection_model(element,
                                                intersection_point,
                                                surface_normal_at_intersection,
                                                direction_to_origin_unit,
                                                self.scene.intersection_map,
                                                hit)
                    trace(logger, SHADERS, from_label, item.node_id, "reflection_model", hop=self.scene.counter, b=bounce, mask=hit, src=len(self.scene.intersection_map))

                    reflected_ray = optics.reflected_ray(incident_ray, surface_normal_at_intersection)

                    traversal = R_INT if recursion_enum in ["TRANS-IN", "SUBSURF-REFLECT"] else R_EXT
                    e = "SUBSURF-REFLECT" if recursion_enum in ["TRANS-IN", "SUBSURF-REFLECT"] else "SURF-REFLECT"
                    trace(logger, INTERSECT, from_label, item.node_id, traversal, hop=self.scene.counter, b=bounce, mask=hit)

                    self._recursive_path_trace(detector, intersection_point_with_standoff, reflected_ray, bounce + 1, recursion_enum=e, source=source, path=extend_path(path, traversal, item.node_id))

                    # NOTE not sure if the existing `transmission from volume` is sufficient to allow rays to transmit and reflect for enum `SUBSURF-REFLECT`

                else:
                    trace(logger, TERMINATION, from_label, item.node_id, "bounces_exhausted", hop=self.scene.counter, b=bounce, mask=hit)
