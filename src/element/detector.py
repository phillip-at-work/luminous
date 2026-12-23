from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..math.vector import Vector
from ..utilities.logconfig import validate_node_id
from .source import Source
from .element import Element
from .shape import Square, Circle

import logging

logger = logging.getLogger(__name__)


class Detector(ABC):
    def __init__(self, node_id: str):
        '''
        Parameters:
            node_id (str): This detector's identity in trace records
            _data (Vector): Detector's accumulated data, called directly from within `Scene`
            position (Vector): Detector's absolute position in 3D space
            width (float): Detector width in pixels
            height (float): Detector height in pixels
            pointing_direction (Vector): vector defining `Detector` pointing direction
            screen_width (float, optional): The physical width (X-direction) of the detector screen in scene units. Default is 2.0.
            screen_height (float, optional): The physical height (Y-direction) of the detector screen. If None, calculated from screen_width and detector aspect ratio.
        '''
        self.node_id = validate_node_id(node_id)

        # instance attributes directly assigned from Scene
        self._reverse_trace_data = None
        self._forward_trace_data = None
        self.pixels = None

    @abstractmethod
    def _reflection_model(  self, 
                            element: Element,
                            intersection_point: Vector,
                            surface_normal_at_intersection: Vector, 
                            direction_to_origin_unit: Vector, 
                            intersection_map: list[dict],
                            intersection_mask: NDArray[np.bool_]) -> Vector | None:
        '''
        Tint or otherwise weight pixel data model at reflection event.

        Called at a surface on two grounds, and on no others: the surface is in
        direct view of a source, in which case `intersection_map` carries that
        source and the model shades the light that arrives directly; or the
        reflection fork below this surface gathered light, in which case
        `intersection_map` carries one entry whose
        'intersection_point_illuminated' marks the rays that carry it, and `Scene`
        multiplies what this model returns by those arriving rays.

        A leg whose whole subtree finds no source runs no model. That is what makes
        the `SHADERS` records of a trace log the terms summed into the data set: a
        model that fired on a dead path would mint light out of a shadow, and the
        log would claim a term the pixel never received.

        The Fresnel share of a surface's split is applied by `Scene`, not here - `r`
        at a transparent wall, 1 at an opaque one, where no index boundary exists.
        This model is the surface's shading, not its energy budget.

        Support for multiple sources MUST be implemented here!
        e.g., shaded pixel values are the sum or weighted sum of the contributions of sources which illuminate that pixel

        Parameters:
            element (Element): The element where the intersection occurs. Use this handle to access element-specific parameters needed for reflection model. Note that additional element parameters can be passed as key:value pairs using Element arg `user_params`.
            intersection_point (Vector): Point of intersection
            surface_normal_at_intersection (Vector): Normal vector with respect to element's surface at point of intersection
            direction_to_origin_unit (Vector): Source direction for ray(s). Note that because rays are traced in reverse, these rays originate from the Detector (not the Source) or the previous reflection
            intersection_map (list[dict]): A list of dicts representing how each source interacts with `intersection_point`. Each dict in the list contains the following keys: 'source' represents one Source object, 'direction_to_source_unit' is the Vector direction from `intersection_point` to Source, 'intersection_point_illuminated' is a numpy array of booleans indicating if corresponding rays are illuminated by that Source, else, are in a shadow
            intersection_mask (NDArray[np.bool_]): the rays this fork describes, in the index space the model's per-ray arrays are written in
        '''
        pass

    @abstractmethod
    def _transmission_model(self, 
                            element: Element,
                            initial_intersection: Vector,
                            final_intersection: Vector,
                            intersection_map: list[dict],
                            arriving_rays: Vector,
                            intersection_mask: NDArray[np.bool_]) -> Vector | None:
        '''
        Tint or otherwise weight pixel data model at transmission event.

        Called at EVERY wall a ray crosses, once per `Transmit` transition of the
        state tabulation (`src/state_machine/state-tabulation.md`). A volume crossed
        straight is two such transitions - `T_IN` into the volume and `T_OUT` out of
        it - so a traversal of one element is tinted twice, once at each wall, and a
        chain of n elements calls this model 2n times. The Fresnel share `t` of each
        crossing is applied by `Scene`, not here.

        The light that crossing carries is the sum of two things, and the model
        tints both:

            intersection_map   the sources in direct view of the vertex this hop
                               ends at - the `End` vertex of the chain - each at
                               unit weight, exactly as `_emission_model` takes them
            arriving_rays      what the leg beyond that vertex gathered: a second
                               volume, a mirror, anything the chain struck past it

        `initial_intersection` and `final_intersection` bound the segment THIS call
        owns. At the exit wall that segment is the path walked inside the volume,
        which is what absorption integrates over. At the entering wall the hop ends
        at the wall it crossed, so both points are that wall: the segment has no
        length, and the in-volume path is measured by the far wall's own call. Do
        not integrate a path from `initial_intersection` alone and assume the pair
        straddles the volume - at the entering call it does not.

        The model is a tint, never a source: it scales what it is given and mints
        nothing of its own. `Scene` calls it only when at least one of the two is
        present, so an empty map beside a zero `arriving_rays` cannot happen -
        a leg sealed inside a volume that finds no source runs no model at all, and
        the trace log records no `transmission_model` row for it.

        # TODO document parameters
        '''
        pass

    @abstractmethod
    def _emission_model(    self, 
                            detection_area_normal: Vector, 
                            intersection_map: list[dict]) -> Vector | None:
        '''
        Tint or otherwise weight pixel data model when ray's origin position is in direct view of the source.
        This method need not be implemented for detectors used only for forward traces.

        Called on the `START` leg alone, where a pixel of the sensor is itself in
        direct view of a source: that vertex is the `End` of the state tabulation,
        and the Emission shader belongs to it and to no bounce vertex. A vertex
        reached by a reflection or a transmission gathers its light through the
        surface model of the wall it struck, never by emitting from here.

        # TODO document parameters
        '''
        pass

    @abstractmethod
    def view_data(self):
        '''
        Perform any final processing and return data to user

        Instance attribute `_reverse_trace_data` should be accessed, manipulated if necessary, and returned
        '''
        pass

    @abstractmethod
    def _compute_initial_ray_directions(self):
        '''
        Compute initial ray trajectories FROM a detector. Used in reverse traces only.
        '''
        pass

    def start_mask(self, origin: Vector, direction: Vector) -> NDArray[np.bool_]:
        '''
        Which rays departing `origin` along `direction` are valid from this detector
        (`Start Mask Check`, src/state_machine/state-tabulation.md). Permissive by
        default; override per detector geometry. Gates the START leg's source
        visibility in reverse traces; leg-pruning enforcement is deferred.
        '''
        return np.ones_like(direction.x, dtype=bool)

    def end_mask(self, query_origin: Vector, direction_to_target_unit: Vector) -> NDArray[np.bool_]:
        '''
        Which rays departing `query_origin` along `direction_to_target_unit` can see
        this detector (`End Mask Check`, src/state_machine/state-tabulation.md).
        Permissive by default; override per detector geometry. Reverse traces end at
        sources, so this hook is pre-wired for the forward transition, ungated here.
        '''
        return np.ones_like(direction_to_target_unit.x, dtype=bool)

class PowerMeter(Detector, Circle):
    '''
    Ideal power meter for measurements in watts
    '''
    def __init__(self, node_id: str, center: Vector, radius: float, pointing_direction: Vector, pixel_count: int = None):
        
        Detector.__init__(self, node_id)
        Circle.__init__(self, center, radius, pointing_direction, pixel_count)

    def _reflection_model(self, element, intersection_point, surface_normal_at_intersection, direction_to_origin_unit, intersection_map, intersection_mask):
        # TODO apply reflection model directly to self.pixels
        pass
    
    def _transmission_model(self, element, initial_intersection, final_intersection, intersection_map, arriving_rays, intersection_mask):
        raise NotImplementedError("Not yet implemented")
    
    def _emission_model(self, detection_area_normal, intersection_map):
        raise NotImplementedError("Not to be implemented. Power meter designed for use with forward path traces, which are source-driven.")

    def view_data(self, forward_trace_data=False):
        # TODO iterate through detected rays, integrate, return final value in watts
        pass

    def _compute_initial_ray_directions(self, pixels: Vector):
        raise NotImplementedError("Not yet implemented")

class Camera(Detector, Square):
    '''
    Simple simulated camera using Blinn-Phong shading for pixels.

    NOTE    elements must include `user_params={'specular': s, 'n_s': n}`
            where s is a float and n is a float
    '''
    def __init__(self, node_id: str, width: int, height: int, position: Vector, pointing_direction: Vector, screen_width: float, screen_height: float):
        
        Detector.__init__(self, node_id)
        Square.__init__(self, width, height, position, pointing_direction, screen_width, screen_height)

        # unilluminated pixels display this noise floor
        self.ambient_dark = Vector(0, 0, 0)

    def _reflection_model(self, element, intersection_point, surface_normal_at_intersection, direction_to_origin_unit, intersection_map, intersection_mask):

        s = Vector(0,0,0)

        # Handle empty intersection_map case
        if len(intersection_map) == 0:
            return self.ambient_dark

        for v in intersection_map:

            direction_to_source_unit = v['direction_to_source_unit']
            intersection_point_illuminated = v['intersection_point_illuminated']

            # lambertian diffuse shading
            # REF: [Akenine-Moller et al., 2018, Real Time Rendering, {Section: 5.2}]
            dot_product_clamped = np.maximum(surface_normal_at_intersection.dot(direction_to_source_unit), 0)
            lambertian_diffuse_shading = element.surface_color(intersection_point) * dot_product_clamped

            # blinn-phong spectral shading
            # REF: [de Vries, 2020, Learning OpenGL - Graphics Programming, {Section: 33.1}]
            phong = np.clip(surface_normal_at_intersection.dot((direction_to_source_unit + direction_to_origin_unit).norm()), 0, 1)
            phong_specular_shading = element.specular * np.power(phong, element.n_s)

            s += (lambertian_diffuse_shading + phong_specular_shading) * intersection_point_illuminated

        return self.ambient_dark + s
    
    def _transmission_model(self, element, initial_intersection, final_intersection, intersection_map, arriving_rays, intersection_mask):

        # The glass tints what crosses it: Beer-Lambert along the path the ray walked
        # inside the volume, times the colour of the wall it crossed. It is a factor
        # and nothing more - the light it acts on is what the vertex this hop ends at
        # sees (the sources of the chain's `End` vertex, at unit weight, as
        # `_emission_model` takes them) plus whatever the leg beyond it brought back.
        # Give it nothing and it returns nothing, which is why `Scene` asks before it
        # calls.
        #
        # `Scene` calls this once per wall, so a ray crossing a volume is tinted twice
        # - once by each wall's colour - and the two factors multiply. Only the exit
        # wall's call has a path inside the volume to attenuate: at the entering wall
        # the two points coincide, the path is 0, and `beers_law_attenuation` is 1.
        #
        # `user_params={'absorbance': a}` on the element sets the per-unit-length
        # absorption; a = 0 (the default) leaves the path term at 1.

        internal_travel_distance: Vector = (final_intersection - initial_intersection).magnitude()
        beers_law_attenuation = np.exp(-getattr(element, 'absorbance', 0.0) * internal_travel_distance)
        mixed_color = (element.surface_color(initial_intersection) + element.surface_color(final_intersection)) * 0.5
        tint = mixed_color * beers_law_attenuation

        crossing: Vector = arriving_rays
        for v in intersection_map:
            crossing = crossing + v['source'].color * v['intersection_point_illuminated']

        return tint * crossing + self.ambient_dark
        
    def _emission_model(self, detection_area_normal: Vector, intersection_map):

        s = Vector(0,0,0)

        for v in intersection_map:

            source = v['source']
            direction_to_source_unit = v['direction_to_source_unit']
            intersection_point_illuminated = v['intersection_point_illuminated']

            dot_product_clamped = np.maximum(detection_area_normal.dot(direction_to_source_unit), 0)

            s += source.color * dot_product_clamped * intersection_point_illuminated

        return self.ambient_dark + s

    def view_data(self, forward_trace_data=False):
        '''
        Pixel values in `_data` represent colors
        '''

        d = self._forward_trace_data if forward_trace_data else self._reverse_trace_data            
        logger.debug(f"data.size.x: {d.x.size}. height: {self.height}. width: {self.width}")
        
        rgb = [
            Image.fromarray(
                (255 * np.clip(c, 0, 1).reshape((self.height, self.width))).astype(np.uint8),
                "L",
            )
            for c in d.components()
        ]

        return Image.merge("RGB", rgb)
    
    def _compute_initial_ray_directions(self, pixels: Vector):

        # TODO placeholder implementation. in the future, rays should propogate
        # through a pinhole, or through the extent of a pupil in a lens assembly
        # as marginal rays

        initial_ray_dir = (pixels - self.position)

        ray_dir_x = initial_ray_dir.x
        ray_dir_y = initial_ray_dir.y
        ray_dir_z = initial_ray_dir.z + self.pointing_direction.z

        ray_dir = Vector(ray_dir_x, ray_dir_y, ray_dir_z).norm()

        return ray_dir

    def start_mask(self, origin: Vector, direction: Vector) -> NDArray[np.bool_]:
        '''
        Valid rays from `start` are exactly this camera's pixel grid and each
        pixel's computed trajectory: the bundle is matched against the same
        placement and direction routines the tracer launches it from
        (`Start Mask Check`, src/state_machine/state-tabulation.md).
        '''

        screen_coords = self.create_screen_coord()
        trajectories = self._compute_initial_ray_directions(screen_coords)

        origin_is_pixel = (
            np.isclose(origin.x, screen_coords.x)
            & np.isclose(origin.y, screen_coords.y)
            & np.isclose(origin.z, screen_coords.z)
        )
        direction_is_trajectory = (
            np.isclose(direction.x, trajectories.x)
            & np.isclose(direction.y, trajectories.y)
            & np.isclose(direction.z, trajectories.z)
        )

        return origin_is_pixel & direction_is_trajectory

    def end_mask(self, query_origin: Vector, direction_to_target_unit: Vector) -> NDArray[np.bool_]:
        raise NotImplementedError("Not to be implemented. Camera designed for reverse path traces, which start at the detector; a pixel-grid end mask belongs to forward traces.")
