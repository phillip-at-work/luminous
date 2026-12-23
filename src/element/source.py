from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray

from ..math.vector import Vector
from ..utilities.logconfig import validate_node_id
from .shape import Circle, Sphere

class Source(ABC):

    '''An object in the scene which does emit light'''
    
    def __init__(self, node_id: str):
        '''
        Parameters:
            node_id (str): This source's identity in logger trace records
        '''
        self.node_id = validate_node_id(node_id)

    @abstractmethod
    def _compute_initial_ray_directions(self):
        '''
        Compute initial ray trajectories FROM a source. Used in forward traces only.
        '''
        pass

    def start_mask(self, origin: Vector, direction: Vector) -> NDArray[np.bool_]:
        '''
        Which rays departing `origin` along `direction` are valid from this source
        (`Start Mask Check`, src/state_machine/state-tabulation.md). Permissive by
        default; override per source geometry. Reverse traces start at detectors,
        so this hook is pre-wired for the forward transition, ungated here.
        '''
        return np.ones_like(direction.x, dtype=bool)

    def end_mask(self, query_origin: Vector, direction_to_target_unit: Vector) -> NDArray[np.bool_]:
        '''
        Which rays departing `query_origin` along `direction_to_target_unit` can see
        this source (`End Mask Check`, src/state_machine/state-tabulation.md).
        Permissive by default; override per source geometry - a laser admits a far
        narrower cone than an isotropic emitter. Gates source visibility in reverse
        traces.
        '''
        return np.ones_like(direction_to_target_unit.x, dtype=bool)

class PointSource(Source, Sphere):
    '''
    Ideal isotropic point source. Visibility queries aim at `center`; `radius` is
    nominal there.
    '''
    def __init__(self, node_id: str, center: Vector, radius: float, color: Vector):

        Source.__init__(self, node_id)
        Sphere.__init__(self, center, radius)
        self.color = color

    def _compute_initial_ray_directions(self, pixels: Vector):
        pass

    def start_mask(self, origin: Vector, direction: Vector) -> NDArray[np.bool_]:
        raise NotImplementedError("Not to be implemented. A source's `start` mask belongs to forward traces, which do not yet launch rays.")

    def end_mask(self, query_origin: Vector, direction_to_target_unit: Vector) -> NDArray[np.bool_]:
        '''
        A point source radiates in every direction, so any arriving ray can see it -
        the tracer's point-visibility check is itself the acceptance test
        (`End Mask Check`, src/state_machine/state-tabulation.md).
        '''
        return np.ones_like(direction_to_target_unit.x, dtype=bool)

class Laser(Source, Circle):
    def __init__(self, node_id: str, center: Vector, radius: float, pointing_direction: Vector, color: Vector, pixel_count: int):

        Source.__init__(self, node_id)
        Circle.__init__(self, center, radius, pointing_direction, pixel_count)
        self.color = color

    def _compute_initial_ray_directions(self, pixels: Vector):

        # TODO future implementations will allow for some extent of bream divergence

        initial_ray_dir = (pixels - self.center)

        ray_dir_x = initial_ray_dir.x
        ray_dir_y = initial_ray_dir.y
        ray_dir_z = initial_ray_dir.z + self.pointing_direction.z

        ray_dir = Vector(ray_dir_x, ray_dir_y, ray_dir_z)

        return ray_dir