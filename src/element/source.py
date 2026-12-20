from abc import ABC, abstractmethod
import numpy as np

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

class IsotropicSource(Source, Sphere):
    def __init__(self, node_id: str, center: Vector, radius: float, color: Vector):

        Source.__init__(self, node_id)
        Sphere.__init__(self, center, radius)
        self.color = color

    def _compute_initial_ray_directions(self, pixels: Vector):
        pass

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