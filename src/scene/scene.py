import time
import atexit
import logging

from ..element.detector import Detector
from ..element.element import Element
from ..element.source import Source
from ..utilities.ray_debugger import NullRayDebugger, ConcreteRayDebugger

from ..utilities.logconfig import setup_logging, read_log_table
from .forward_trace import ForwardTrace
from .reverse_trace import ReverseTrace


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
        debugger = ConcreteRayDebugger()
        if self.REVERSE_TRACE:
            self.ray_debugger_reverse = debugger
        else:
            self.ray_debugger_forward = debugger

        def plot_ray_trace_wrap_user_args():
            debugger.plot(path=path, filename=filename, display_3d_plot=display_3d_plot)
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

        if self.REVERSE_TRACE:
            ReverseTrace(self).run()
        else:
            ForwardTrace(self).run()
