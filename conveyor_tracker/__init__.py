"""conveyor-tracker-counter: track, count and eject objects on a conveyor belt."""

from .counter import CrossingEvent, LineCounter
from .ejector import BeltConfig, EjectCommand, EjectorScheduler, crc16_modbus, write_single_coil_frame
from .geometry import Detection, iou_matrix
from .pipeline import evaluate, run_pipeline
from .simulator import SimConfig, simulate
from .tracker import ConveyorTracker, Track

__all__ = [
    "BeltConfig", "ConveyorTracker", "CrossingEvent", "Detection", "EjectCommand",
    "EjectorScheduler", "LineCounter", "SimConfig", "Track", "crc16_modbus", "evaluate",
    "iou_matrix", "run_pipeline", "simulate", "write_single_coil_frame",
]
__version__ = "0.1.0"
