"""Gate-level noise models for testing AQUIRE, one per file, the simulator they plug into, and Twirled, which
replaces a model's gate noise by its Pauli twirl."""
from .dephasing import Dephasing
from .depolarising import Depolarising
from .over_rotation import OverRotation
from .phase_error import PhaseError
from .simulator import GateNoiseSimulator, NoiseModel, matched_infidelity, process_infidelity
from .twirl import Twirled
from .uniform import Uniform

# the models of the figure, in its column order
MODELS = {"uniform": Uniform, "depolarising": Depolarising, "over_rotation": OverRotation,
          "dephasing": Dephasing, "phase_error": PhaseError}

__all__ = ["GateNoiseSimulator", "NoiseModel", "MODELS", "Uniform", "Depolarising", "Dephasing", "OverRotation",
           "PhaseError", "Twirled", "matched_infidelity", "process_infidelity"]
