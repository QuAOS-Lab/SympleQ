"""Gate-level noise models for testing AQUIRE, one per file, the simulator they plug into, Twirled, which
replaces a model's gate noise by its Pauli twirl, and RandomCompilation, one fixed random Pauli frame per gate."""
from .dephasing import Dephasing
from .depolarising import Depolarising
from .over_rotation import OverRotation
from .phase_error import PhaseError
from .simulator import GateNoiseModel, GateNoiseSimulator, matched_infidelity, process_infidelity
from .twirl import RandomCompilation, Twirled
from .uniform import Uniform

# the models of the figure, in its column order
MODELS = {"uniform": Uniform, "depolarising": Depolarising, "over_rotation": OverRotation,
          "dephasing": Dephasing, "phase_error": PhaseError}

__all__ = ["GateNoiseSimulator", "GateNoiseModel", "MODELS", "Uniform", "Depolarising", "Dephasing", "OverRotation",
           "PhaseError", "RandomCompilation", "Twirled", "matched_infidelity", "process_infidelity"]
