"""OpenMM-native biases; no PLUMED runtime required."""

from .variables import Variable
from .rmsd import RMSD
from .switching import Center, ContactMap, Coordination, RationalSwitch
from .frame import FittedFrame, FrameCoordination, FrameDistance
from .metadynamics import Metadynamics
from .restraints import HarmonicRestraint, LowerWall, MovingRestraint, UpperWall, combine_walls
from .reporters import COLVARReporter
from .opes import OPES, OPESExplore
from .reweighting import TrajectoryReweighting
from .walkers import MultipleWalkers
from .abf import ExtendedABF
from .replica_exchange import ReplicaExchange
from .stack import BiasStack
from .expanded import MultiThermal, OPESExpanded
from .inputs import Setup, from_amber, from_gromacs
from .plumed_input import PlumedInput, read_plumed
from .prepare import from_pdb

__version__ = "1.0.0"
__all__ = ["Variable", "RMSD", "RationalSwitch", "Center", "Coordination", "ContactMap", "FittedFrame", "FrameDistance", "FrameCoordination", "Metadynamics", "OPES", "OPESExplore", "HarmonicRestraint", "UpperWall", "LowerWall", "combine_walls",
           "MovingRestraint", "COLVARReporter", "TrajectoryReweighting", "MultipleWalkers", "ExtendedABF", "ReplicaExchange", "BiasStack", "MultiThermal", "OPESExpanded"]

from .mpi import MPIReplicaExchange
__all__ += ["MPIReplicaExchange", "Setup", "from_gromacs", "from_amber", "PlumedInput", "read_plumed", "from_pdb"]
