"""GARNET — GPU-native multigroup neutron diffusion solver.

Steady-state k-eigenvalue reactor physics on 3D structured grids, matrix-free,
running natively on CUDA GPUs via CuPy with a NumPy CPU fallback.
"""

from .analytic import (geometric_buckling_box, k_bare_box, k_bare_box_sp3,
                       k_from_buckling, k_from_buckling_sp3, k_infinite)
from .adf import (assembly_face_factors, expand_region_side_factors,
                  region_side_traces)
from .backend import asnumpy, device_name, get_backend, resolve_device
from .femffusion import read_material_xml, read_xsec
from .serpent_xs import SerpentXSRecord, read_serpent_results, read_serpent_xs
from .precursor_drift import ExternalLoop, PrecursorFlow, coupled_flow
from .griffin_xs import (read_library as read_griffin_library,
                        read_material as read_griffin_material,
                        volume_homogenize)
from .grid import Grid
from .hex import HexGrid, offset_to_axial
from .materials import (Kinetics, Material, ONE_GROUP_DEMO, PWR_TWO_GROUP,
                        net_absorption, transport_corrected)
from .mesh import (Mesh, MeshGrid, MeshGroupOperator, MeshResult,
                  UnstructuredDiffusionSolver, assemble_mesh, assemble_mesh_3d, extrude_mesh, read_gmsh)
from .model import (CylindricalModel, FeedbackSpec, HexLattice, MaterialSummary,
                   MeshModel, Model, ModelResult,
                   ReactorResult, TransientModelResult, TriReactor, hex_disk,
                   hex_ring)
from .noise import (NoiseResult, NoiseSolver, NoiseSource,
                    zero_power_transfer_function)
from .perturbation import first_order_reactivity
from .postprocess import SteadyView, steady_view
from .postprocess_transient import FieldWriter, TransientView, transient_view
from .power import fission_energy_xs, power_density
from .quasistatic import (EffectiveKinetics, FixedShapeQuasiStaticResult,
                          adiabatic_point_kinetics,
                          PointKineticsResult, QuasiStaticResult,
                          advance_point_kinetics,
                          equilibrium_precursors,
                          fixed_shape_coupled_transient,
                          integrate_point_kinetics,
                          project_effective_kinetics,
                          projected_adjoint_residual,
                          projected_shape_residual,
                          quasistatic_coupled_transient)
from .feedback import ThermalFeedback
from .thermal import ConductionSolver, ThermalMaterial, ThermalResult
from .timescheme import BDF, BDF2, BDFStepController, graded_bdf_widths
from .solver import (DiffusionEigenSolver, Result, SDP1UEigenSolver,
                     SDP2EigenSolver, SDP3EigenSolver, SP1EigenSolver,
                     SP3UEigenSolver, SP5EigenSolver, SP7EigenSolver)
from .solver import (MeshDiffusionEigenSolver, MeshSPNEigenSolver,
                     MeshSDPNEigenSolver, MeshSP1EigenSolver,
                     MeshSP3EigenSolver, MeshSDP1EigenSolver)
from .hybrid_sn import HybridSNDiffusionSolver, HybridSNResult
from .hybrid_tri_sn import HybridTriSNDiffusionSolver
from .ldfe import ldfe_quadrature_2d, ldfe_sphere, mirror_maps
from .mesh_sn import MeshSNTransportSolver
from .sn import SNResult, SNTransportSolver, quadrature_2d
from .options import (FTM, SN, SN2D1D, AdaptiveBDF, AdaptiveFTM, Detector, EigenControl, QuasiStatic,
                      TimeControl)
from .tri_sn import TriSNTransportSolver, sn_effective_kinetics
from .sn_2d1d import TriSN2D1DResult, TriSN2D1DSolver
from .cart_2d1d import CartSN2D1DSolver
from .drum_mesh import TriMeshProblem, refine_drum_band
from .equivalence import (ArcSphTable, ArcZones, EquivalenceZones, NodeCells, SphDfNode, SphDfState,
                          SphDfTable, ZoneReference, arc_drum_zones, arc_layer_zones, drum_core_zones, inherit_zones, zones_at)
from .sph import (SphResult, apply_sph_factors, flux_weighted_homogenize,
                  region_average, sph_correct, sph_correct_monolithic,
                  sph_bcf_correct, sph_get_correct, sph_kinetics)
from .tri import (TriDiffusionEigenSolver, TriGrid, TriSDP1UEigenSolver,
                  TriSDP2EigenSolver, TriSDP3EigenSolver, TriSP1EigenSolver,
                  TriSP3UEigenSolver, TriSP5EigenSolver,
                  TriSP7EigenSolver)
try:
    from .transient import (TransientResult,
                            TransientSDP3Solver, TransientSDPNSolver,
                            TransientSNSolver, TransientSPNSolver,
                            TransientSolver)
    from .sn_stepper import SNTransientStepper
except ModuleNotFoundError as exc:
    # Keep steady-state imports usable even if the transient helper module
    # is missing from a staged checkout. The transient path can be restored
    # separately without blocking CPU smoke tests.
    if exc.name != "garnet.multigroup":
        raise

from .rollback import Checkpointable, RollbackController, StateCheckpointMixin, Steppable
from .coupling_backends import (CellFieldMap, MooseExternalApp, PreciceAdapter,
                                moose_reference_loop)
from .steady_steppers import (ConductionStepper, ConductionTransientStepper, EigenStepper,
                              SNEigenStepper)
from .kinetics_stepper import KineticsStepper
from .spn_stepper import SDPNTransientStepper
from .diffusion_stepper import DiffusionTransientStepper
# refactor Stage 2 (2026-12-16): the typed problem_at return
from .problem_state import ProblemState
# Wave 4 guard rails (2026-12-16): the capability registry and the declared
# stepper/engine contracts (protocols.TransientSolver is not re-exported: the
# name is garnet.transient.TransientSolver's)
from . import capabilities, protocols
from .capabilities import Unsupported, capability
from .protocols import (CheckpointableStepper, CoupledStepper, EigenPair, EigenReport,
                        EigenSolver, ExactTargetStepper, MarchDriver, OnStep,
                        TransientResultLike, TransientStepper, takes_exact_target)

__version__ = "0.1.0"

__all__ = [
    "assembly_face_factors",
    "expand_region_side_factors",
    "region_side_traces",
    "Model",
    "CylindricalModel",
    "MeshModel",
    "HexLattice",
    "TriReactor",
    "FeedbackSpec",
    "hex_ring",
    "hex_disk",
    "ModelResult",
    "MaterialSummary",
    "ReactorResult",
    "SteadyView",
    "steady_view",
    "FieldWriter",
    "TransientView",
    "transient_view",
    "TransientModelResult",
    "DiffusionEigenSolver",
    "SP1EigenSolver",
    "SP3UEigenSolver",
    "SP5EigenSolver",
    "SP7EigenSolver",
    "SDP1UEigenSolver",
    "SDP2EigenSolver",
    "SDP3EigenSolver",
    "TriDiffusionEigenSolver",
    "TriSP1EigenSolver",
    "TriSP3UEigenSolver",
    "TriSP5EigenSolver",
    "TriSP7EigenSolver",
    "TriSDP1UEigenSolver",
    "TriSDP2EigenSolver",
    "TriSDP3EigenSolver",
    "TriGrid",
    "TransientSolver",
    "TransientSDPNSolver",
    "TransientSDP3Solver",
    "TransientSPNSolver",
    "TransientSNSolver",
    "SNTransientStepper",
    "Checkpointable",
    "Steppable",
    "RollbackController",
    "StateCheckpointMixin",
    "SNEigenStepper",
    "EigenStepper",
    "ConductionTransientStepper",
    "KineticsStepper",
    "ProblemState",
    "SDPNTransientStepper",
    "DiffusionTransientStepper",
    "ConductionStepper",
    "CellFieldMap",
    "PreciceAdapter",
    "MooseExternalApp",
    "moose_reference_loop",
    "TransientResult",
    "BDF",
    "BDF2",
    "BDFStepController",
    "graded_bdf_widths",
    "NoiseSolver",
    "NoiseSource",
    "NoiseResult",
    "zero_power_transfer_function",
    "Grid",
    "HexGrid",
    "offset_to_axial",
    "Material",
    "Kinetics",
    "Result",
    "k_bare_box_sp3",
    "k_from_buckling_sp3",
    "ONE_GROUP_DEMO",
    "PWR_TWO_GROUP",
    "asnumpy",
    "device_name",
    "get_backend",
    "resolve_device",
    "geometric_buckling_box",
    "k_bare_box",
    "k_from_buckling",
    "k_infinite",
    "first_order_reactivity",
    "power_density",
    "fission_energy_xs",
    "EffectiveKinetics",
    "FixedShapeQuasiStaticResult",
    "QuasiStaticResult",
    "PointKineticsResult",
    "project_effective_kinetics",
    "projected_adjoint_residual",
    "projected_shape_residual",
    "equilibrium_precursors",
    "advance_point_kinetics",
    "integrate_point_kinetics",
    "fixed_shape_coupled_transient",
    "quasistatic_coupled_transient",
    "ConductionSolver",
    "ThermalMaterial",
    "ThermalResult",
    "ThermalFeedback",
    "UnstructuredDiffusionSolver",
    "Mesh",
    "MeshResult",
    "read_gmsh",
    "assemble_mesh",
    "assemble_mesh_3d",
    "extrude_mesh",
    "flux_weighted_homogenize",
    "region_average",
    "sph_correct",
    "sph_kinetics",
    "transport_corrected",
    "net_absorption",
    "apply_sph_factors",
    "sph_correct_monolithic",
    "sph_get_correct",
    "sph_bcf_correct",
    "EquivalenceZones",
    "NodeCells",
    "SphDfNode",
    "TriMeshProblem",
    "ArcSphTable",
    "ZoneReference",
    "zones_at",
    "ArcZones",
    "arc_drum_zones",
    "arc_layer_zones",
    "drum_core_zones",
    "inherit_zones",
    "refine_drum_band",
    "SphResult",
    "SNTransportSolver",
    "TriSNTransportSolver",
    "TriSN2D1DSolver",
    "TriSN2D1DResult",
    "CartSN2D1DSolver",
    "SNResult",
    "SN",
    "SN2D1D",
    "Detector",
    "QuasiStatic",
    "TimeControl",
    "EigenControl",
    "AdaptiveBDF",
    "AdaptiveFTM",
    "FTM",
    "quadrature_2d",
    "ldfe_quadrature_2d",
    "ldfe_sphere",
    "mirror_maps",
    "HybridSNDiffusionSolver",
    "HybridSNResult",
    "HybridTriSNDiffusionSolver",
    "read_material_xml",
    "read_serpent_results",
    "read_serpent_xs",
    "SerpentXSRecord",
    "PrecursorFlow",
    "ExternalLoop",
    "coupled_flow",
    "read_xsec",
    "read_griffin_library",
    "read_griffin_material",
    "volume_homogenize",
    "MeshGrid",
    "MeshGroupOperator",
    "MeshDiffusionEigenSolver",
    "MeshSPNEigenSolver",
    "MeshSDPNEigenSolver",
    "MeshSP1EigenSolver",
    "MeshSNTransportSolver",
    "MeshSP3EigenSolver",
    "MeshSDP1EigenSolver",
    "SphDfTable",
    "SphDfState",
    "sn_effective_kinetics",
    "adiabatic_point_kinetics",
    "capabilities",
    "capability",
    "Unsupported",
    "protocols",
    "TransientStepper",
    "CheckpointableStepper",
    "ExactTargetStepper",
    "CoupledStepper",
    "MarchDriver",
    "OnStep",
    "takes_exact_target",
    "EigenPair",
    "EigenReport",
    "EigenSolver",
    "TransientResultLike",
]
