"""Shape families of the quasi-static driver (plan T5b, garnet._qs_shapes).

The SP_N/SDP_N projection works in the moment form: the loss is <U*, A U>
with the block operators and the in-scatter through the isotropic source
rows; the fission, delayed and precursor terms use the adjoint read-out
sum_i w_src[i] U*_i (the importance an isotropic source sees); the time term
is <U*, W T U>/v with the exact even-moment time matrix.

Measured (CPU, 2026-12-09; results/time-unify/t5b_projection.py), a two-group
fuel/reflector core with vacuum faces, Cartesian and r-z:

* SP1 through the moment form equals the diffusion projection: rho, Lambda
  and beta to all printed digits;
* an eigen anchor (its own operator, k0 = k) projects to rho <= 5e-11 for
  SP3 and SDP3;
* frozen shapes under a perturbed operator miss the exact 1/k0 - 1/k' at
  second order: error ratios 4.00 (absorption), 3.97 (leakage), 3.94
  (down-scatter) on halving the perturbation;
* broken, the in-scatter left out of the loss: the anchor rho is ~1e-2.

The corrector march started from the eigenstate and equilibrium precursors
equals the ordinary march to the step tolerance (2.6e-9, 5.6e-10, 3.4e-12
at tol_step 1e-8, 1e-10, 1e-12; the normalization's operation order differs).
"""

import os

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, Grid, Kinetics, Material
from garnet._qs_shapes import DiffusionShapes, SDPNShapes, sdpn_eigen_solver, started_sdpn_stepper
from garnet.backend import asnumpy
from garnet.spn_stepper import SDPNTransientStepper
from garnet.transient import TransientSDPNSolver, TransientSPNSolver
from garnet import QuasiStatic, TimeControl

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")

KW = dict(diffusion=[1.4, 0.4], nu_sigma_f=[0.007, 0.135], chi=[0.97, 0.03],
          sigma_s=[[0.0, 0.018], [0.0005, 0.0]])
REFL = Material(name="refl", diffusion=[1.2, 0.2], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
               chi_delayed=np.array([[0.7, 0.3], [0.5, 0.5]]))
BC = [("reflective", "vacuum"), "reflective", ("reflective", "vacuum")]
EIG = dict(tol_k=1e-12, tol_source=1e-11)
METHODS = {"sp1": (TransientSPNSolver, 0), "sp3": (TransientSPNSolver, 1),
           "sdp3": (TransientSDPNSolver, 3)}


def _core(geometry, kind=None, delta=0.0):
    kw = {} if geometry == "cartesian" else dict(geometry="cylindrical")
    grid = Grid(shape=(8, 1, 8), size=(60.0, 1.0, 60.0), **kw)
    mmap = np.ones(grid.shape, dtype=np.int32)
    mmap[0:5, :, 0:5] = 0
    fuel = Material(name="fuel", sigma_a=[0.010, 0.08], **KW)
    if kind == "absorption":
        fuel = fuel.replace(sigma_a=[0.010, 0.08 * (1.0 - delta)])
    elif kind == "leakage":
        fuel = fuel.replace(diffusion=[1.4 * (1.0 + 20 * delta), 0.4 * (1.0 + 20 * delta)])
    elif kind == "scatter":
        fuel = fuel.replace(sigma_s=[[0.0, 0.018 * (1.0 + 20 * delta)], [0.0005, 0.0]])
    return grid, [fuel, REFL], mmap


def _solver(method, geometry, kind=None, delta=0.0):
    grid, mats, mmap = _core(geometry, kind, delta)
    if method == "diffusion":
        return DiffusionEigenSolver(grid, mats, mmap, bc=BC, device=DEVICE)
    cls, order = METHODS[method]
    return sdpn_eigen_solver(cls(grid, None, KIN, order=order, bc=BC, device=DEVICE), mats, mmap)


def _shapes(method, geometry):
    solver = _solver(method, geometry)
    family = DiffusionShapes if method == "diffusion" else SDPNShapes
    forward = solver.solve(**EIG)
    shape = family.forward_shape(solver, forward)
    adjoint = family.adjoint_shape(solver, solver.solve(adjoint=True, **EIG))
    return family, shape, adjoint, forward.k_eff


@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_sp1_moment_projection_is_the_diffusion_projection(geometry):
    family, forward, adjoint, k = _shapes("sp1", geometry)
    sp1 = family.project(_solver("sp1", geometry), forward, adjoint, KIN, k)
    family, forward, adjoint, k = _shapes("diffusion", geometry)
    diffusion = family.project(_solver("diffusion", geometry), forward, adjoint, KIN, k)
    assert sp1.rho == pytest.approx(diffusion.rho, abs=1e-10)
    assert sp1.generation_time == pytest.approx(diffusion.generation_time, rel=1e-9)
    np.testing.assert_allclose(sp1.beta, diffusion.beta, rtol=1e-9)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_eigen_anchor_projects_to_zero_reactivity(method, geometry):
    family, forward, adjoint, k = _shapes(method, geometry)
    assert abs(family.project(_solver(method, geometry), forward, adjoint, KIN, k).rho) < 2e-10


def test_broken_loss_without_in_scatter_misses_the_anchor(monkeypatch):
    family, forward, adjoint, k = _shapes("sp3", "cartesian")
    real = SDPNShapes.loss_importance.__func__

    def no_in_scatter(cls, solver, fwd, adj):            # broken: in-scatter dropped
        sigma_s = solver.sigma_s
        solver.sigma_s = [[None] * len(row) for row in sigma_s]
        try:
            return real(cls, solver, fwd, adj)
        finally:
            solver.sigma_s = sigma_s

    monkeypatch.setattr(SDPNShapes, "loss_importance", classmethod(no_in_scatter))
    assert abs(family.project(_solver("sp3", "cartesian"), forward, adjoint, KIN, k).rho) > 1e-3


@pytest.mark.parametrize("kind", ["absorption", "leakage", "scatter"])
@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_frozen_shape_reactivity_is_first_order_exact(method, kind):
    family, forward, adjoint, k = _shapes(method, "cylindrical")
    errors = []
    for delta in (2e-3, 1e-3):
        k_new = _solver(method, "cylindrical", kind, delta).solve(**EIG).k_eff
        rho = family.project(_solver(method, "cylindrical", kind, delta),
                             forward, adjoint, KIN, k).rho
        errors.append(abs(rho - (1.0 / k - 1.0 / k_new) * k))
    assert errors[0] / errors[1] == pytest.approx(4.0, abs=0.15), errors


def test_started_corrector_is_the_ordinary_march():
    grid, mats, mmap = _core("cartesian")
    hot = [mats[0].replace(sigma_a=[0.010, 0.0795]), REFL]
    problem = lambda t: (mats if t <= 0 else hot, mmap)        # noqa: E731
    solver = TransientSPNSolver(grid, problem, KIN, order=1, bc=BC, device=DEVICE)
    plain = SDPNTransientStepper(solver, tol_step=1e-12, steady_kwargs=EIG, time_scheme="bdf2")
    plain.initialize(0.01)
    eig = sdpn_eigen_solver(solver, mats, mmap)
    steady = eig.solve(**EIG)
    U = SDPNShapes.forward_shape(eig, steady)
    S = eig.fields.fission_source(list(SDPNShapes.scalar_of(eig, U))) / steady.k_eff
    C = np.stack([(KIN.beta[i] / KIN.decay[i]) * S for i in range(KIN.n_families)])
    started = started_sdpn_stepper(solver, U, C, steady.k_eff, steady, dt=0.01,
                                   tol_step=1e-12, time_scheme="bdf2")
    for _ in range(4):
        plain.advance(0.01)
        started.advance(0.01)
    a, b = plain.result(), started.result()
    np.testing.assert_allclose(b.power, a.power, rtol=1e-9, atol=0)      # 3.8e-11 measured
    np.testing.assert_allclose(asnumpy(b.precursors), asnumpy(a.precursors), rtol=1e-9)


# ------------------------------------------------- IQS with SP_N/SDP_N shapes
def _iqs_context():
    from garnet.coupling import CouplingContext
    grid, mats, mmap = _core("cartesian")
    return grid, mats, mmap, CouplingContext(
        grid=grid, materials=mats, material_map=mmap, thermal_materials=None, feedback=None,
        total_power=None, bc=BC, device=DEVICE, kinetics=KIN, solver_cls=DiffusionEigenSolver,
        eigen_kwargs=EIG)


def _iqs_errors(method, shape_dts):
    """Max |dP/P| of SP_N/SDP_N IQS against the method's own full transient
    (two-group core, thermal absorption -0.6 % at t = 0+, 8 steps of 2.5 ms)."""
    from garnet._qs_shapes import SDPNShapeFamily
    from garnet.quasistatic import quasistatic_coupled_transient
    grid, mats, mmap, _ = _iqs_context()
    hot = [mats[0].replace(name="hot", sigma_a=[0.010, 0.0795]), REFL]
    cls, order = METHODS[method]
    options = dict(order=order, bc=BC, device=DEVICE)
    full = cls(grid, lambda t: (mats if t <= 0 else hot, mmap), KIN, **options).solve(
        0.02, 2.5e-3, tol_step=1e-11, steady_kwargs=EIG)
    out = []
    for shape_dt in shape_dts:
        iqs = quasistatic_coupled_transient(
            _iqs_context()[3], 0.02, 2.5e-3, shape_dt=shape_dt, shape_method="iqs",
            problem_at=lambda t: (mats if t <= 0 else hot, mmap, None, None),
            shapes=SDPNShapeFamily(cls, options, dict(tol_step=1e-11)))
        out.append(float(np.max(np.abs(np.asarray(iqs.power) / np.asarray(full.power) - 1))))
    return out


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_iqs_with_transport_shapes_is_the_full_transient_at_shape_dt_dt(method):
    """With shape_dt == dt IQS is one full step (diffusion: 9.9e-9). SP3
    2.7e-9, SDP3 1.2e-8; at 4 dt the IQS approximation, 9.7e-5."""
    exact, coarse = _iqs_errors(method, (2.5e-3, 1e-2))
    assert exact < 5e-8
    assert 1e-6 < coarse < 5e-4


def test_iqs_sees_the_moment_projection(monkeypatch):
    """Broken: the time importance with only the diagonal of the time matrix
    misses the shape_dt == dt identity by 6.6e-4 (from 2.7e-9); the loss
    without in-scatter by 0.33."""
    real = SDPNShapes.time_importance

    def diagonal(solver, forward, adjoint, kinetics):
        saved = [op.time_weights for op in solver.ops]
        for op in solver.ops:
            tw = op.time_weights
            op.time_weights = [[tw[i][j] if i == j else 0.0 for j in range(len(tw))]
                               for i in range(len(tw))]
        try:
            return real(solver, forward, adjoint, kinetics)
        finally:
            for op, tw in zip(solver.ops, saved):
                op.time_weights = tw

    monkeypatch.setattr(SDPNShapes, "time_importance", staticmethod(diagonal))
    assert _iqs_errors("sp3", (2.5e-3,))[0] > 1e-4


@pytest.mark.parametrize("method", ["sp3", "sdp1"])
def test_model_sp3_quasistatic_is_the_sp3_transient_at_shape_dt_dt(method):
    """transient(method="sp3", time=TimeControl(quasistatic=...)) through the model API: the
    SP3 shapes and corrector, equal to transient(method="sp3") when
    shape_dt == dt; "sdp1" too since it is the U-form SDP1 (2026-12-15)."""
    from garnet import Model
    grid, mats, mmap = _core("cartesian")
    model = Model.from_grid(grid, mats, mmap, bc=BC, kinetics=KIN)
    hot = mats[0].replace(name="hot", sigma_a=[0.010, 0.0795])
    kw = dict(materials_at=lambda t: {"fuel": hot} if t > 0 else {}, device=DEVICE,
              method=method, steady_kwargs=EIG)
    full = model.transient(0.01, 2.5e-3, tol_step=1e-11, **kw)
    iqs = model.transient(0.01, 2.5e-3, time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.0025)),
                          iqs_kwargs={"tol_step": 1e-11}, **kw)
    assert full.power[-1] > 1.5
    np.testing.assert_allclose(iqs.power, full.power, rtol=5e-8)


# ------------------------------------------------------------------- S_N shapes
def _sn_case(engine, problem=None):
    """The two-group 8 x 8 core of test_transient_tri_sn_levels on the tri
    levels engine (scheme 'scb' or 'step', '-p2': P2 scattering), three
    layers of a smaller one ('prism-scb') or a Cartesian 8 x 8 grid (vacuum,
    or '-reflective': a quarter core, two faces of each)."""
    import test_transient_tri_sn_levels as TS
    from garnet import Grid as CartGrid
    from garnet.transient import TransientSNSolver
    from garnet.tri_sn import TriSNTransportSolver
    problem = problem or TS._step
    if engine.startswith("cartesian"):
        grid = CartGrid(shape=(8, 8, 1), size=(12.0, 12.0, 1.0))
        mmap = np.zeros(grid.shape, int)
        mmap[:2] = 1
        mmap[:, :2] = 1

        def cart_problem(t):
            return (problem(t)[0], mmap) + tuple(problem(t)[2:])
        return grid, mmap, lambda: TransientSNSolver(
            grid, cart_problem, TS.KIN, n_polar=2, n_azi=8, acceleration="dsa",
            bc=((("vacuum", "reflective"),) * 2 + (("reflective", "reflective"),)
                if engine.endswith("reflective") else "vacuum"),
            device=DEVICE), \
            cart_problem
    if engine.startswith("prism"):
        from garnet import TriGrid
        layers = TriGrid((5, 5, 2, 3), 2.5, 9.0)
        lmap = np.zeros(layers.shape, int)
        lmap[:1] = 1

        def layered(t):
            return (problem(t)[0], lmap)
        return layers, lmap, lambda: TransientSNSolver(
            layers, layered, TS.KIN, bc="vacuum", engine_cls=TriSNTransportSolver, n_polar=1,
            n_azi=8, scheme="scb", engine="levels", device=DEVICE), layered
    return TS.GRID, TS.MMAP, lambda: TransientSNSolver(
        TS.GRID, problem, TS.KIN, bc="vacuum", engine_cls=TriSNTransportSolver, n_polar=2,
        n_azi=8, scheme=engine.split("-")[1], engine="levels", device=DEVICE,
        scattering_order=2 if engine.endswith("p2") else 0), problem


def _sn_projection_errors(engine):
    """|rho_proj - (1 - k0/k)| of the t = 0 S_N shape projected on a fuel
    fast->thermal P0 transfer +4, 2, 1 %: the in-scatter source is
    isotropic, so any weight with the adjoint's scalar flux is exact to
    first order and the error second order."""
    import test_transient_tri_sn_levels as TS
    from garnet._qs_shapes import SNShapeFamily
    grid, mmap, make, _ = _sn_case(engine)

    class Ctx:
        pass
    Ctx.grid = grid
    family = SNShapeFamily(make())
    base = family.build(Ctx, (TS.BASE, mmap, None, None), None)
    forward = base.solve(tol_k=1e-11, tol_source=1e-10)
    shape = base.state
    adjoint = family.adjoint_shape(base, base.solve(adjoint=True, tol_k=1e-11,
                                                    tol_source=1e-10))
    errors = []
    for delta in (0.04, 0.02, 0.01):
        s = np.array(TS.FUEL.sigma_s_moments, float)
        s[0, 0, 1] *= 1.0 + delta
        fuel = TS.FUEL.replace(name="fuel+", sigma_s=s[0].tolist(), sigma_s_moments=s)
        pert = family.build(Ctx, ([fuel] + list(TS.BASE[1:]), mmap, None, None), None)
        k = pert.solve(tol_k=1e-11, tol_source=1e-10).k_eff
        rho = family.project(pert, shape, adjoint, TS.KIN, forward.k_eff).rho
        errors.append(abs(rho - (1.0 - forward.k_eff / k)))
    return errors


@pytest.mark.parametrize("engine", ["tri-step", "cartesian"])
def test_sn_projection_is_second_order(engine):
    """Ratios 3.94, 3.97 on both engines (tri: reversed-angle adjoint;
    Cartesian: the engine-level transpose of the forward one)."""
    errors = _sn_projection_errors(engine)
    for coarse, fine in zip(errors, errors[1:]):
        assert 3.6 < coarse / fine < 4.4


def _angular_case(case):
    """(family, base problem spec, perturbed spec of delta) with a change that
    the angular dependence of psi+ sees: the total cross section, or (last
    case) the P1 scattering moment alone. One corner of the core is excised."""
    import test_transient_tri_sn_levels as TS
    from garnet import TriGrid
    from garnet.transient import TransientSNSolver
    from garnet._qs_shapes import SNShapeFamily
    from garnet.tri_sn import TriSNTransportSolver
    if case.startswith("cartesian"):
        grid, mmap, make, _ = _sn_case(case)
    else:
        nz = (3,) if case.startswith("prism") else ()
        grid = TriGrid((5, 5, 2) + nz, 2.5, *((9.0,) if nz else ()))
        mmap = np.zeros(grid.shape, int)
        mmap[:1] = 1
        active = np.ones(grid.shape, bool)
        active[4, 4] = False
        order = 2 if "p2" in case else 0

        def make():
            return TransientSNSolver(
                grid, lambda t: (TS.BASE, mmap), TS.KIN, bc="vacuum", active=active,
                engine_cls=TriSNTransportSolver, n_polar=2, n_azi=8,
                scheme="step" if "step" in case else "scb",
                engine="lu" if case.endswith("lu") else "levels", scattering_order=order,
                device="cpu" if case.endswith("lu") else DEVICE)

    def perturbed(delta):
        s = np.array(TS.FUEL.sigma_s_moments, float)
        if case.endswith("moment"):
            s[1] *= 1.0 + 4.0 * delta
            fuel = TS.FUEL.replace(name="fuel+", sigma_s_moments=s)
        else:
            fuel = TS.FUEL.replace(
                name="fuel+", total=np.asarray(TS.FUEL.total) * (1.0 + delta),
                sigma_a=np.asarray(TS.FUEL.sigma_a) + delta * np.asarray(TS.FUEL.total))
        return ([fuel] + list(TS.BASE[1:]), mmap, None, None)
    return grid, SNShapeFamily(make()), (TS.BASE, mmap, None, None), perturbed


def _angular_projection_errors(case):
    grid, family, spec, perturbed = _angular_case(case)

    class Ctx:
        pass
    Ctx.grid = grid
    tol = dict(tol_k=1e-11, tol_source=1e-10)
    import test_transient_tri_sn_levels as TS
    base = family.build(Ctx, spec, None)
    k0 = base.solve(**tol).k_eff
    shape = base.state
    adjoint = family.adjoint_shape(base, base.solve(adjoint=True, **tol))
    errors, worth = [], []
    for delta in (0.02, 0.01, 0.005):
        pert = family.build(Ctx, perturbed(delta), None)
        exact = 1.0 - k0 / pert.solve(**tol).k_eff
        errors.append(abs(family.project(pert, shape, adjoint, TS.KIN, k0).rho - exact))
        worth.append(abs(exact))
    return errors, worth


ANGULAR_CASES = ["tri-step", "tri-scb", "tri-scb-lu", "cartesian",
                 "cartesian-reflective", "prism-step", "prism-scb", "tri-scb-p2",
                 "prism-scb-p2", "tri-scb-p2-moment"]


@pytest.mark.parametrize("case", ANGULAR_CASES)
def test_sn_projection_is_second_order_for_angle_dependent_changes(case):
    """rho of a frozen shape for a change of Sigma_t (or of the P1 scattering
    alone): second order with the angular adjoint, because the reversed sweep
    is the discrete transpose of the forward one in every scheme."""
    errors, worth = _angular_projection_errors(case)
    print(case, errors, worth)
    for coarse, fine in zip(errors, errors[1:]):
        assert 3.5 < coarse / fine < 4.5


@pytest.mark.parametrize("case", ANGULAR_CASES)
@pytest.mark.parametrize("broken", ["scalar-weight", "not-reversed"])
def test_sn_angular_projection_breaks(case, broken, monkeypatch):
    """Broken on purpose: the scalar weight (before 2026-12-28), and psi+ read
    at O instead of -O, leave a first-order error."""
    from garnet import _qs_shapes
    if broken == "scalar-weight":
        real = _qs_shapes.SNPairing.__init__

        def scalar(self, xp, eng, forward, adjoint):
            real(self, xp, eng, forward, adjoint)
            self.excess = [0.0 * e for e in self.excess]
            self.moments = None
        monkeypatch.setattr(_qs_shapes.SNPairing, "__init__", scalar)
    else:
        monkeypatch.setattr(_qs_shapes, "reversed_ordinates",
                            lambda eng: np.arange(len(eng.w)))
    errors, _ = _angular_projection_errors(case)
    print(case, broken, errors)
    # what the test above requires is missed: a first-order part is left (its
    # ratio is 2, or anything where it cancels the second-order part)
    assert not all(3.5 < a / b < 4.5 for a, b in zip(errors, errors[1:]))


@pytest.mark.parametrize("broken", ["carry-dropped", "forward-as-adjoint"])
def test_sn_projection_breaks(broken, monkeypatch):
    """Broken on purpose: dropping the local-term carry of the loss makes the
    projected reactivity 0 (ratio 1.97); the forward flux as the weight on
    the Cartesian engine (two groups, downscatter only) loses first order."""
    from garnet._qs_shapes import SNShapeFamily
    if broken == "carry-dropped":
        real = SNShapeFamily._local_loss
        monkeypatch.setattr(SNShapeFamily, "_local_loss",
                            lambda self, eng, phi, grid: 0.0 * real(self, eng, phi, grid))
    else:
        monkeypatch.setattr(SNShapeFamily, "adjoint_engine",
                            lambda self, prob: self.engine(prob))
    errors = _sn_projection_errors("cartesian")
    assert errors[1] / errors[2] < 3.0


def _sn_iqs_error(engine, shape_dt_steps, problem=None, t_end=0.04, dt=0.01, at_shapes=False):
    import test_transient_tri_sn_levels as TS
    from garnet._qs_shapes import SNShapeFamily
    from garnet.coupling import CouplingContext
    from garnet.quasistatic import quasistatic_coupled_transient
    grid, mmap, make, problem = _sn_case(engine, problem)
    # tol_step 1e-9: 1e-10 lies below the amplitude estimate's noise on these
    # steps (W / Fx up to 244, noise 2.4e-9) and failed with NumPy 2.2 (issue #5)
    full = make().solve(t_end, dt, tol_step=1e-9, steady_kwargs=TS.STEADY)
    spec0 = tuple(problem(0.0)) + (None, None)
    ctx = CouplingContext(grid=grid, materials=spec0[0], material_map=spec0[1],
                          thermal_materials=None, feedback=None, total_power=None, bc="vacuum",
                          device=DEVICE, kinetics=TS.KIN, solver_cls=DiffusionEigenSolver,
                          eigen_kwargs=TS.STEADY, mix_material=spec0[2], mix_weight=spec0[3])
    iqs = quasistatic_coupled_transient(
        ctx, t_end, dt, shape_dt=shape_dt_steps * dt, shape_method="iqs",
        problem_at=lambda t: (tuple(problem(t)) + (None, None))[:4],
        shapes=SNShapeFamily(make(), dict(tol_step=1e-9)))
    error = np.abs(np.asarray(iqs.power) / np.asarray(full.power) - 1)
    # ``at_shapes``: at the shape updates only, not between them, where the
    # shape is interpolated
    return float(np.max(error[::shape_dt_steps] if at_shapes else error))


@pytest.mark.parametrize("engine", ["tri-scb", "cartesian", "cartesian-reflective",
                                    "prism-scb", "tri-scb-p2", "tri-scb-blend",
                                    "tri-scb-p2-blend"])
def test_sn_iqs_is_the_sn_transient_at_shape_dt_dt(engine):
    """IQS with S_N shapes and shape_dt == dt reproduces the S_N full
    transient: Cartesian 4.7e-10; with corner SCB (the default since
    2026-12-29) triangles 9.8e-10, prisms 1.4e-9, the moving absorber blend
    (operator changed every step) 1.1e-9. Broken: the precursors marched with
    the emission weight of the interval's start (its corner shape moves):
    7.6e-7 to 8.3e-6, and 2.6e-4 to 7.9e-4 with the blend."""
    import test_transient_tri_sn_levels as TS
    problem = TS._moving_blend if engine.endswith("blend") else None
    assert _sn_iqs_error(engine.replace("-blend", ""), 1, problem) < 5e-9


@pytest.mark.parametrize("engine", ["tri-scb", "cartesian", "prism-scb", "tri-scb-p2"])
def test_broken_angular_generation_time_alone_misses_the_transient(engine, monkeypatch):
    """Broken on purpose: an angular Lambda with a scalar-weighted rho (the
    angular terms of the loss dropped) is not consistent with the march; the
    shape_dt == dt identity is missed by far more than its 5e-9."""
    from garnet import _qs_shapes
    real = _qs_shapes.SNPairing.__init__

    def lambda_only(self, xp, eng, forward, adjoint):
        real(self, xp, eng, forward, adjoint)
        self.excess, self.rate_excess = [0.0 * e for e in self.excess], 0.0
        self.moments = None
    monkeypatch.setattr(_qs_shapes.SNPairing, "__init__", lambda_only)
    error = _sn_iqs_error(engine, 1)
    print("lambda only", engine, error)
    assert error > 1e-4


@pytest.mark.parametrize("engine", ["tri-scb", "tri-scb-p2", "cartesian", "prism-scb"])
def test_angular_weight_beats_the_scalar_one_at_coarse_shapes(engine, monkeypatch):
    """shape_dt = 2 dt: the angular weight against the scalar one in every
    term (the weight before 2026-12-28), at the shape updates. Corner SCB on
    triangles 5e-5 against 1.1e-4, the cell form 3e-5 against 3.9e-4. The step
    inside the first interval is off by 1e-3 to 3e-3 with either (1.8e-3
    angular, 1.1e-3 scalar with corners): its shape is interpolated."""
    from garnet import _qs_shapes
    angular = _sn_iqs_error(engine, 2, t_end=0.08, at_shapes=True)

    def scalar(self, xp, eng, forward, adjoint):
        self.corners = None                  # cell means in every term
        self.product = [xp.asarray(adjoint.phi[g] * forward.phi[g]).reshape(-1)
                        for g in range(eng.G)]
        self.excess = [0.0 * p for p in self.product]
        self.rate_excess, self.moments = 0.0, None
    monkeypatch.setattr(_qs_shapes.SNPairing, "__init__", scalar)
    exact = _sn_iqs_error(engine, 1)
    coarse = _sn_iqs_error(engine, 2, t_end=0.08, at_shapes=True)
    print("coarse", engine, angular, coarse)
    assert exact < 5e-9                      # the scalar weight is consistent too
    assert angular < 0.8 * coarse


def test_sn_iqs_coarse_shapes_and_broken_time_term(monkeypatch):
    """At shape_dt = 2 dt the IQS error on the tri step case is 1.7e-3 (the
    scalar adjoint as weight: 3.0e-3; the flux: 0.13). Broken: the corrector's end-shape loss without its
    (1/v) dphi/dt term misses the shape_dt == dt identity by 0.13."""
    assert 1e-4 < _sn_iqs_error("tri-scb", 2) < 1e-2
    import garnet.sn_stepper as S
    real = S.SNTransientStepper.advance

    def advance(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        self._rate_end = [0.0 * r for r in self._rate_end]
        return out
    monkeypatch.setattr(S.SNTransientStepper, "advance", advance)
    assert _sn_iqs_error("tri-scb", 1) > 1e-2


def test_model_sn_quasistatic_is_the_sn_transient_at_shape_dt_dt():
    """transient(method="sn", time=TimeControl(quasistatic=...)) through the model API (S_N
    shapes, transport= settings passed on) equals transient(method="sn")
    when shape_dt == dt; Cartesian 8 x 8 core, two groups."""
    import test_transient_tri_sn_levels as TS
    from garnet import SN, Grid as CartGrid, Model
    grid = CartGrid(shape=(8, 8, 1), size=(12.0, 12.0, 1.0))
    mmap = np.zeros(grid.shape, int)
    mmap[:2] = 1
    mmap[:, :2] = 1
    model = Model.from_grid(grid, TS.BASE, mmap, bc="vacuum", kinetics=TS.KIN)
    kw = dict(materials_at=lambda t: {"fuel": TS.FUEL_UP} if t > 0 else {}, device=DEVICE,
              method="sn", transport=SN(n_polar=2, n_azi=8),
              steady_kwargs=TS.STEADY)
    full = model.transient(0.03, 0.01, tol_step=1e-9, **kw)      # 1e-10: issue #5
    iqs = model.transient(0.03, 0.01, time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.01)),
                          iqs_kwargs={"tol_step": 1e-9}, **kw)
    assert full.power[-1] > 1.5
    np.testing.assert_allclose(iqs.power, full.power, rtol=5e-9)


def test_sn_shape_family_keeps_a_bounded_number_of_engines(monkeypatch):
    """A ramp whose materials are new objects at every time gives every fine
    step its own problem spec, and SNShapeFamily caches engines by the spec's
    identity. The caches keep the ENGINE_CACHE most recently used engines;
    the transient is the one with every engine kept (same power, bit for
    bit) and builds no engine twice. Before (2026-12-11, plain dicts): 8
    fine steps with a shape every 2 left 10 forward and 5 adjoint engines
    alive until the transient returned, one or two more per fine step."""
    import test_transient_tri_sn_levels as TS
    from garnet import SN, Grid as CartGrid, Model, _qs_shapes
    grid = CartGrid(shape=(8, 8, 1), size=(12.0, 12.0, 1.0))
    mmap = np.zeros(grid.shape, int)
    mmap[:2] = 1
    mmap[:, :2] = 1

    def ramp(t):                                  # new Material objects at every call
        if t <= 0:
            return {}
        return {"fuel": TS._mat("fuel~", [0.5, 1.2], TS.FUEL_S0, TS.FUEL_S1,
                                [0.008, 0.20 + 0.0008 * min(float(t), 1.0)])}

    def run(limit):
        families, held = [], []
        init, cached = _qs_shapes.SNShapeFamily.__init__, _qs_shapes.SNShapeFamily._cached

        def catch(self, *args, **kwargs):
            init(self, *args, **kwargs)
            families.append(self)

        def count(self, cache, prob, build):
            def counted(prob):
                builds.append(cache is self._adjoints)
                return build(prob)
            engine = cached(self, cache, prob, counted)
            held.append((len(self._engines), len(self._adjoints)))
            return engine

        builds = []
        monkeypatch.setattr(_qs_shapes.SNShapeFamily, "__init__", catch)
        monkeypatch.setattr(_qs_shapes.SNShapeFamily, "_cached", count)
        monkeypatch.setattr(_qs_shapes.SNShapeFamily, "ENGINE_CACHE", limit)
        model = Model.from_grid(grid, TS.BASE, mmap, bc="vacuum", kinetics=TS.KIN)
        result = model.transient(
            0.08, 0.01, materials_at=ramp, device=DEVICE, method="sn",
            transport=SN(n_polar=2, n_azi=8), steady_kwargs=TS.STEADY,
            time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.02)),
            iqs_kwargs={"tol_step": 1e-8})
        monkeypatch.undo()
        assert len(families) == 1
        return (np.asarray(result.power), max(h[0] for h in held), max(h[1] for h in held),
                len(builds))

    limit = _qs_shapes.SNShapeFamily.ENGINE_CACHE
    power, forward, adjoint, builds = run(limit)
    power_all, forward_all, adjoint_all, builds_all = run(10**9)
    assert forward_all > limit and adjoint_all > limit      # the case overflows the bound
    assert forward <= limit and adjoint <= limit
    assert builds == builds_all                              # nothing dropped was needed again
    assert power[-1] > 1.01
    assert np.array_equal(power, power_all)


def test_a_step_tolerance_below_the_estimate_noise_is_named():
    """Issue #5: a step that runs out of sweeps because tol_step lies below
    the amplitude estimate's noise level (W / Fx = 244: 2.4e-9) says so and
    names the smallest tol_step that can be met; an ordinary failure does not."""
    from garnet.transient import _step_not_converged
    hinted = str(_step_not_converged(0.01, 200, 1.16e-12, 1.94e-10, 1e-10, 1e-10, 1.0, 244.0))
    assert "did not converge (200 sweeps" in hinted
    assert "tol_step=1e-10 cannot be resolved here, use tol_step >= 2.4e-09" in hinted
    plain = str(_step_not_converged(0.01, 200, 1e-6, 1e-6, 1e-8, 1e-8, 1.0, 5.0))
    assert "did not converge" in plain and "cannot be resolved" not in plain
