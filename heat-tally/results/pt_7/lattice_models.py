"""
lattice_models.py -- unit-cell (infinite hex lattice) and finite hex-lattice OpenMC models of the
LFTR channel design from the presentation (slides "Prestavba modelu" ... "Vysledok").

STATUS: built from the deck text and captions, NOT from your original scripts. Written for OpenMC
0.16.0, not yet run. Items the deck does not state are tagged "ASSUMED" -- confirm or change them
in the constants block or via the CLI (lattice_runner.py).

NOTE FOR FUTURE EDITORS (human or agent):
  - Geometry of one cell: salt channel radius R | graphite layer g | Be2C filling the rest of a hexagonal
    cell. Pitch (centre-to-centre) p = 2*(R+g) + w, so w = Be2C wall between neighbouring graphite layers.
  - Unit cell = hexagonal prism, reflective on all faces (infinite lattice: no leakage, k_inf).
  - Finite lattice = HexLattice with n_rings (91 channels = 6 rings, 127 = 7), circular envelope,
    radial + axial reflector, Hastelloy-N vessel. Axial graphite caps stop salt touching Be2C (ASSUMED).
  - Materials come from lftr_model.py (single source of truth for compositions and densities).
  - All lengths cm, densities g/cm3, salt composition in mol% (UF4, ThF4).
"""
import math
import numpy as np
import openmc
import lftr_model as lm

# --------------------------------------------------------------- constants
BEC_DENSITY_NEW = 2.20     # g/cm3, deck caption on the graphite-thickness slides (thesis: 1.90)
GRAPHITE_DENSITY = lm.GRAPHITE_DENSITY   # 1.82, AGG5
THF4_PCT = 8.0             # mol%, thesis reference value ASSUMED unchanged in the new models
UNIT_CELL_HEIGHT = 20.0    # cm; irrelevant for k_inf (reflective z), kept small for speed
VESSEL = lm.VESSEL         # 2.5 cm Hastelloy-N, as in the thesis


# --------------------------------------------------------------- helpers
def pitch(R, g, w):
    return 2.0 * (R + g) + w


def hex_cell_area(p):
    """Area of the hexagon with flat-to-flat distance p."""
    return math.sqrt(3.0) / 2.0 * p * p


def n_channels(n_rings):
    return 3 * n_rings * (n_rings - 1) + 1


def u233_mass_fraction(x_uf4, x_thf4):
    """Mass fraction of U-233 in the salt (composition only; independent of density)."""
    c = 1.0 - x_thf4 - x_uf4
    m_carrier = lm.LIF_IN_CARRIER * lm.M_LIF + (1 - lm.LIF_IN_CARRIER) * lm.M_BEF2
    mass = c * m_carrier + x_thf4 * lm.M_THF4 + x_uf4 * lm.M_UF4["U233"]
    return x_uf4 * 233.040 / mass


def make_materials(uf4_pct, thf4_pct=THF4_PCT, graphite_density=GRAPHITE_DENSITY,
                   bec_density=BEC_DENSITY_NEW, c_tsl="c_Graphite", be_tsl="c_Be_in_BeO"):
    x_u, x_t = uf4_pct / 100.0, thf4_pct / 100.0
    rho = lm.salt_density(x_t, x_u)                       # recomputed for EVERY composition
    fuel = lm.make_fuel(rho, "U233", x_u, x_t)
    graphite = lm.make_graphite(graphite_density, c_tsl)
    bec = lm.make_bec(bec_density, be_tsl, c_tsl)
    return fuel, graphite, bec, rho


def _cells_in_cell(fuel, graphite, bec, R, g, bound=None):
    """Salt / graphite / Be2C cells of ONE channel cell. `bound` (a Region) clips the cells to a
    finite shape (used for the stand-alone unit cell); leave None inside a lattice universe."""
    c1 = openmc.ZCylinder(r=R)
    cells = {"salt": openmc.Cell(name="salt", fill=fuel, region=(-c1 if bound is None else -c1 & bound))}
    if g > 1e-9:
        c2 = openmc.ZCylinder(r=R + g)
        reg = +c1 & -c2
        cells["graphite"] = openmc.Cell(name="graphite", fill=graphite, region=reg if bound is None else reg & bound)
        outer = +c2
    else:
        outer = +c1
    cells["be2c_wall"] = openmc.Cell(name="be2c_wall", fill=bec, region=outer if bound is None else outer & bound)
    return cells


# --------------------------------------------------------------- unit cell
def build_unit_cell(uf4_pct, R, g, w, **mat_kwargs):
    """Infinite hex lattice, one cell, reflective hexagonal prism + reflective z planes.
    Returns (model, named_cells, meta). meta['volumes_cm3'] are per unit cell."""
    fuel, graphite, bec, rho = make_materials(uf4_pct, **mat_kwargs)
    p = pitch(R, g, w)
    prism = openmc.model.HexagonalPrism(edge_length=p / math.sqrt(3.0), orientation="y",
                                        boundary_type="reflective")      # VERIFY signature
    h = UNIT_CELL_HEIGHT
    zb = openmc.ZPlane(z0=-h / 2, boundary_type="reflective")
    zt = openmc.ZPlane(z0=h / 2, boundary_type="reflective")
    bound = -prism & +zb & -zt
    cells = _cells_in_cell(fuel, graphite, bec, R, g, bound)
    mats = [fuel, bec] + ([graphite] if "graphite" in cells else [])
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.temperature = {"default": lm.T_FUEL_K, "method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-R, -R, -h / 2), (R, R, h / 2),
                                                                only_fissionable=True))
    model = openmc.Model(openmc.Geometry(list(cells.values())), openmc.Materials(mats), s)
    A = hex_cell_area(p)
    vol = {"salt": math.pi * R**2 * h,
           "be2c_wall": (A - math.pi * (R + g) ** 2) * h}
    if "graphite" in cells:
        vol["graphite"] = math.pi * ((R + g) ** 2 - R**2) * h
    meta = {"fuel_density": rho, "pitch_cm": p, "salt_fraction": math.pi * R**2 / A,
            "volumes_cm3": vol, "n_channels": 1, "r_entropy": None}
    return model, cells, meta


# --------------------------------------------------------------- finite lattice
def build_hex_lattice(uf4_pct, R, g, w, n_rings, reflector_cm, height, reflector="bec", **mat_kwargs):
    """Finite hex lattice of n_channels(n_rings) channels in a Be2C matrix, circular envelope,
    graphite end caps (thickness g), reflector (radial and axial, `reflector_cm`) and Hastelloy-N vessel.
    ASSUMED: reflector material (bec|graphite), same thickness radially and axially, graphite end caps."""
    fuel, graphite, bec, rho = make_materials(uf4_pct, **mat_kwargs)
    hast = lm.make_hastelloy()
    refl_mat = bec if reflector == "bec" else graphite
    p = pitch(R, g, w)
    N = n_channels(n_rings)

    # one channel cell as a universe (unbounded; the lattice clips it to a hexagon)
    chan = _cells_in_cell(fuel, graphite, bec, R, g, None)
    u_cell = openmc.Universe(cells=list(chan.values()))
    outer_cell = openmc.Cell(name="be2c_outer", fill=bec)           # fills gaps inside the circular envelope
    u_outer = openmc.Universe(cells=[outer_cell])

    lat = openmc.HexLattice()
    lat.center = (0.0, 0.0)
    lat.pitch = (p,)
    lat.orientation = "y"                                            # VERIFY (lattice vs prism orientation)
    lat.outer = u_outer
    lat.universes = [[u_cell] * (6 * k) for k in range(n_rings - 1, 0, -1)] + [[u_cell]]

    r_env = (n_rings - 1) * p + p / math.sqrt(3.0)                   # envelope circle reaching outer hex corners
    r_ro = r_env + reflector_cm
    r_vo = r_ro + VESSEL
    zc = height / 2.0
    zcap = zc + g
    zr = zcap + reflector_cm
    zv = zr + VESSEL

    c_env, c_ro = openmc.ZCylinder(r=r_env), openmc.ZCylinder(r=r_ro)
    c_vo = openmc.ZCylinder(r=r_vo, boundary_type="vacuum")
    pl = lambda z, **k: openmc.ZPlane(z0=z, **k)
    z_cb, z_ct, z_pb, z_pt, z_rb, z_rt = pl(-zc), pl(zc), pl(-zcap), pl(zcap), pl(-zr), pl(zr)
    z_vb, z_vt = pl(-zv, boundary_type="vacuum"), pl(zv, boundary_type="vacuum")

    named = dict(chan)                                               # salt, graphite, be2c_wall (inside lattice)
    named["be2c_outer"] = outer_cell
    core = openmc.Cell(name="core_lattice", fill=lat, region=-c_env & +z_cb & -z_ct)
    named["cap_top"] = openmc.Cell(name="cap_top", fill=graphite, region=-c_env & +z_ct & -z_pt)
    named["cap_bot"] = openmc.Cell(name="cap_bot", fill=graphite, region=-c_env & +z_pb & -z_cb)
    named["refl_top"] = openmc.Cell(name="refl_top", fill=refl_mat, region=-c_env & +z_pt & -z_rt)
    named["refl_bot"] = openmc.Cell(name="refl_bot", fill=refl_mat, region=-c_env & +z_rb & -z_pb)
    named["refl_radial"] = openmc.Cell(name="refl_radial", fill=refl_mat, region=+c_env & -c_ro & +z_rb & -z_rt)
    inner_all = -c_ro & +z_rb & -z_rt
    named["vessel"] = openmc.Cell(name="vessel", fill=hast, region=(-c_vo & +z_vb & -z_vt) & ~inner_all)

    all_cells = [core] + [c for k, c in named.items() if k not in ("salt", "graphite", "be2c_wall", "be2c_outer")]
    mats = openmc.Materials([fuel, bec, graphite, hast])
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.temperature = {"default": lm.T_FUEL_K, "method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-r_env, -r_env, -zc), (r_env, r_env, zc),
                                                                only_fissionable=True))
    model = openmc.Model(openmc.Geometry(all_cells), mats, s)

    A, H = hex_cell_area(p), height
    pi = math.pi
    vol = {"salt": N * pi * R**2 * H,
           "be2c_wall": N * (A - pi * (R + g) ** 2) * H,
           "be2c_outer": (pi * r_env**2 - N * A) * H,
           "cap_top": pi * r_env**2 * g, "cap_bot": pi * r_env**2 * g,
           "refl_top": pi * r_env**2 * reflector_cm, "refl_bot": pi * r_env**2 * reflector_cm,
           "refl_radial": pi * (r_ro**2 - r_env**2) * 2 * zr,
           "vessel": pi * r_vo**2 * 2 * zv - pi * r_ro**2 * 2 * zr}
    if g > 1e-9:
        vol["graphite"] = N * pi * ((R + g) ** 2 - R**2) * H
    meta = {"fuel_density": rho, "pitch_cm": p, "n_channels": N, "r_env_cm": r_env,
            "D_outer_cm": 2 * r_vo, "volumes_cm3": vol, "salt_cell": chan["salt"],
            "entropy_lo": (-r_env, -r_env, -zc), "entropy_hi": (r_env, r_env, zc),
            "salt_fraction": N * pi * R**2 / (pi * r_env**2)}
    return model, named, meta


# --------------------------------------------------------------- critical-UF4 search
def find_critical_uf4(build, bracket=(0.02, 8.0), target=1.0, max_iter=10, tol_k=0.002,
                      run_kwargs=None, workdir="search"):
    """Bisection in ln(UF4 mol%) for k = target. `build(uf4_pct)` must return an openmc.Model.
    Stops when |k - target| < max(tol_k, 2*sigma). Returns (uf4_pct, history) where history is a list of
    (uf4_pct, k, sigma); the answer is the log-linear interpolation of the two closest bracketing points
    when available. k must rise with UF4, which holds for this system. Each iteration runs OpenMC."""
    import os
    lo, hi = math.log(bracket[0]), math.log(bracket[1])
    hist = []
    for i in range(max_iter):
        x = math.exp(0.5 * (lo + hi))
        d = f"{workdir}_{i}"
        os.makedirs(d, exist_ok=True)
        sp_path = build(x).run(cwd=d, output=False, **(run_kwargs or {}))
        with openmc.StatePoint(sp_path) as sp:
            k, sig = sp.keff.nominal_value, sp.keff.std_dev
        hist.append((x, k, sig))
        print(f"  search {i}: UF4 = {x:.4f} mol%  k = {k:.5f} +/- {sig:.5f}", flush=True)
        if abs(k - target) < max(tol_k, 2 * sig):
            break
        if k < target:
            lo = math.log(x)
        else:
            hi = math.log(x)
    below = [h for h in hist if h[1] < target]
    above = [h for h in hist if h[1] >= target]
    if below and above:
        a = max(below, key=lambda h: h[1])
        b = min(above, key=lambda h: h[1])
        t = (target - a[1]) / (b[1] - a[1])
        return math.exp(math.log(a[0]) + t * (math.log(b[0]) - math.log(a[0]))), hist
    return min(hist, key=lambda h: abs(h[1] - target))[0], hist
