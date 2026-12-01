"""
lftr_model.py -- layered-cylinder OpenMC model of the compact LFTR (Phase 1 / calibration model).

STATUS: rebuilt from the paper (Erik_Masik_LFTR.pdf, sections 3.1-3.4) and the plan, NOT from the
        thesis scripts (lost). Written for OpenMC 0.16.0, not yet run. Remaining ASSUMED items are
        tagged "ASSUMED"; everything else cites the paper section it comes from. All constants are
        in the block below -- change them there, nowhere else.
        Known gaps vs the paper: source spectrum (paper: Watt, uniform in core; here: OpenMC default
        fission source in the core box); S(a,b) for the carbon inside Be2C is unstated in the paper.

NOTE FOR FUTURE EDITORS (human or agent):
  - Geometry (outside in): vessel wall (Hastelloy-N) | BeC | graphite barrier | fuel-salt core,
    all radial layers over the core height; clean-salt axial reflectors above and below the core,
    inside a vessel that also caps top and bottom. Vacuum outside the vessel.
  - "Outer diameter D" in the plan = 2*(R_core + t_barrier + t_bec + VESSEL) = 2*r_vessel_outer.
  - Plan check: R_core=35, t=50, no BeC -> D = 175 cm (matches the thesis number).
  - All dimensions in cm, densities in g/cm3, temperatures in deg C unless a name says _K.
"""
import openmc

# ------------------------------------------------------------------ constants
CORE_RADIUS = 35.0        # cm, from the plan ("FLiBe core R = 35 cm")
CORE_HEIGHT = 200.0       # cm, paper section 3.1.2 ("aktivna zona, vyska 200 cm")
AXIAL_REFLECTOR = 30.0    # cm of clean salt above and below, from the plan
VESSEL = 2.5              # cm Hastelloy-N, from the plan
T_OP_C = 650.0            # deg C operating temperature
GRAPHITE_DENSITY = 1.82   # g/cm3, AGG5 (He et al. 2026, Table 4); thesis value was 1.70
BEC_DENSITY = 1.90        # g/cm3 Be2C, paper section 3.2.2 / Table 1 (note: handbook value may differ)
# Per-material temperatures (K), paper section 3.2.2 / 3.2.1. Fuel and axial salt: 923 K.
T_FUEL_K, T_GRAPHITE_K, T_BEC_K, T_HAST_K = 923.0, 873.0, 823.0, 773.0
LI7_ENRICH = 0.99995      # atom fraction Li-7, paper section 1.3.2 / 3.2.1
X_UF4, X_THF4 = 0.025, 0.080     # mole fractions, from the plan (2.5% UF4 + 8% ThF4)
LIF_IN_CARRIER = 0.72     # 72/28 LiF/BeF2 carrier, from the plan
# Hastelloy-N, weight %, paper section 3.2.2 (71 Ni, 16 Mo, 7 Cr, 5 Fe, 1 Si)
HASTELLOY_WT = {"Ni": 71.0, "Mo": 16.0, "Cr": 7.0, "Fe": 5.0, "Si": 1.0}
HASTELLOY_DENSITY = 8.86

# formula masses, g/mol (isotopic masses rounded; Li taken as ~pure Li-7)
M_LIF, M_BEF2 = 7.016 + 18.998, 9.012 + 2 * 18.998
M_THF4 = 232.038 + 4 * 18.998
M_UF4 = {"U233": 233.040 + 4 * 18.998, "U235": 237.46 + 4 * 18.998}   # U235 = 19.75% enriched


# ------------------------------------------------------------- salt density
def salt_density(x_thf4=X_THF4, x_uf4=X_UF4, T_C=T_OP_C, fissile="U233"):
    """Additive-molar-volume density (g/cm3) of LiF-BeF2 carrier + ThF4 + UF4.

    CALIBRATION (not a first-principles table): carrier molar volume is fixed by the plan's clean
    72/28 FLiBe density 1.96 g/cm3 at 650 C; the (Th,U)F4 molar volume 47.2 cm3/mol is the value that
    reproduces the plan's 3.12 g/cm3 for 2.5% UF4 + 8% ThF4. Both come from the plan's Phase 0
    result (ORNL-TM-4308 based), good to ~1-2%. Replace with the ORNL table when available.
    Expansivity 2.5e-4 /K applied to the whole mixture. Valid only for the 72/28 carrier ratio.
    """
    c = 1.0 - x_thf4 - x_uf4                                   # carrier fraction
    m_carrier = LIF_IN_CARRIER * M_LIF + (1 - LIF_IN_CARRIER) * M_BEF2
    v_carrier = m_carrier / 1.96                               # cm3/mol at 650 C
    v_mf4 = 47.2                                               # cm3/mol at 650 C
    mass = c * m_carrier + x_thf4 * M_THF4 + x_uf4 * M_UF4[fissile]
    vol = (c * v_carrier + (x_thf4 + x_uf4) * v_mf4) * (1 + 2.5e-4 * (T_C - 650.0))
    return mass / vol


# ---------------------------------------------------------------- materials
def _li(mat, n):
    mat.add_nuclide("Li7", n * LI7_ENRICH, "ao")
    mat.add_nuclide("Li6", n * (1 - LI7_ENRICH), "ao")


def make_fuel(density, fissile="U233", x_uf4=X_UF4, x_thf4=X_THF4):
    """72/28 LiF/BeF2 carrier + ThF4 + UF4, atom fractions per 100 formula units.
    x_uf4 / x_thf4 are MOLE FRACTIONS (0.025 = 2.5 mol%), default = the paper's reference salt."""
    c = 1.0 - x_thf4 - x_uf4
    n_lif, n_bef2 = 100 * c * LIF_IN_CARRIER, 100 * c * (1 - LIF_IN_CARRIER)
    n_th, n_u = 100 * x_thf4, 100 * x_uf4
    m = openmc.Material(name="fuel_salt")
    _li(m, n_lif)
    m.add_nuclide("Be9", n_bef2, "ao")
    m.add_nuclide("Th232", n_th, "ao")
    if fissile == "U233":
        m.add_nuclide("U233", n_u, "ao")
    else:                                   # ASSUMED 19.75% enriched alternative
        m.add_nuclide("U235", n_u * 0.1975, "ao")
        m.add_nuclide("U238", n_u * 0.8025, "ao")
    m.add_element("F", n_lif + 2 * n_bef2 + 4 * (n_th + n_u), "ao")
    m.set_density("g/cm3", density)
    m.temperature = T_FUEL_K
    return m


def make_axial_salt(density):
    """Clean 72/28 carrier (no fuel)."""
    n_lif, n_bef2 = 100 * LIF_IN_CARRIER, 100 * (1 - LIF_IN_CARRIER)
    m = openmc.Material(name="axial_salt")
    _li(m, n_lif)
    m.add_nuclide("Be9", n_bef2, "ao")
    m.add_element("F", n_lif + 2 * n_bef2, "ao")
    m.set_density("g/cm3", density)
    m.temperature = T_FUEL_K
    return m


def make_graphite(density, c_tsl):
    m = openmc.Material(name="barrier_graphite")
    m.add_element("C", 1.0)                  # library has C12/C13 only; OpenMC expands natural C
    m.set_density("g/cm3", density)
    if c_tsl != "none":
        m.add_s_alpha_beta(c_tsl)
    m.temperature = T_GRAPHITE_K
    return m


def make_bec(density, be_tsl, c_tsl):
    """Be2C. Thermal data variants of plan Phase 2: be_tsl in {c_Be_in_BeO, c_Be, none}."""
    m = openmc.Material(name="Be2C")
    m.add_nuclide("Be9", 2.0, "ao")
    m.add_element("C", 1.0, "ao")
    m.set_density("g/cm3", density)
    if be_tsl != "none":
        m.add_s_alpha_beta(be_tsl)
    if c_tsl != "none":
        m.add_s_alpha_beta(c_tsl)
    m.temperature = T_BEC_K
    return m


def make_hastelloy():
    m = openmc.Material(name="hastelloy_n")
    for el, wt in HASTELLOY_WT.items():
        m.add_element(el, wt, "wo")
    m.set_density("g/cm3", HASTELLOY_DENSITY)
    m.temperature = T_HAST_K
    return m


# ------------------------------------------------------------------ geometry
def build_lftr(t_barrier, t_bec, salt_density_override=None, axial_density=1.96,
               graphite_density=GRAPHITE_DENSITY, fissile="U233", core_radius=CORE_RADIUS,
               core_height=CORE_HEIGHT, c_tsl="c_Graphite", be_tsl="c_Be_in_BeO",
               temp_K=T_OP_C + 273.15, temp_method="interpolation"):
    """Return (model, cells). t_barrier / t_bec may be 0 to remove that layer."""
    rho_fuel = salt_density_override or salt_density(fissile=fissile)
    fuel = make_fuel(rho_fuel, fissile)
    axial = make_axial_salt(axial_density)
    graphite = make_graphite(graphite_density, c_tsl)
    bec = make_bec(BEC_DENSITY, be_tsl, c_tsl)
    hast = make_hastelloy()

    # radii (cm): core | barrier | BeC | vessel
    r0 = core_radius
    r1 = r0 + t_barrier
    r2 = r1 + t_bec
    r3 = r2 + VESSEL
    zc = core_height / 2.0                       # core half-height
    zr = zc + AXIAL_REFLECTOR                    # axial reflector outer half-height
    zv = zr + VESSEL                             # vessel cap half-height

    c0, c1, c2 = openmc.ZCylinder(r=r0), openmc.ZCylinder(r=r1), openmc.ZCylinder(r=r2)
    c3 = openmc.ZCylinder(r=r3, boundary_type="vacuum")
    z_cb, z_ct = openmc.ZPlane(z0=-zc), openmc.ZPlane(z0=zc)
    z_rb, z_rt = openmc.ZPlane(z0=-zr), openmc.ZPlane(z0=zr)
    z_vb = openmc.ZPlane(z0=-zv, boundary_type="vacuum")
    z_vt = openmc.ZPlane(z0=zv, boundary_type="vacuum")

    in_core_z = +z_cb & -z_ct
    cells = {}
    cells["core"] = openmc.Cell(name="core", fill=fuel, region=-c0 & in_core_z)
    layer_list = [cells["core"]]
    if t_barrier > 1e-9:
        cells["barrier"] = openmc.Cell(name="barrier", fill=graphite, region=+c0 & -c1 & in_core_z)
        layer_list.append(cells["barrier"])
    if t_bec > 1e-9:
        cells["bec"] = openmc.Cell(name="bec", fill=bec, region=+c1 & -c2 & in_core_z)
        layer_list.append(cells["bec"])
    cells["axial_top"] = openmc.Cell(name="axial_top", fill=axial, region=-c2 & +z_ct & -z_rt)
    cells["axial_bot"] = openmc.Cell(name="axial_bot", fill=axial, region=-c2 & +z_rb & -z_cb)
    inner_all = -c2 & +z_rb & -z_rt
    outer_all = -c3 & +z_vb & -z_vt
    cells["vessel"] = openmc.Cell(name="vessel", fill=hast, region=outer_all & ~inner_all)
    layer_list += [cells["axial_top"], cells["axial_bot"], cells["vessel"]]

    mats = openmc.Materials([fuel, axial, graphite, hast] + ([bec] if "bec" in cells else []))
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.temperature = {"default": temp_K, "method": temp_method}
    box = openmc.stats.Box((-r0, -r0, -zc), (r0, r0, zc), only_fissionable=True)
    s.source = openmc.IndependentSource(space=box)
    model = openmc.Model(geometry=openmc.Geometry(layer_list), materials=mats, settings=s)
    import math
    pi, H = math.pi, 2 * zc
    volumes = {"core": pi * r0**2 * H,
               "axial_top": pi * r2**2 * (zr - zc), "axial_bot": pi * r2**2 * (zr - zc),
               "vessel": pi * r3**2 * 2 * zv - pi * r2**2 * 2 * zr}
    if "barrier" in cells:
        volumes["barrier"] = pi * (r1**2 - r0**2) * H
    if "bec" in cells:
        volumes["bec"] = pi * (r2**2 - r1**2) * H
    meta = {"fuel_density": rho_fuel, "D_outer_cm": 2 * r3, "r_in_cm": r2, "zc": zc,
            "volumes_cm3": volumes,
            "entropy_lo": (-r2, -r2, -zr), "entropy_hi": (r2, r2, zr)}
    return model, cells, meta
