"""
phase0_scaffold.py -- helpers for Phase 0 items 5, 6, 7 and 9 of the
Thin-Barrier Graphite-Be2C simulation plan.

STATUS: drafted without a local OpenMC install, so NOT run. Syntax-checked only.
        Before use, check each call marked "VERIFY" against your OpenMC version.

NOTE FOR FUTURE EDITORS (human or agent): constants live in the block below;
every function takes the cells/settings it needs, so nothing here assumes the
layout of the thesis model. Do not hard-code geometry in this file.
"""
import csv, datetime, hashlib, json, os, platform, re, subprocess, time
import numpy as np
import openmc

# ---------------------------------------------------------------- constants
GRAPHITE_DENSITY = 1.82   # g/cm3, AGG5 bulk density (He et al. 2026, Table 4)
INACTIVE, ACTIVE, PARTICLES = 150, 200, 100_000   # plan item 6; raise INACTIVE if entropy has not plateaued
SIGMA_TARGET = 2.0e-4     # pcm-level target for k-eff (plan item 6)


# ------------------------------------------------- item 5: tallies on every run
def build_design_tallies(core_cell, bec_cell=None):
    """Return openmc.Tallies giving the plan's design metrics for one run.

    All scores are per source neutron (OpenMC default), which is what the plan asks for.
    Th-232 capture / U-233 absorption is a ratio: divide the two tallies in post-processing.
    Leakage fraction is NOT a tally here: read it from the statepoint's global tallies
    (see extract_row). VERIFY the global-tally name in your version.
    """
    tallies = openmc.Tallies()

    t = openmc.Tally(name="th232_capture")
    t.filters = [openmc.CellFilter(core_cell)]
    t.nuclides = ["Th232"]
    t.scores = ["(n,gamma)"]
    tallies.append(t)

    t = openmc.Tally(name="u233_absorption")
    t.filters = [openmc.CellFilter(core_cell)]
    t.nuclides = ["U233"]
    t.scores = ["absorption"]
    tallies.append(t)

    if bec_cell is not None:             # no BeC layer (e.g. graphite-only control) -> no Be tallies
        # Be(n,2n) and Be(n,alpha): the (n,a) rate is the 6He -> 6Li poison source for Phase 5.
        t = openmc.Tally(name="be_reactions")
        t.filters = [openmc.CellFilter(bec_cell)]
        t.nuclides = ["Be9"]
        t.scores = ["(n,2n)", "(n,a)"]       # VERIFY score names against your OpenMC version
        tallies.append(t)

        # Flux spectrum in the BeC, 200 log-spaced bins from 1e-5 eV to 20 MeV.
        t = openmc.Tally(name="bec_spectrum")
        t.filters = [openmc.CellFilter(bec_cell),
                     openmc.EnergyFilter(np.logspace(-5, np.log10(2.0e7), 201))]
        t.scores = ["flux"]
        tallies.append(t)
    return tallies


# --------------------------------------- item 6: statistics and convergence
def apply_run_settings(settings, mesh_lower_left, mesh_upper_right, seed, dims=(20, 20, 20),
                       inactive=INACTIVE, active=ACTIVE, particles=PARTICLES):
    """Set batches, histories, seed and a Shannon-entropy mesh over core + reflector.

    mesh_* must enclose the core AND the reflector (plan item 6). dims is a starting guess.
    """
    settings.inactive = inactive
    settings.batches = inactive + active
    settings.particles = particles
    settings.seed = int(seed)             # stored in the manifest (item 7)
    mesh = openmc.RegularMesh()
    mesh.dimension = dims
    mesh.lower_left = mesh_lower_left
    mesh.upper_right = mesh_upper_right
    settings.entropy_mesh = mesh
    return settings


def entropy_plateaued(entropy, n_inactive, window=50, n_sigma=2.0):
    """True if Shannon entropy has settled before the active batches start.

    Compares the mean of the last `window` inactive batches with the `window`
    before them; passes if the shift is under n_sigma * the batch scatter.
    A heuristic, not a proof: always look at the plot for thick-reflector runs.
    """
    e = np.asarray(entropy)[:n_inactive]
    if len(e) < 2 * window:
        return False
    last, prev = e[-window:], e[-2 * window:-window]
    return abs(last.mean() - prev.mean()) < n_sigma * max(last.std(), 1e-12)


# --------------------------------------------- item 7: reproducibility
def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(path, seed, extra=None):
    """Write versions, library hash and seed next to the results.

    Limitation: hashes cross_sections.xml (the library index), not every HDF5 file.
    Record the library's name and release in `extra` as well.
    """
    xs = os.environ.get("OPENMC_CROSS_SECTIONS")
    manifest = {
        "date_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
        "openmc_version": openmc.__version__,
        "python": platform.python_version(),
        "cross_sections_path": xs,
        "cross_sections_sha256": _sha256(xs) if xs and os.path.exists(xs) else None,
        "seed": int(seed),
        "graphite_density_g_cm3": GRAPHITE_DENSITY,
    }
    manifest.update(extra or {})
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def extract_row(statepoint_path, geometry_params, n_inactive=INACTIVE):
    """One CSV row per run: k-eff, sigma, geometry, metrics, entropy flag.

    geometry_params: dict such as {"t_barrier_cm": 1.0, "bec_cm": 12.0, "variant": "a"}.
    """
    with openmc.StatePoint(statepoint_path) as sp:
        keff = sp.keff
        row = dict(geometry_params)
        row.update({
            "keff": keff.nominal_value, "sigma": keff.std_dev,
            "meets_sigma_target": keff.std_dev <= SIGMA_TARGET,
            "entropy_plateaued": entropy_plateaued(sp.entropy, n_inactive),
            "seed": sp.seed,                      # VERIFY attribute name
        })
        # Leakage fraction from global tallies. VERIFY field name for your version.
        gt = sp.global_tallies
        names = gt.dtype.names or ()
        if "leakage" in names or len(gt) >= 4:
            row["leakage_fraction"] = float(gt["mean"][3]) if "mean" in names else None
        th = sp.get_tally(name="th232_capture").mean.sum()
        u = sp.get_tally(name="u233_absorption").mean.sum()
        row["th_capture_over_u_abs"] = float(th / u) if u else None
        try:                                   # absent when the run has no BeC layer
            be = sp.get_tally(name="be_reactions")
            row["be_n2n"] = float(be.get_values(scores=["(n,2n)"]).sum())
            row["be_n_alpha"] = float(be.get_values(scores=["(n,a)"]).sum())
        except LookupError:
            pass
    return row


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# ------------------------------------------------ item 9: cluster benchmark
def benchmark(model_dir, threads):
    """Time one run and report particles/s per core for the plan's cost table.

    Run once for a 1D model and once for a 3D model, on the e-INFRA node type you will use.
    Parses OpenMC's own 'Calculation Rate' line; falls back to wall time.
    """
    t0 = time.time()
    out = subprocess.run(["openmc", "-s", str(threads), model_dir],
                         capture_output=True, text=True)
    wall = time.time() - t0
    m = re.search(r"Calculation Rate \(active\)\s*=\s*([\d.eE+]+)", out.stdout)
    rate = float(m.group(1)) if m else (ACTIVE * PARTICLES) / wall
    return {"threads": threads, "wall_s": wall,
            "particles_per_s_total": rate, "particles_per_s_per_core": rate / threads,
            "parsed_from_openmc": bool(m)}


# ------------------------------------------- power / heating (plan: replace the assumed 100 MW/m3)
EV_J = 1.602176634e-19   # joules per eV


def build_heating_tallies(named_cells, fissile_cell_names, mesh=None):
    """Energy-deposition tallies for ANY model (cylinder, unit cell, hex lattice).

    named_cells: dict name -> openmc.Cell covering every region you want a power share for.
    fissile_cell_names: names of the cells that contain fuel (for the kappa-fission cross-check).
    mesh: optional openmc.CylindricalMesh / RegularMesh for a power-density map.
    'heating-local' = neutron heating with photon energy assumed deposited where born, so photon
    transport can stay OFF. Scores are eV per source particle. VERIFY the score name in your version.
    """
    tallies = openmc.Tallies()
    t = openmc.Tally(name="heating_by_cell")
    t.filters = [openmc.CellFilter(list(named_cells.values()))]
    t.scores = ["heating-local"]
    tallies.append(t)

    t = openmc.Tally(name="kappa_fission")
    t.filters = [openmc.CellFilter([named_cells[n] for n in fissile_cell_names])]
    t.scores = ["kappa-fission"]
    tallies.append(t)

    if mesh is not None:
        t = openmc.Tally(name="heating_mesh")
        t.filters = [openmc.MeshFilter(mesh)]
        t.scores = ["heating-local"]
        tallies.append(t)
    return tallies


def summarize_heating(sp, named_cells, volumes_cm3, power_mw):
    """Turn eV/source-particle into W and W/cm3 for a chosen total thermal power.

    Normalisation: total heating summed over ALL named cells is scaled to power_mw. (Criticality
    fixes only the SHAPE of the flux; the absolute power is a choice -- see the discussion in the
    chat. Peak W/cm3 is then compared with a thermal limit to decide whether power_mw is allowed.)
    Returns (rows, diagnostics): one row per cell, plus total/kappa-fission cross-check.
    """
    df = sp.get_tally(name="heating_by_cell").get_pandas_dataframe()
    id2name = {c.id: n for n, c in named_cells.items()}
    heat = {id2name[int(r["cell"])]: float(r["mean"]) for _, r in df.iterrows()}   # eV / src particle
    total = sum(heat.values())
    p_w = power_mw * 1e6
    rows = []
    for name, h in heat.items():
        w = p_w * h / total
        rows.append({"cell": name, "heating_eV_per_src": h, "power_share": h / total,
                     "power_MW": w / 1e6, "volume_cm3": volumes_cm3[name],
                     "avg_W_per_cm3": w / volumes_cm3[name]})
    kf = float(sp.get_tally(name="kappa_fission").mean.sum())
    return rows, {"total_heating_eV_per_src": total, "kappa_fission_eV_per_src": kf,
                  "heating_over_kappa": total / kf if kf else None}


def summarize_mesh(sp, mesh, total_heating, power_mw):
    """Cylindrical-mesh power density map -> list of rows and the peak. VERIFY bin ordering:
    assumed (z, phi, r) after reshape, r fastest, as for OpenMC's cylindrical mesh."""
    import numpy as _np
    vals = sp.get_tally(name="heating_mesh").mean.ravel()
    r, z = _np.asarray(mesh.r_grid), _np.asarray(mesh.z_grid)
    nr, nz = len(r) - 1, len(z) - 1
    grid = vals.reshape(nz, 1, nr)[:, 0, :]
    p_w = power_mw * 1e6
    rows, peak = [], (0.0, None, None)
    for iz in range(nz):
        for ir in range(nr):
            vol = _np.pi * (r[ir + 1] ** 2 - r[ir] ** 2) * (z[iz + 1] - z[iz])
            wcm3 = p_w * grid[iz, ir] / total_heating / vol
            rows.append({"r_mid_cm": 0.5 * (r[ir] + r[ir + 1]), "z_mid_cm": 0.5 * (z[iz] + z[iz + 1]),
                         "W_per_cm3": wcm3})
            if wcm3 > peak[0]:
                peak = (wcm3, rows[-1]["r_mid_cm"], rows[-1]["z_mid_cm"])
    return rows, peak
