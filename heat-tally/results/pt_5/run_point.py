"""
run_point.py -- run ONE point of the thin-barrier campaign on the LFTR layered-cylinder model.

NOTE FOR FUTURE EDITORS (human or agent):
  - CLI contract used by openmc_job.sh:  python run_point.py <options> --id N --threads T
  - Model lives in lftr_model.py (all assumptions tagged ASSUMED there); this file only handles CLI,
    run settings, tallies, and writing results.csv + manifest_<id>.json into the current directory.
  - Statistics defaults are for CALIBRATION (sigma ~0.001). Production runs: --particles 100000
    --inactive 150 --active 200 (plan item 6).
  - Not yet run on OpenMC 0.16.0; a traceback names the failing call.
"""
import argparse, csv, json, os, time
import numpy as np
import openmc
import lftr_model as lm

try:                                   # helper module is optional: the run must never depend on it
    import phase0_scaffold as sc
except Exception:
    sc = None

SEED_BASE = 1000                       # seed = SEED_BASE + point id


def main():
    # Dispatcher: `--model unitcell|lattice` hands over to lattice_runner (same CLI contract for the job script).
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", default="cylinder")
    known, rest = pre.parse_known_args()
    if known.model != "cylinder":
        import lattice_runner
        return lattice_runner.run(rest + ["--model", known.model])

    ap = argparse.ArgumentParser()
    ap.add_argument("--t-barrier", type=float, default=10.0, help="graphite barrier thickness, cm (0 = none)")
    ap.add_argument("--t-bec", type=float, default=21.5, help="Be2C thickness, cm (0 = none)")
    ap.add_argument("--salt-density", type=float, default=None, help="override fuel density g/cm3 (thesis: 2.15)")
    ap.add_argument("--axial-salt-density", type=float, default=1.96, help="clean salt g/cm3 (thesis: 2.05)")
    ap.add_argument("--graphite-density", type=float, default=lm.GRAPHITE_DENSITY, help="g/cm3 (thesis: 1.70)")
    ap.add_argument("--core-height", type=float, default=lm.CORE_HEIGHT)
    ap.add_argument("--fissile", choices=["U233", "U235"], default="U233")
    ap.add_argument("--c-tsl", default="c_Graphite", help="c_Graphite | c_Graphite_10p | c_Graphite_30p | none")
    ap.add_argument("--be-tsl", default="c_Be_in_BeO", help="c_Be_in_BeO | c_Be | none")
    ap.add_argument("--temp-method", default="interpolation", choices=["interpolation", "nearest"])
    ap.add_argument("--particles", type=int, default=50_000)
    ap.add_argument("--inactive", type=int, default=50)
    ap.add_argument("--active", type=int, default=150)
    ap.add_argument("--power-mw", type=float, default=500.0,
                    help="total thermal power used to scale heating tallies; a CHOICE, not a result")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()

    model, cells, meta = lm.build_lftr(
        a.t_barrier, a.t_bec, a.salt_density, a.axial_salt_density, a.graphite_density,
        a.fissile, core_height=a.core_height, c_tsl=a.c_tsl, be_tsl=a.be_tsl,
        temp_method=a.temp_method)

    s = model.settings
    s.particles, s.inactive, s.batches = a.particles, a.inactive, a.inactive + a.active
    s.seed = SEED_BASE + a.id
    mesh = openmc.RegularMesh()
    mesh.dimension = (12, 12, 12)
    mesh.lower_left, mesh.upper_right = meta["entropy_lo"], meta["entropy_hi"]
    s.entropy_mesh = mesh

    # Heating mesh: 1 cm radial bins over the inner region, 10 axial bins over the core height.
    r_grid = np.linspace(0.0, meta["r_in_cm"], int(round(meta["r_in_cm"])) + 1)
    z_grid = np.linspace(-meta["zc"], meta["zc"], 11)
    hmesh = openmc.CylindricalMesh(r_grid=r_grid, z_grid=z_grid, phi_grid=(0.0, 2 * np.pi))  # VERIFY signature
    if sc is not None:
        model.tallies = sc.build_design_tallies(cells["core"], cells.get("bec"))
        model.tallies.extend(sc.build_heating_tallies(cells, ["core"], hmesh))

    t0 = time.time()
    sp_path = model.run(threads=a.threads)
    wall = time.time() - t0

    row = {"id": a.id, "t_barrier_cm": a.t_barrier, "t_bec_cm": a.t_bec, "D_outer_cm": meta["D_outer_cm"],
           "fuel_density": round(meta["fuel_density"], 4), "axial_density": a.axial_salt_density,
           "graphite_density": a.graphite_density, "c_tsl": a.c_tsl, "be_tsl": a.be_tsl,
           "core_height_cm": a.core_height, "fissile": a.fissile,
           "particles": a.particles, "active": a.active, "wall_s": round(wall, 1), "threads": a.threads}
    try:                               # full metrics via the scaffold; fall back to plain k-eff
        row.update(sc.extract_row(sp_path, {}, n_inactive=a.inactive))
    except Exception as e:
        with openmc.StatePoint(sp_path) as sp:
            row.update({"keff": sp.keff.nominal_value, "sigma": sp.keff.std_dev})
        row["note"] = f"extract_row failed: {type(e).__name__}: {e}"

    # ---- power split and peak power density at --power-mw (never lets a failure lose the k-eff) ----
    try:
        with openmc.StatePoint(sp_path) as sp:
            crow, diag = sc.summarize_heating(sp, cells, meta["volumes_cm3"], a.power_mw)
            mrows, peak = sc.summarize_mesh(sp, hmesh, diag["total_heating_eV_per_src"], a.power_mw)
        with open("heating_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
        with open("heating_mesh.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mrows[0])); w.writeheader(); w.writerows(mrows)
        row.update({"power_MW_assumed": a.power_mw, "peak_W_per_cm3": round(peak[0], 3),
                    "peak_r_cm": peak[1], "peak_z_cm": peak[2],
                    "heating_over_kappa": diag["heating_over_kappa"]})
        for r_ in crow:
            row[f"share_{r_['cell']}"] = round(r_["power_share"], 5)
    except Exception as e:
        row["heating_note"] = f"heating summary failed: {type(e).__name__}: {e}"

    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)

    manifest_extra = {"args": vars(a), "fuel_density_used": meta["fuel_density"]}
    try:
        sc.write_manifest(f"manifest_{a.id}.json", s.seed, manifest_extra)
    except Exception as e:
        with open(f"manifest_{a.id}.json", "w") as f:
            json.dump({"openmc_version": openmc.__version__, "seed": s.seed,
                       "xs": os.environ.get("OPENMC_CROSS_SECTIONS"), "args": vars(a),
                       "note": f"scaffold unavailable: {e}"}, f, indent=2)
    print("RESULT", row)


if __name__ == "__main__":
    main()
