"""
lattice_runner.py -- CLI runner for the unit-cell and finite hex-lattice models.
Called from run_point.py when `--model unitcell|lattice` is given (so openmc_job.sh needs no change).

NOTE FOR FUTURE EDITORS (human or agent):
  - Typical workflow (as in the deck): (1) unit cell with --critical finds the UF4 mol% that gives k_inf = 1;
    (2) the finite lattice is run at that UF4 (--uf4 X) and its k-eff shows the leakage penalty;
    (3) both report fuel per MW at the ASSUMED power density --q-salt (MW per m3 of SALT, default 100).
  - Power is a CHOICE: total heating of all regions is scaled to q_salt * salt_volume. Peak W/cm3 in the
    graphite and Be2C walls then shows whether that choice is thermally allowed.
  - Outputs in the current directory: results.csv (one row), heating_cells.csv, manifest_<id>.json,
    chan_power.csv (lattice only), search_history.json (with --critical).
  - Written for OpenMC 0.16.0 and NOT yet run; a traceback names the failing call (VERIFY tags in code).
"""
import argparse, csv, json, os, time
import numpy as np
import openmc
import lattice_models as lmod
import lftr_model as lm

try:
    import phase0_scaffold as sc
except Exception:
    sc = None

SEED_BASE = 1000


def run(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["unitcell", "lattice"], required=True)
    ap.add_argument("--R", type=float, required=True, help="salt channel radius, cm")
    ap.add_argument("--g", type=float, required=True, help="graphite layer thickness, cm")
    ap.add_argument("--w", type=float, default=2.0, help="Be2C wall between graphite layers, cm")
    ap.add_argument("--uf4", type=float, default=None, help="UF4 mol%% (omit with --critical)")
    ap.add_argument("--critical", action="store_true", help="search UF4 mol%% for k = 1 first")
    ap.add_argument("--thf4", type=float, default=lmod.THF4_PCT)
    ap.add_argument("--rings", type=int, default=6, help="lattice rings: 6 -> 91 channels, 7 -> 127")
    ap.add_argument("--reflector-cm", type=float, default=20.0)
    ap.add_argument("--reflector-material", choices=["bec", "graphite"], default="bec")
    ap.add_argument("--height", type=float, default=200.0, help="lattice core height, cm")
    ap.add_argument("--bec-density", type=float, default=lmod.BEC_DENSITY_NEW)
    ap.add_argument("--graphite-density", type=float, default=lmod.GRAPHITE_DENSITY)
    ap.add_argument("--c-tsl", default="c_Graphite")
    ap.add_argument("--be-tsl", default="c_Be_in_BeO")
    ap.add_argument("--q-salt", type=float, default=100.0, help="ASSUMED power density in salt, MW/m3")
    ap.add_argument("--particles", type=int, default=50_000)
    ap.add_argument("--inactive", type=int, default=100)
    ap.add_argument("--active", type=int, default=150)
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args(argv)
    if sc is None:   # this job exists for the tallies; without the scaffold they are silently skipped
        raise SystemExit("phase0_scaffold.py not importable (copy it next to run_point.py): "
                         "heating / leakage / channel-power tallies would be silently missing")
    if not a.critical and a.uf4 is None:
        raise SystemExit("give --uf4 <mol%> or --critical")

    mat = dict(thf4_pct=a.thf4, graphite_density=a.graphite_density, bec_density=a.bec_density,
               c_tsl=a.c_tsl, be_tsl=a.be_tsl)

    def make(uf4, tallies):
        if a.model == "unitcell":
            model, named, meta = lmod.build_unit_cell(uf4, a.R, a.g, a.w, **mat)
        else:
            model, named, meta = lmod.build_hex_lattice(uf4, a.R, a.g, a.w, a.rings, a.reflector_cm,
                                                        a.height, a.reflector_material, **mat)
            m = openmc.RegularMesh()
            m.dimension = (10, 10, 10)
            m.lower_left, m.upper_right = meta["entropy_lo"], meta["entropy_hi"]
            model.settings.entropy_mesh = m
        s = model.settings
        s.particles, s.inactive, s.batches = a.particles, a.inactive, a.inactive + a.active
        s.seed = SEED_BASE + a.id
        if tallies and sc is not None:
            model.tallies = sc.build_design_tallies(named["salt"], named["be2c_wall"])
            model.tallies.extend(sc.build_heating_tallies(named, ["salt"]))
            if a.model == "lattice":                         # power per channel -> radial peaking
                t = openmc.Tally(name="chan_kappa")
                t.filters = [openmc.DistribcellFilter(named["salt"])]
                t.scores = ["kappa-fission"]
                model.tallies.append(t)
        return model, named, meta

    history = None
    uf4 = a.uf4
    if a.critical:
        print("searching critical UF4 ...", flush=True)
        uf4, history = lmod.find_critical_uf4(lambda x: make(x, False)[0],
                                              run_kwargs={"threads": a.threads})
        with open("search_history.json", "w") as f:
            json.dump(history, f)
        print(f"critical UF4 = {uf4:.4f} mol%", flush=True)

    model, named, meta = make(uf4, True)
    t0 = time.time()
    sp_path = model.run(threads=a.threads)
    wall = time.time() - t0

    x_u, x_t = uf4 / 100.0, a.thf4 / 100.0
    w_u = lmod.u233_mass_fraction(x_u, x_t)
    v_salt = meta["volumes_cm3"]["salt"]
    power_mw = a.q_salt * v_salt / 1e6                      # MW (q_salt in W/cm3 == MW/m3 numerically)
    u233_kg = v_salt * meta["fuel_density"] * w_u / 1000.0
    row = {"id": a.id, "model": a.model, "R_cm": a.R, "g_cm": a.g, "w_cm": a.w,
           "uf4_mol_pct": round(uf4, 5), "critical_search": a.critical, "thf4_mol_pct": a.thf4,
           "fuel_density": round(meta["fuel_density"], 4), "pitch_cm": meta["pitch_cm"],
           "salt_fraction": round(meta["salt_fraction"], 4), "n_channels": meta["n_channels"],
           "bec_density": a.bec_density, "graphite_density": a.graphite_density,
           "q_salt_MW_m3_assumed": a.q_salt, "power_MW": round(power_mw, 4),
           "U233_kg": round(u233_kg, 4), "U233_kg_per_MW": round(u233_kg / power_mw, 5),
           "particles": a.particles, "active": a.active, "wall_s": round(wall, 1), "threads": a.threads}
    if a.model == "lattice":
        row["D_outer_cm"] = round(meta["D_outer_cm"], 1)

    with openmc.StatePoint(sp_path) as sp:
        row["keff"], row["sigma"] = sp.keff.nominal_value, sp.keff.std_dev
        try:
            row.update(sc.extract_row(sp_path, {}, n_inactive=a.inactive))   # leakage, Th/U ratio, Be rates
        except Exception as e:
            row["note"] = f"extract_row failed: {type(e).__name__}: {e}"
        try:
            crow, diag = sc.summarize_heating(sp, named, meta["volumes_cm3"], power_mw)
            with open("heating_cells.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
            row["heating_over_kappa"] = diag["heating_over_kappa"]
            for r_ in crow:
                row[f"share_{r_['cell']}"] = round(r_["power_share"], 5)
                row[f"Wcm3_{r_['cell']}"] = round(r_["avg_W_per_cm3"], 4)
        except Exception as e:
            row["heating_note"] = f"heating summary failed: {type(e).__name__}: {e}"
        if a.model == "lattice":
            try:
                v = sp.get_tally(name="chan_kappa").mean.ravel()
                rel = v / v.mean()
                with open("chan_power.csv", "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["instance", "relative_power"])
                    w.writerows(enumerate(rel))
                row["channel_peaking"] = round(float(rel.max()), 4)
            except Exception as e:
                row["peaking_note"] = f"channel tally failed: {type(e).__name__}: {e}"

    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    try:
        sc.write_manifest(f"manifest_{a.id}.json", SEED_BASE + a.id, {"args": vars(a)})
    except Exception as e:
        with open(f"manifest_{a.id}.json", "w") as f:
            json.dump({"openmc_version": openmc.__version__, "args": vars(a), "note": str(e)}, f, indent=2)
    print("RESULT", row)
