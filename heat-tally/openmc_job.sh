#!/bin/bash
# =============================================================================
# openmc_job.sh -- one OpenMC point (or one element of a job array) on MetaCentrum / e-INFRA CZ
#
# STATUS: drafted from the MetaCentrum documentation; NOT yet run. First run is the
#         benchmark (see the comments at the bottom). Items marked EDIT are yours.
#
# NOTE FOR FUTURE EDITORS (human or agent):
#  - Resources are requested in the #PBS lines. Walltime stays <= ~1 day (plan: "Running on e-INFRA").
#  - Heavy work runs in $SCRATCHDIR (node-local, fast, wiped after the job). Results MUST be copied
#    back to $PBS_O_WORKDIR before exit -- the trap below does that even if the job is killed.
#  - Restart safety: a finished point leaves results/<id>.done and is skipped on resubmission.
#  - One job = one row of points.txt (array index) or the whole file (single job: POINT_ID=1).
# =============================================================================
#PBS -N openmc_pt
#PBS -l select=1:ncpus=8:mem=16gb:scratch_local=20gb
#PBS -l walltime=4:00:00
#PBS -j oe
#PBS -m ae

set -euo pipefail
echo "HOME=$HOME PBS_O_WORKDIR=$PBS_O_WORKDIR host=$(hostname)"   # which storage site does the node see?

# ---- paths: ABSOLUTE on purpose. $HOME differs between storage sites (brno2 vs plzen1 ...) and a job
#      can land on a node that sees a different home than your frontend did. ----
PROJECT="${PROJECT:-/storage/brno2/home/erikradovan/heat-tally}"   # override: qsub -v PROJECT=...
XS_LIB="/storage/brno2/home/erikradovan/data/endfb-viii.0-hdf5/cross_sections.xml"
CONDA_SH="/cvmfs/software.metacentrum.cz/conda/envs/miniforge3-25.3.1-0/etc/profile.d/conda.sh"
ENV_NAME="/storage/brno2/home/erikradovan/.conda/envs/openmc-env"

# ---- which point am I? (PBS Pro arrays set PBS_ARRAY_INDEX; plain qsub does not) ----
POINT_ID="${PBS_ARRAY_INDEX:-1}"
OUT_FINAL="$PROJECT/results"
mkdir -p "$OUT_FINAL"
if [[ -f "$OUT_FINAL/${POINT_ID}.done" ]]; then
    echo "Point $POINT_ID already finished, skipping."; exit 0
fi

# ---- threads: use exactly what PBS gave us, never the whole node ----
NTHREADS="${PBS_NUM_PPN:-8}"                     # fallback = the ncpus requested above
export OMP_NUM_THREADS="$NTHREADS"
export OPENMC_CROSS_SECTIONS="$XS_LIB"

# ---- work in scratch, copy back on ANY exit (success, error or walltime kill) ----
WORK="$SCRATCHDIR/pt_${POINT_ID}"
mkdir -p "$WORK"
copy_back() {
    cp -r "$WORK"/. "$OUT_FINAL/pt_${POINT_ID}/" 2>/dev/null || true
    clean_scratch || true
}
trap copy_back EXIT

cp "$PROJECT"/*.py "$PROJECT/points.txt" "$WORK/"          # ALL modules (run_point imports the others)
cd "$WORK"

# ---- environment ----
set +u                                   # conda activation scripts read unset variables
source "$CONDA_SH"
conda activate "$ENV_NAME"
set -u

# ---- run: line POINT_ID of points.txt holds that point's parameters ----
PARAMS="$(sed -n "${POINT_ID}p" points.txt)"
echo "Point $POINT_ID | params: $PARAMS | threads: $NTHREADS | node: $(hostname)"
python run_point.py $PARAMS --id "$POINT_ID" --threads "$NTHREADS"   # EDIT to match your script's CLI

touch "$WORK/${POINT_ID}.done" && cp "$WORK/${POINT_ID}.done" "$OUT_FINAL/"

# =============================================================================
# HOW TO USE
#   benchmark (plan item 9), single job:   qsub openmc_job.sh
#   small array first, then scale:         qsub -J 1-5 openmc_job.sh      (verify array syntax in docs)
#   status:  qstat -u $USER      delete: qdel <jobid>
# =============================================================================
