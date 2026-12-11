#!/usr/bin/env bash
set -euo pipefail

# Run or resume 200 ns Martini 2.2P production simulation.
# Usage: bash md_validation/scripts/run_production.sh NAME REP [DEFFNM=md_200ns_lit22p_staged]

if [[ $# -lt 2 ]]; then
  echo "Usage: bash md_validation/scripts/run_production.sh NAME REP [DEFFNM=md_200ns_lit22p_staged]"
  exit 1
fi

NAME="$1"
REP="$2"
DEFFNM="${3:-md_200ns_lit22p_staged}"

MD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${MD_OUT_ROOT:-$MD_DIR/runs}"
WORK="$OUT_ROOT/${NAME}/rep${REP}"
MDRUN_GPU_OPTS="${MDRUN_GPU_OPTS:--nb gpu -bonded gpu -gpu_id 0 -nt 8 -pin on}"

if [[ -n "${GMXRC:-}" && -f "$GMXRC" ]]; then
  set +u
  source "$GMXRC"
  set -u
fi

cd "$WORK"

if [[ ! -f "${DEFFNM}.tpr" ]]; then
  echo "ERROR: Missing ${DEFFNM}.tpr in $WORK. Run setup_martini22p_staged.sh first."
  exit 1
fi

if [[ -f "${DEFFNM}.cpt" ]]; then
  echo "==> Resuming $NAME rep$REP $DEFFNM"
  # shellcheck disable=SC2086
  gmx mdrun -deffnm "$DEFFNM" -cpi "${DEFFNM}.cpt" -append $MDRUN_GPU_OPTS
else
  echo "==> Starting $NAME rep$REP $DEFFNM"
  # shellcheck disable=SC2086
  gmx mdrun -deffnm "$DEFFNM" $MDRUN_GPU_OPTS
fi
