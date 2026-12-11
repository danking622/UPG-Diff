#!/usr/bin/env bash
set -euo pipefail

# Staged Martini 2.2P + polarizable water CG-MD setup script for UPG-Diff candidates.
# Usage:
#   bash md_validation/scripts/setup_martini22p_staged.sh NAME SEQUENCE REP [NMOL=150] [BOX_NM=20] [SS_MODE=E]
#
# Required environment / assets:
#   - GROMACS 2026.0 on PATH (or set GMXRC=/path/to/GMXRC)
#   - Martini 2.2P force-field assets in MARTINI_ASSETS_DIR (default: md_validation/assets):
#       martinize_v_2_6_py3.py, triple-w.py, martini_v2.2P.itp,
#       martini_v2.2P_aminoacids.itp, refPOL.gro, pna.gro, pcl.gro, water.gro

if [[ $# -lt 3 ]]; then
  echo "Usage: bash md_validation/scripts/setup_martini22p_staged.sh NAME SEQUENCE REP [NMOL=150] [BOX_NM=20] [SS_MODE=E]"
  exit 1
fi

NAME="$1"
SEQUENCE="$2"
REP="$3"
NMOL="${4:-150}"
BOX_NM="${5:-20}"
SS_MODE="${6:-E}"

MD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS="${MARTINI_ASSETS_DIR:-$MD_DIR/assets}"
MDP_DIR="$MD_DIR/mdp"
BUILD_PDB="$MD_DIR/scripts/build_extended_peptide_pdb.py"
OUT_ROOT="${MD_OUT_ROOT:-$MD_DIR/runs}"
WORK="$OUT_ROOT/${NAME}/rep${REP}"
WATER_GRO="${WATER_GRO:-$ASSETS/water.gro}"
MDRUN_CPU_OPTS="${MDRUN_CPU_OPTS:--nt 8 -pin on}"
MDRUN_GPU_OPTS="${MDRUN_GPU_OPTS:--nb gpu -bonded gpu -gpu_id 0 -nt 8 -pin on}"

if [[ -n "${GMXRC:-}" && -f "$GMXRC" ]]; then
  set +u
  source "$GMXRC"
  set -u
fi

if ! command -v gmx >/dev/null 2>&1; then
  echo "ERROR: 'gmx' not found on PATH. Source GROMACS GMXRC or set GMXRC=/path/to/bin/GMXRC."
  exit 1
fi

if [[ -e "$WORK" ]]; then
  echo "ERROR: Target directory already exists: $WORK"
  exit 1
fi

for f in martinize_v_2_6_py3.py triple-w.py martini_v2.2P.itp martini_v2.2P_aminoacids.itp refPOL.gro pna.gro pcl.gro; do
  if [[ ! -f "$ASSETS/$f" ]]; then
    echo "ERROR: Missing Martini 2.2P asset: $ASSETS/$f (see md_validation/README.md)"
    exit 1
  fi
done
if [[ ! -f "$WATER_GRO" ]]; then
  echo "ERROR: Missing Martini water box: $WATER_GRO (see md_validation/README.md)"
  exit 1
fi

SS="$(python3 -c "print('${SS_MODE}' * len('${SEQUENCE}'))")"

mkdir -p "$WORK"
cd "$WORK"

echo "==> Staged Martini 2.2P setup: $NAME ($SEQUENCE) rep$REP nmol=$NMOL box=${BOX_NM}nm"

python3 "$BUILD_PDB" --sequence "$SEQUENCE" --output monomer_aa.pdb
gmx editconf -f monomer_aa.pdb -o monomer_aa.gro

cp "$ASSETS/martinize_v_2_6_py3.py" ./martinize.py
cp "$ASSETS/triple-w.py" ./triple-w.py
cp "$ASSETS/martini_v2.2P.itp" ./martini_v2.2P.itp
cp "$ASSETS/martini_v2.2P_aminoacids.itp" ./martini_v2.2P_aminoacids.itp
cp "$ASSETS/refPOL.gro" ./refPOL.gro
cp "$ASSETS/pna.gro" ./pna.gro
cp "$ASSETS/pcl.gro" ./pcl.gro
cp "$WATER_GRO" ./water.gro

python3 ./martinize.py \
  -f monomer_aa.pdb \
  -o topol_single.top \
  -x monomer_cg.pdb \
  -ff martini22p \
  -ss "$SS" \
  -p backbone \
  -name molecule_0

ITP_FILE="$(ls -1 molecule_0*.itp | head -n 1)"
MOL_NAME="$(awk '/\[ moleculetype \]/{flag=1;next} flag && $1 !~ /^;/ && NF>=2 {print $1; exit}' "$ITP_FILE")"
gmx editconf -f monomer_cg.pdb -o peptide_cg.gro

cat > topol_peptide.top <<EOF
#include "martini_v2.2P.itp"
#include "martini_v2.2P_aminoacids.itp"
#include "${ITP_FILE}"

[ system ]
Peptide in polarizable water (Martini 2.2P)

[ molecules ]
${MOL_NAME} ${NMOL}
EOF

gmx insert-molecules -ci peptide_cg.gro -nmol "$NMOL" -box "$BOX_NM" "$BOX_NM" "$BOX_NM" -try 2000 -o peptides_${NMOL}.gro
gmx solvate -cp peptides_${NMOL}.gro -cs water.gro -radius 0.21 -o solvated.gro

# Convert ordinary Martini water beads to 3-site polarizable water (PW)
python3 ./triple-w.py solvated.gro solvated_PW.gro

N_PW="$(grep -c " PW " solvated_PW.gro || true)"
cp topol_peptide.top topol.top
echo "PW ${N_PW}" >> topol.top

# Staged energy minimisation & equilibration
gmx grompp -f "$MDP_DIR/em_stage1_steep_lit22p_staged.mdp" -c solvated_PW.gro -p topol.top -o em_stage1.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm em_stage1 $MDRUN_CPU_OPTS

gmx grompp -f "$MDP_DIR/em_stage2_steep_lit22p_staged.mdp" -c em_stage1.gro -p topol.top -o em_stage2.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm em_stage2 $MDRUN_CPU_OPTS

gmx grompp -f "$MDP_DIR/nvt_1fs_lit22p_staged.mdp" -c em_stage2.gro -p topol.top -o nvt_1fs.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm nvt_1fs $MDRUN_CPU_OPTS

gmx grompp -f "$MDP_DIR/npt_2fs_lit22p_staged.mdp" -c nvt_1fs.gro -p topol.top -o npt_2fs.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm npt_2fs $MDRUN_CPU_OPTS

gmx grompp -f "$MDP_DIR/npt_5fs_lit22p_staged.mdp" -c npt_2fs.gro -p topol.top -o npt_5fs.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm npt_5fs $MDRUN_CPU_OPTS

gmx grompp -f "$MDP_DIR/npt_10fs_lit22p_staged.mdp" -c npt_5fs.gro -p topol.top -o npt_10fs.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm npt_10fs $MDRUN_GPU_OPTS

gmx grompp -f "$MDP_DIR/eq_20fs_lit22p_staged.mdp" -c npt_10fs.gro -p topol.top -o eq_20fs.tpr -maxwarn 2
# shellcheck disable=SC2086
gmx mdrun -deffnm eq_20fs $MDRUN_GPU_OPTS

gmx grompp -f "$MDP_DIR/production_200ns_lit22p_staged.mdp" -c eq_20fs.gro -p topol.top -o md_200ns_lit22p_staged.tpr -maxwarn 2
echo "==> Setup complete. Run production with:"
echo "    bash md_validation/scripts/run_production.sh ${NAME} ${REP}"
