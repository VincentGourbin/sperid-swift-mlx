#!/usr/bin/env bash
# Imprimabilité jugée par un vrai slicer : Scripts/check-print.sh nuage.ply [autre.ply …] [-- options d'export]
# Chaque .ply (splat 3DGS) → `idol export --stl` (binaire Release) → skill slicer-judge (PrusaSlicer en ligne de
# commande) + planche de rendu Blender si Blender est là. Verdict en dernière ligne.
# Exige : Scripts/check-build.sh d'abord ; PrusaSlicer (brew install --cask prusaslicer) ; le skill slicer-judge
# (SLICER_JUDGE=<dossier du skill>, défaut ~/.claude/skills/slicer-judge).
# Sorties : .local-runs/print/<nom>.stl, report.json, sheet.png ; journal : .local-runs/print/judge.log
set -uo pipefail
cd "$(dirname "$0")/.."
bin=.xcodebuild/Build/Products/Release/idol
judge="${SLICER_JUDGE:-$HOME/.claude/skills/slicer-judge}/scripts"
out=.local-runs/print
[ -x "$bin" ] || { echo "PRINT FAILED : binaire absent, lancer Scripts/check-build.sh"; exit 1; }
[ -f "$judge/judge.py" ] || { echo "PRINT FAILED : skill slicer-judge absent ($judge) — SLICER_JUDGE=<dossier du skill>"; exit 1; }
plys=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do plys+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ ${#plys[@]} -gt 0 ] || { echo "usage : Scripts/check-print.sh nuage.ply [autre.ply …] [-- options d'export]"; exit 1; }
mkdir -p "$out"
: > "$out/judge.log"
stls=()
for ply in "${plys[@]}"; do
  name=$(basename "$ply" .ply)
  "$bin" export --ply "$ply" --stl "$out/$name.stl" "$@" >> "$out/judge.log" 2>&1 \
    || { echo "PRINT FAILED : export de $ply — journal : $out/judge.log"; exit 1; }
  stls+=("$out/$name.stl")
done
python3 -I "$judge/render.py" "$out/sheet.png" "${stls[@]}" >> "$out/judge.log" 2>&1 || true
python3 -I "$judge/judge.py" "${stls[@]}" --json "$out/report.json" --keep "$out/gcode" >> "$out/judge.log" 2>&1
status=$?
grep -E "^== |✘|⚠" "$out/judge.log"
if [ "$status" -eq 0 ]; then
  echo "PRINT OK — $(tail -1 "$out/judge.log") — rapport : $out/report.json, planche : $out/sheet.png"
  exit 0
fi
echo "PRINT FAILED — $(tail -1 "$out/judge.log") — journal : $out/judge.log"
exit 1
