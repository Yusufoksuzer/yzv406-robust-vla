#!/usr/bin/env bash
# E3: λ taraması (kapalı / 1.5 / 3.0) ve random mask. Tekrar çalıştırınca devam eder.
# T: upstream-vla, libero, env, pristine_base klasörlerini içeren değerlendirme ortamı.
# V: cam.npz/.json ve blur.npz/.json görev vektörleri.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
T=${EVAL_ENV:?EVAL_ENV gerekli}
V=${VECTORS:?VECTORS gerekli}
W=${OUT:-$REPO/runs/mask_ablation}
mkdir -p $W
cd "$T/upstream-vla" || exit 1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg LIBERO_CONFIG_PATH=$T/cfg
export PYTHONPATH=$PWD:$T/libero:$REPO:$REPO/analysis
export TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=$T/env/bin/python
cap() { systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=1G "$@"; }

build() {  # ad aday [seed]
  local model=$T/e3-$1
  [ -f $model/merge_manifest.json ] && return
  rm -rf $model
  cap $PY $REPO/analysis/lowmem_merge_cli.py $V/cam.npz $V/blur.npz $REPO/results/analysis/mask_ablation/grid.json $2 $W/$1.npz $3 >> $W/merge.log 2>&1 || { echo "MERGE HATA $1"; exit 1; }
  cap $PY -m robust_vla export --base $T/pristine_base --delta $W/$1.npz --output $model >> $W/merge.log 2>&1 || { echo "EXPORT HATA $1"; exit 1; }
  rm $W/$1.npz
}
roll() {  # ad split trials koşullar...
  local name=$1 split=$2 trials=$3; shift 3
  local out=$W/${split}_$name; mkdir -p $out
  $PY $REPO/scripts/rollout_eval.py --checkpoint $T/e3-$name --model $name --split $split --conditions "$@" \
    --trials $trials --config $REPO/configs/perturbations.blur_main.json --out $out >> $out/eval.log 2>&1 || { echo "ROLLOUT HATA $name $split"; exit 1; }
  echo "bitti $name $split $(date +%H:%M)"
}

build ta-003 ta-003
build masked_ta-014 masked_ta-014
build masked_ta-015 masked_ta-015
for s in 0 1 2; do build random015-s$s masked_ta-015 $s; done
for m in ta-003 masked_ta-014 masked_ta-015 random015-s0 random015-s1 random015-s2; do roll $m validation 10 cam blur; done
for m in masked_ta-015 random015-s0 ta-003 random015-s1 random015-s2; do roll $m test 20 cam+blur; done
