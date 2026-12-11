#!/bin/zsh
# Full pipeline (v3): data, measurement protocol, experiments 1-3, replications, analysis, report.
# One job at a time. Every step leaves a marker in results/v3/done/ and is skipped when the marker exists,
# so the pipeline can be restarted at any time. Python is taken from $PYTHON (default: python).
cd "$(dirname "$0")/.."
py() { PYTORCH_ENABLE_MPS_FALLBACK=1 ${PYTHON:-python} "$@"; }
L=logs; D=results/v3/done; A=results/v3/adapters; mkdir -p $D $L
step() {
  local m=$1 lg=$2; shift 2
  [ -f $D/$m ] && return 0
  echo "start $m $(date '+%d.%m %H:%M')" >> $L/v3_queue.log
  if "$@" >> $L/$lg 2>&1; then touch $D/$m; echo "done  $m $(date '+%d.%m %H:%M')" >> $L/v3_queue.log
  else echo "FAIL  $m $(date '+%d.%m %H:%M')" >> $L/v3_queue.log; fi
}

# data and measurement protocol (the protocol is fixed on dev words only)
step items             build_data.log        py src/build_data.py
step words_qwen        build_words.log       py src/v3/build_words.py qwen
step words_ruadapt     build_words.log       py src/v3/build_words.py ruadapt
step calibrate         calibrate.log         py src/v3/calibrate.py
step calibrate_restore calibrate.log         py src/v3/calibrate_restore.py
step precompute        precompute.log        py src/v3/precompute.py
step vocab_words       vocab_words.log       py src/v3/vocab_words.py
step train_data        train_data.log        py src/v3/train_data.py qwen

# experiments 1 and 2 on the main model
step split_qwen   v3_split_qwen.log   py src/v3/exp1_split.py qwen
step typo_qwen    v3_typo_qwen.log    py src/v3/exp1_typo.py qwen
step merge_qwen   v3_merge_qwen.log   py src/v3/exp1_merge.py qwen
step patch_qwen   v3_patch_qwen.log   py src/v3/exp2_patch.py qwen
step restore_qwen v3_restore_qwen.log py src/v3/restore.py qwen
step cka_vs_cos   cka_vs_cos_qwen.log py src/v3/cka_vs_cos.py qwen

# experiment 3: baseline, four LoRA runs (clean / noise x 2 seeds), evaluation of every adapter
evals() {
  local tag=$1 n=$2; shift 2
  step split_$n   split_$n.log   py src/v3/exp1_split.py $tag "$@" --name $n --max-per 400
  step typo_$n    typo_$n.log    py src/v3/exp1_typo.py $tag "$@" --name $n --segs canon --max-per 300
  step restore_$n restore_$n.log py src/v3/restore.py $tag "$@" --name $n --max-per 300
  step tasks_$n   tasks_$n.log   py src/v3/eval_tasks.py $tag "$@" --name $n
}
for tag in qwen05 qwen; do
  evals $tag ${tag}_base
  for s in 0 1; do for c in clean noise; do
    step train_${tag}_${c}_s$s train_${tag}_${c}_s$s.log py src/v3/train.py $tag --cond $c --seed $s
  done; done
  for s in 0 1; do for c in clean noise; do n=${tag}_${c}_s$s
    [ -f $D/train_$n ] && evals $tag $n --adapter $A/$n
  done; done
done
# full-precision check of the main result of experiment 3
for s in 0 1; do for c in clean noise; do n=qwen_${c}_s$s
  step typo_${n}_f32 typo_${n}_f32.log py src/v3/exp1_typo.py qwen --adapter $A/$n --name ${n}_f32 --segs canon --max-per 300 --dtype float32
done; done

# own vocabulary without training; Belebele for RuAdapt
step vocab_qwen    vocab_qwen.log    py src/v3/eval_vocab.py qwen
step tasks_ruadapt tasks_ruadapt.log py src/v3/eval_tasks.py ruadapt

# replications on two other models
step split_ruadapt   split_ruadapt.log   py src/v3/exp1_split.py ruadapt
step patch_ruadapt   patch_ruadapt.log   py src/v3/exp2_patch.py ruadapt --max-per 300
step typo_ruadapt    typo_ruadapt.log    py src/v3/exp1_typo.py ruadapt --segs canon --max-per 400
step restore_ruadapt restore_ruadapt.log py src/v3/restore.py ruadapt --max-per 400
step split_qwen05    split_qwen05.log    py src/v3/exp1_split.py qwen05
step patch_qwen05    patch_qwen05.log    py src/v3/exp2_patch.py qwen05 --max-per 300

# numerical noise of the device (meaningful on CUDA)
step noise_qwen_bf16   noise_qwen.log py src/v3/diag_batch_noise.py qwen bfloat16
step noise_qwen_f32    noise_qwen.log py src/v3/diag_batch_noise.py qwen float32
step noise_qwen05_bf16 noise_qwen.log py src/v3/diag_batch_noise.py qwen05 bfloat16

# analysis, figures and the report (the report needs the template, see README)
py src/v3/analyze3.py >> $L/analyze3.log 2>&1
py scripts/report_figures.py >> $L/report.log 2>&1
py scripts/make_report.py >> $L/report.log 2>&1
echo "pipeline finished $(date '+%d.%m %H:%M')" >> $L/v3_queue.log
