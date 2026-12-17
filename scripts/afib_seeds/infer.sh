#!/bin/bash
# usage: infer.sh <checkpoint> <name> <gpu>  -> /volume/afib_seeds_fixed/eval/<name>/outputs_test.npy (logits, test-parquet order)
CK=$1; NAME=$2; GPU=$3; CODE=/volume/wt/focal-fix; OUT=/volume/afib_seeds_fixed/eval/$NAME; mkdir -p $OUT; cd $OUT
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$CODE WANDB_MODE=disabled /volume/venvs/fss39/bin/python -m fairseq_cli.hydra_inference \
  task.data=/media/data1/achilsowa/datasets/fairseq/mhi-mimic-code15/manifest/finetune/afib-v2-5 task.df_dataset=true \
  common_eval.path=$CK common_eval.results_path=$OUT model.num_labels=1 dataset.valid_subset=test \
  dataset.num_workers=12 common.fp16=false common.wandb_project=null hydra.run.dir=$OUT \
  --config-dir $CODE/examples/w2v_cmsc/config/finetuning/ecg_transformer --config-name eval > $OUT/infer.log 2>&1
