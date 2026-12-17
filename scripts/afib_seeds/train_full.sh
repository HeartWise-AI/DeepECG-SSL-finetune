#!/bin/bash
# Full replicate of heartwise/wcr_afib_5y with the focal-loss fix (branch fix/ra-focal-loss-saturation @2e0c621).
# Released recipe (cfg inside wcr_afib_5y.pt): binary_focal a=0.25 g=2, Adam (0.9,0.98), fixed lr 5e-5, no warmup,
# no clipping, fp16, batch 128, feature_grad_mult 0, df_dataset, 1 GPU; best checkpoint = lowest valid loss.
# usage: train_full.sh <seed> <gpu>
SEED=$1; GPU=$2; CODE=/volume/wt/focal-fix; OUT=/volume/afib_seeds_fixed/seed$SEED
mkdir -p $OUT; cd $OUT
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$CODE WANDB_MODE=disabled /volume/venvs/fss39/bin/python -m fairseq_cli.hydra_train \
  common.fp16=true common.seed=$SEED \
  task.data=/media/data1/achilsowa/datasets/fairseq/mhi-mimic-code15/manifest/finetune/afib-v2-5 \
  model.model_path=/media/data1/achilsowa/results/fairseq/outputs/2024-09-22/03-16-32/checkpoints-all/checkpoint_last.pt \
  task.df_dataset=true model.num_labels=1 criterion._name=binary_focal \
  checkpoint.save_dir=$OUT/checkpoints checkpoint.no_epoch_checkpoints=true \
  optimization.max_epoch=4 dataset.num_workers=12 common.wandb_project=null hydra.run.dir=$OUT \
  --config-dir $CODE/examples/w2v_cmsc/config/finetuning/ecg_transformer --config-name diagnosis_afib \
  > $OUT/train.log 2>&1
