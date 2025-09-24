#!/bin/bash
module load anaconda/2020.11
module load cuda/11.3
source activate difformer
# export CUDA_LAUNCH_BLOCKING=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
# export WORLD_SIZE=4

# torchrun --standalone --nproc_per_node=6 ViT_train_new_hz.py --gpu 0,1,2,3,4,5
#### spatial-temporal prediction ####
torchrun --standalone --nproc_per_node=4 ../main/main_ssh.py \
  --dataset adcirc_ssh  --nodes 28310 --features 1\
  --method difformer --lr 0.005 --num_layers 1 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0,1,2,3 --batch_size 1 --num_timesteps_in 1 --num_timesteps_out 1 \
  --runs 1
  # --special_treat knn
