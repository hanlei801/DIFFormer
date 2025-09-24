#!/bin/bash
module load anaconda/2020.11
module load cuda/11.3
source activate plot
# export CUDA_LAUNCH_BLOCKING=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

python plot_result.py \
  --dataset adcirc_ssh  --nodes 70775 --features 12\
  --method difformer --lr 0.005 --num_layers 1 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0 --batch_size 32 --num_timesteps_in 12 --num_timesteps_out 1 \
  --runs 1 --save_result

python plot_result.py \
  --dataset adcirc_ssh  --nodes 70775 --features 12\
  --method gcn --lr 0.005 --num_layers 1 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0 --batch_size 32 --num_timesteps_in 12 --num_timesteps_out 1 \
  --runs 1 --save_result

python plot_result.py \
  --dataset adcirc_ssh  --nodes 70775 --features 12\
  --method gat --lr 0.005 --num_layers 1 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0 --batch_size 32 --num_timesteps_in 12 --num_timesteps_out 1 \
  --runs 1 --save_result