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

# DIFFormer
torchrun --standalone --nproc_per_node=2 ../main/train_ssh.py \
  --dataset adcirc_ssh  --nodes 70775 --features 12\
  --method difformer --lr 0.005 --num_layers 2 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0,1 --batch_size 16 --num_timesteps_in 12 --num_timesteps_out 1 \
  --runs 1 

# GCN
torchrun --standalone --nproc_per_node=2 ../main/train_ssh.py \
  --dataset adcirc_ssh  --nodes 70775 --features 12\
  --method gcn --lr 0.005 --num_layers 2 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0,1 --batch_size 16 --num_timesteps_in 12 --num_timesteps_out 1 \
  --runs 1 

  # GAT
torchrun --standalone --nproc_per_node=2 ../main/train_ssh.py \
  --dataset adcirc_ssh  --nodes 70775 --features 12\
  --method gat --lr 0.005 --num_layers 2 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0,1 --batch_size 16 --num_timesteps_in 12 --num_timesteps_out 1 \
  --runs 1 

# DIFFormer
torchrun --standalone --nproc_per_node=2 ../main/train_ssh.py \
  --dataset adcirc_ssh  --nodes 70775 --features 6\
  --method difformer --lr 0.005 --num_layers 2 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --seed 123 --device 0,1 --batch_size 8 --num_timesteps_in 6 --num_timesteps_out 24 \
  --runs 1 
  # --special_treat knn
