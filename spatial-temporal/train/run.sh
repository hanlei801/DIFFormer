#!/bin/bash
module load anaconda/2020.11
module load cuda/11.3
source activate difformer
# export CUDA_LAUNCH_BLOCKING=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
# export WORLD_SIZE=4

# torchrun --standalone --nproc_per_node=6 ViT_train_new_hz.py --gpu 0,1,2,3,4,5
# python WaveViT_wve_inter24_train2.py --gpu 0
#### spatial-temporal prediction ####
## chickenpox
# DIFFormer-s w/ graph
# python main.py --dataset chickenpox --method difformer --lr 0.01 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.2 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123
# # DIFFormer-s w/o graph
# python main.py --dataset chickenpox --method difformer --lr 0.01 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.2 --num_heads 1 --kernel simple --use_bn --use_residual --alpha 0.5 --device 0 --seed 123
# # DIFFormer-a w/ graph
# python main.py --dataset chickenpox --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.2 --num_heads 1 --kernel sigmoid --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123
# # DIFFormer-a w/o graph
# python main.py --dataset chickenpox --method difformer --lr 0.01 --num_layers 2 --hidden_channels 4 --weight_decay 0.005 \
#   --dropout 0.2 --num_heads 1 --kernel sigmoid --use_bn --use_residual --alpha 0.5 --device 0 --seed 123

## covid
# DIFFormer-s w/ graph
# python main.py --dataset covid --method difformer --lr 0.01 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.2 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 --device 1 --seed 123
# # DIFFormer-s w/o graph
# python main.py --dataset covid --method difformer --lr 0.01 --num_layers 2 --hidden_channels 4 --weight_decay 0.005 \
#   --dropout 0.2 --num_heads 1 --kernel simple --use_bn --use_residual --alpha 0.5 --device 1 --seed 123
# # DIFFormer-a w/ graph
# python main.py --dataset covid --method difformer --lr 0.01 --num_layers 2 --hidden_channels 4 --weight_decay 0.005 \
#   --dropout 0.5 --num_heads 1 --kernel sigmoid --use_graph --use_bn --use_residual --alpha 0.5 --device 1 --seed 123
# # DIFFormer-a w/o graph
# python main.py --dataset covid --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.005 \
#   --dropout 0.2 --num_heads 1 --kernel sigmoid --use_bn --use_residual --alpha 0.5 --device 1 --seed 123

## wikimath
# DIFFormer-s w/ graph
# python main.py --dataset wikimath --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123
# # DIFFormer-s w/o graph
# python main.py --dataset wikimath --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.0 --num_heads 1 --kernel simple --use_bn --use_residual --alpha 0.5 --device 1 --seed 123
# # DIFFormer-a w/ graph
# python main.py --dataset wikimath --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.0 --num_heads 1 --kernel sigmoid --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123
# # DIFFormer-a w/o graph
# python main.py --dataset wikimath --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.0 --num_heads 1 --kernel sigmoid --use_bn --use_residual --alpha 0.5 --device 1 --seed 123

## windmill_output_medium
# DIFFormer-s w/ graph
# python main.py --dataset windmill_output_medium --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123 \
#   --nodes 70775 --features 12

# python main.py --dataset pems-bay --method difformer --lr 0.005 --num_layers 2 --hidden_channels 4 --weight_decay 0.0 \
#   --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123


python ../main/main.py --dataset adcirc_ssh --method difformer --lr 0.005 --num_layers 2 --hidden_channels 1 --weight_decay 0.0 \
  --dropout 0.0 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 --device 0 --seed 123 \
  --nodes 37519 --features 6 --num_timesteps_in 6 --num_timesteps_out 1
