import argparse
import os
import random
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch_geometric.data import Data, Batch
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader
from torch_geometric.nn import knn_graph
from torch_geometric_temporal.dataset import WindmillOutputMediumDatasetLoader
import scipy.io as io
from new_dataloder import AdcircSSHDatasetLoader, StaticGraphTemporalSignal
from torch.cuda.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from logger import Logger, save_result
from parse import parse_method, parser_add_main_args
from eval import evaluate

torch.cuda.memory_summary(device=None, abbreviated=False)

### DDP ###
def get_ddp_generator(seed=3405):
    """
    获取分布式训练的随机数生成器。
    Args:
        seed: 随机数种子。
    Returns:
        generator: 配置了种子的随机生成器。
    """
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    g = torch.Generator()
    g.manual_seed(seed + local_rank)
    return g

# NOTE: for consistent data splits, see data_utils.rand_train_test_idx
def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

### Training loop ###


def data_loader(args, device):

    if args.dataset.lower() == 'adcirc_ssh':
        
        tyid_train = tyid_str[0:train_size]
        # 用于存储所有底层数据集
        loader = AdcircSSHDatasetLoader(local_rank=device, dataset_name='train', ids=tyid_train,)
        train_datasets, val_datasets = loader.get_dataset(
                                    # batch_size=args.batch_size,
                                    num_timesteps_in=args.num_timesteps_in,
                                    num_timesteps_out=args.num_timesteps_out,
                                    train_ratio=args.train_ratio,
                                    val_ratio=args.val_ratio,
                                )

        # 计算 x 的均值和标准差
        if device == 0:
            print(f"train_datasets: {len(train_datasets)}")
            print(f"val_datasets: {len(val_datasets)}")
            print(f"train_datasets[0]: {train_datasets[0]}")
            print(f"val_datasets[0]: {val_datasets[0]}")

        # 创建新的加载器
        # 包装为 DataLoader
        g = get_ddp_generator()
        train_sampler = torch.utils.data.SequentialSampler(train_datasets)
        val_sampler = torch.utils.data.SequentialSampler(val_datasets)

        train_loader = DataLoader(train_datasets, batch_size=args.batch_size,sampler=train_sampler, 
                                      num_workers=4, generator=g, 
                                      shuffle=False, collate_fn=Batch.from_data_list)
        
        val_loader = DataLoader(val_datasets, batch_size=args.batch_size, sampler=val_sampler, 
                                    num_workers=4, #generator=g, 
                                    shuffle=False, collate_fn=Batch.from_data_list)

    if device == 0:
        print(f"train_loader: {len(train_loader)}")
        print(f"val_loader: {len(val_loader)}")
    return train_loader, val_loader


def initialize_model_and_optimizer(args):

    # global device
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = local_rank
    # torch.cuda.set_device(device)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model, suffix = parse_method(args, device)

    model.reset_parameters()
    model = DDP(model, device_ids=[device])

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler()

    if device == 0:
        print('MODEL:', model)
    

    return model, suffix, optimizer, scaler, device

def train_and_evaluate(model, suffix, train_loader, val_loader, args, device, optimizer, scaler):

    best_val_cost = np.inf
    no_improve_epoch = 0
    
    for param in model.parameters():
        if param.requires_grad:
            param.retain_grad()

    cost_val_list = []
    cost_tr_list = []
    for epoch in range(args.epochs):

        # train_sampler.set_epoch(epoch)
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
            
        cost_tr = train(model, train_loader, optimizer, device, args, scaler)

        # if device == 0:
        cost_val = evaluate(model, val_loader, device, args)
        # result = [cost_tr, cost_val, cost_te]
        # logger.add_result(run, result)

        # if cost_val < best_val_cost:
        #     best_val_cost = cost_val
            # if args.save_model:
            
            # if not os.path.exists(f'models/{args.dataset}'):
            #     os.makedirs(f'models/{args.dataset}')
            # torch.save(model.state_dict(), f'models/{args.dataset}/{args.method}-{suffix}.pkl')
        # else:
        #     no_improve_epoch += 1
        #     if no_improve_epoch >= args.early_stopping:
        #         break
                    
        if epoch % args.display_step == 0:
            if device == 0:
                print(f'Epoch: {epoch:02d}, '
                    f'Train Cost: {cost_tr:.4f}, '
                    f'Valid Cost: {cost_val:.4f}')
            
        # scheduler.step(cost_val)
        cost_val.cpu().detach().numpy()
        cost_tr.cpu().detach().numpy()

        cost_val_list.append(cost_val)
        cost_tr_list.append(cost_tr)

        # cost_val_list.cpu().detach().numpy()
        # cost_tr_list.cpu().detach().numpy()
    
    if device == 0:

        if not os.path.exists(f'../models/{args.dataset}'):
            os.makedirs(f'../models/{args.dataset}')
        torch.save(model.state_dict(), f'../models/{args.dataset}/{args.method}-{suffix}.pkl')
        

    return cost_tr_list, cost_val_list

def train(model, train_loader, optimizer, device, args, scaler):

    model.train()

    cost_tr = 0.0  # 累计损失
    time = 0    # 累计时间步数
    # if device == 0:
    #     batch_size = train_loader.batch_size
    #     print(f"Batch size: {batch_size}")

    for snapshot in train_loader:
        snapshot = snapshot.to(device)
        # if device == 0:
        #     print(f"snapshot.x: {snapshot.x.shape}")
        #     print(f"snapshot: {snapshot.edge_index.shape}")
        #     print(f"snapshot: {snapshot.edge_attr.shape}")
        #     print(f"snapshot.y: {snapshot.y.shape}")
            # break

        with torch.cuda.amp.autocast():   
            y_hat = model(snapshot.x, snapshot.edge_index, snapshot.edge_attr)
            # if device == 0:
            #     print(f"y_hat: {y_hat.shape}")
            #     print(f"snapshot.y: {snapshot.y.shape}")
            #     break
            cost = torch.mean((y_hat - snapshot.y) ** 2)
        scaler.scale(cost).backward()
        cost_tr += cost
        time += 1

    # cost_tr = cost_tr / (time + 1)
    # print(f"Type of cost_tr: {type(cost_tr)}")
    # print(f"Value of cost_tr: {cost_tr}")

    # scaler.scale(cost_tr).backward(retain_graph=True)
    # scaler.scale(cost_tr).backward()
    # optimizer.step()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()

    cost_tr = cost_tr / (time + 1)
    return cost_tr


def main_training_loop(args):

    if args.special_treat != 'None':
        args.method += '_' + args.special_treat

    # print(f'Method: {args.method}, Suffix: {suffix}')
    logger = Logger(args.runs, args)

    cost_list = []

    for run in range(args.runs):
        
        model, suffix, optimizer, scaler, device = initialize_model_and_optimizer(args)
        train_loader, val_loader = data_loader(args, device)
        # train_dataset, val_dataset, test_dataset = data_loader(args, device)
        cost_tr_list, cost_val_list = train_and_evaluate(model, suffix, train_loader, val_loader, args, device, optimizer, scaler)
        cost_tr_list_cpu = [tensor.cpu().detach().numpy() for tensor in cost_tr_list]
        cost_val_list_cpu = [tensor.cpu().detach().numpy() for tensor in cost_val_list]
        train_losses = np.array(cost_tr_list_cpu)
        val_losses = np.array(cost_val_list_cpu)

        if device == 0:
            
            print(f'Final Train: {train_losses[-1]:.4f} ± {np.std(train_losses):.4f}')
            print(f'Final Valid: {val_losses[-1]:.4f} ± {np.std(val_losses):.4f}')
            # save loss as dat file
            if not os.path.exists(f'../loss/{args.dataset}'):
                os.makedirs(f'../loss/{args.dataset}')
            np.savetxt(f'../loss/{args.dataset}/{args.method}-{suffix}.dat', np.vstack((train_losses, val_losses)).T)
            # logger.add_result(run, [cost_tr_list, cost_val_list])
            plt.figure(figsize=(10, 5))
            plt.plot(train_losses, label='Train Loss')
            plt.plot(val_losses, label='Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss')
            plt.legend()
            plt.grid(True)
            if not os.path.exists(f'../figures/loss/{args.dataset}'):
                os.makedirs(f'../figures/loss/{args.dataset}')
            plt.savefig(f'../figures/loss/{args.dataset}/{args.method}-{suffix}.png')

            plt.close()


        # logger.print_statistics(run)
        # model.load_state_dict(torch.load(f'../models/{args.dataset}/' + f'{args.method}-{suffix}.pkl'))

        # cost_te = evaluate(model, test_loader, device, args)
        # if device == 0:
        #     print(f'Test Cost: {cost_te:.4f}')
        # cost_list.append(cost_te)

        dist.destroy_process_group()
    # results = logger.print_statistics()
    # cost_list = [tensor.cpu() for tensor in cost_list]
    # results = np.array(cost_list)

    # if device == 0:
    #     print(f'Final Test: {results.mean():.4f} ± {results.std():.4f}')
        # if args.save_result:
        #     save_result(args, results)
        


if __name__ == "__main__":

    ### Parse args ###
    parser = argparse.ArgumentParser(description='Training Pipeline for Spatial Temporal Prediction')
    parser_add_main_args(parser)
    # args = parser.parse_args()
    args = parser.parse_known_args()[0]
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    device = int(os.environ["LOCAL_RANK"])
    if device == 0:
        print(args)
    fix_seed(args.seed)
    
    time_start = time.time()
    train_size = 15
    tyid = np.loadtxt("../../ADCIRC_SSH/tyid_new.txt")
    tyid_str = []
    for row in tyid:
        # 将每个元素转换为整数后转换为字符串，并用0填充到指定长度
        row_str = str(int(row)).rjust(4, '0')
        tyid_str.append(row_str)

    del tyid
    

    main_training_loop(args)

    time_elapsed = time.time() - time_start
    
    if device == 0:
        print(f'\ntime elapsed: {time_elapsed:.2f} seconds')