import argparse
import os
import random
import time
import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader
from torch_geometric.nn import knn_graph
from new_dataloder import AdcircSSHDatasetLoader
import torch.distributed as dist
from parse import parse_method, parser_add_main_args
import scipy.io as io
torch.cuda.memory_summary(device=None, abbreviated=False)

# NOTE: for consistent data splits, see data_utils.rand_train_test_idx
def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

### Training loop ###


def data_loader(args, ids):

    if args.dataset.lower() == 'adcirc_ssh':

        loader = AdcircSSHDatasetLoader(local_rank=device, dataset_name='test', ids=[ids])
        test_datasets = loader.get_dataset(
                                    # batch_size=args.batch_size,
                                    num_timesteps_in=args.num_timesteps_in,
                                    num_timesteps_out=args.num_timesteps_out,
                                    # train_ratio=args.train_ratio,
                                    # val_ratio=args.val_ratio,
                                )
        # test_sampler = torch.utils.data.SequentialSampler(test_datasets)
        test_loader = DataLoader(
            test_datasets,
            # batch_size=args.batch_size,  # 每次加载 4 个时间点的数据
            shuffle=False,
            # sampler=test_sampler,
            num_workers=4,  # 多线程加载数据
            # generator=generator,
            # collate_fn=Batch.from_data_list
        )
    
    return test_loader


def initialize_model_and_optimizer(args):

    
    # 设置单进程模式
    torch.distributed.init_process_group(backend='gloo', 
                            init_method='tcp://localhost:12345',
                            rank=0, world_size=1) 

    model, suffix = parse_method(args, device)
    model_file = f'../models/{args.dataset}/{args.method}-{suffix}.pkl'

    checkpoint = torch.load(model_file, map_location=device)

    # 检查分布式前缀
    if isinstance(checkpoint, dict) and 'module.' in list(checkpoint.keys())[0]:
        checkpoint = {k[len('module.'):]: v for k, v in checkpoint.items()}  # 移除前缀

    # 加载权重
    model.load_state_dict(checkpoint, strict=False)

    # model = checkpoint.module if isinstance(checkpoint, torch.nn.parallel.DistributedDataParallel) else checkpoint

    # model.load_state_dict(torch.load(model_file, map_location=device))

    print('MODEL:', model)
    
    return model, suffix


def test(model, test_loader, args):
    model.eval()
    cost_te = 0
    time = 0
    y_predictions = []
    y_tests = []

    # for time, snapshot in enumerate(dataset):
    for snapshot in test_loader:
        snapshot = snapshot.to(device)
        
        if args.special_treat.lower() == 'knn':
            snapshot.edge_index = knn_graph(snapshot.x, k=5, loop=True, cosine=True).to(device)
            snapshot.edge_attr = torch.ones(snapshot.edge_index.shape[1]).to(device)
        elif args.special_treat.lower() == 'dense':
            n = snapshot.x.shape[0]
            row = torch.arange(0, n).unsqueeze(1).repeat(1, n)
            col = torch.arange(0, n).unsqueeze(0).repeat(n, 1)
            snapshot.edge_index = torch.stack([row.reshape(-1), col.reshape(-1)], dim=0).to(device)
            snapshot.edge_attr = torch.ones(snapshot.edge_index.shape[1]).to(device)

        y_pred = model(snapshot.x, snapshot.edge_index, snapshot.edge_attr)
        y_test = snapshot.y

        preds = y_pred.cpu().detach().numpy()  # 将输出移回CPU
        tests = y_test.cpu().detach().numpy()  # 将标签移回CPU

        y_predictions.extend(preds)
        y_tests.extend(tests)

        torch.cuda.empty_cache()
    
    y_predictions = np.array(y_predictions)
    y_tests = np.array(y_tests)
        
    return y_predictions, y_tests


def save_predictions(args, suffix, y_predictions, y_tests, ids):

    mean_std = np.loadtxt("../main/mean_std.dat")
    print(mean_std.shape)
    mean = mean_std[0]
    std = mean_std[1]
    print('mean_sshs:', mean)
    print('std_sshs:', std)

    y_predictions = y_predictions * std + mean
    y_tests = y_tests * std + mean

    if not os.path.exists(f'../predictions/{args.dataset}'):
        os.makedirs(f'../predictions/{args.dataset}')

    filename = f'../predictions/{args.dataset}/{args.method}-{suffix}-{ids}.mat'

    print(f'Saving predictions to {filename}')
    
    io.savemat(filename, {'y_predictions': y_predictions, 'y_tests': y_tests})
    # np.save(filename, np.vstack([y_predictions, y_tests]))


def main_testing_loop(args, ids):

    test_loader = data_loader(args, ids)

    model, suffix = initialize_model_and_optimizer(args)

    y_predictions, y_tests = test(model, test_loader, args)

    save_predictions(args, suffix, y_predictions, y_tests, ids)

        
    dist.destroy_process_group()
   
        


if __name__ == "__main__":

    ### Parse args ###
    parser = argparse.ArgumentParser(description='Training Pipeline for Spatial Temporal Prediction')
    parser_add_main_args(parser)
    # args = parser.parse_args()
    args = parser.parse_known_args()[0]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # if device == 0:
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

    tyid_test = tyid_str[train_size:]
    for ids in tyid_test:
        print(f"ids: {ids}")
        main_testing_loop(args, ids)

    time_elapsed = time.time() - time_start
    
    # if device == 0:
    print(f'\ntime elapsed: {time_elapsed:.2f} seconds')