import argparse
import os
import random
import time
import numpy as np
import torch
# import torch.utils.data as Data
from torch_geometric.data import Data, Batch
from torch.utils.data import TensorDataset
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader
from main.pygt_loader import DataLoader as PyGTDataLoader
from torch_geometric.nn import knn_graph
from torch_geometric_temporal.dataset import WindmillOutputMediumDatasetLoader

from main.adcirc_ssh import AdcircSSHDatasetLoader
from torch_geometric_temporal.signal import temporal_signal_split

from torch.cuda.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from main.logger import Logger, save_result
from main.parse import parse_method, parser_add_main_args
from main.eval import evaluate

torch.cuda.memory_summary(device=None, abbreviated=False)

### DDP ###
def get_ddp_generator(seed=3405):
    local_rank = int(os.environ["LOCAL_RANK"])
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
        loader = AdcircSSHDatasetLoader(ids='1006')
        dataset = loader.get_dataset(batch_size=args.batch_size, 
                                     num_timesteps_in=args.num_timesteps_in, 
                                     num_timesteps_out=args.num_timesteps_out)


    g = get_ddp_generator()  ###
    train_dataset, val_test_dataset = temporal_signal_split(dataset, train_ratio=args.train_ratio)
    val_dataset, test_dataset = temporal_signal_split(val_test_dataset, train_ratio=args.val_ratio/(1-args.train_ratio))
    
    return train_dataset, val_dataset, test_dataset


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
    
    # for param in model.parameters():
    #     if param.requires_grad:
    #         param.retain_grad()

    cost_val_list = []
    cost_tr_list = []
    for epoch in range(args.epochs):

        # train_sampler.set_epoch(epoch)
        cost_tr = train(model, train_loader, optimizer, device, args, scaler)

        if device == 0:
            cost_val = evaluate(model, val_loader, device, args)
            # result = [cost_tr, cost_val, cost_te]
            # logger.add_result(run, result)

            if cost_val < best_val_cost:
                best_val_cost = cost_val
                # if args.save_model:
                
                if not os.path.exists(f'models/{args.dataset}'):
                    os.makedirs(f'models/{args.dataset}')
                torch.save(model.state_dict(), f'models/{args.dataset}/' + f'{args.method}-{suffix}.pkl')
            else:
                no_improve_epoch += 1
                if no_improve_epoch >= args.early_stopping:
                    break
                       
            if epoch % args.display_step == 0:
                print(f'Epoch: {epoch:02d}, '
                    f'Train Cost: {cost_tr:.4f}, '
                    f'Valid Cost: {cost_val:.4f}')
                
        # scheduler.step(cost_val)


        cost_val_list.append(cost_val)
        cost_tr_list.append(cost_tr)

    return cost_tr_list, cost_val_list

def train(model, train_loader, optimizer, device, args, scaler):

    model.train()

    cost_tr = 0
    if device == 0:
        batch_size = train_loader.batch_size
        print(f"Batch size: {batch_size}")

    for time, snapshot in enumerate(train_loader):
        snapshot = snapshot.to(device)
     
        # if args.special_treat.lower() == 'knn':
        #     snapshot.edge_index = knn_graph(snapshot.x, k=2, loop=True, cosine=True).to(device)
        #     snapshot.edge_attr = torch.ones(snapshot.edge_index.shape[1]).to(device)

        # elif args.special_treat.lower() == 'dense':
        #     n = snapshot.x.shape[0]
        #     row = torch.arange(0, n).unsqueeze(1).repeat(1, n)
        #     col = torch.arange(0, n).unsqueeze(0).repeat(n, 1)
        #     snapshot.edge_index = torch.stack([row.reshape(-1), col.reshape(-1)], dim=0).to(device)
        #     snapshot.edge_attr = torch.ones(snapshot.edge_index.shape[1]).to(device)

        # optimizer.zero_grad()

        with torch.cuda.amp.autocast():   
            y_hat = model(snapshot.x, snapshot.edge_index, snapshot.edge_attr)
            print(f"y_hat: {y_hat.shape}")
            print(f"snapshot.y: {snapshot.y.shape}")
            cost = torch.mean((y_hat - snapshot.y) ** 2)
        
        cost_tr += cost
        # time += 1

    cost_tr = cost_tr / (time + 1)
    # scaler.scale(cost_tr).backward(retain_graph=True)
    scaler.scale(cost_tr).backward()
    # optimizer.step()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()

    # cost_tr = cost_tr / (time + 1)
    return cost_tr


def main_training_loop(args):

    if args.special_treat != 'None':
        args.method += '_' + args.special_treat

    # print(f'Method: {args.method}, Suffix: {suffix}')
    logger = Logger(args.runs, args)

    cost_list = []

    for run in range(args.runs):
        
        model, suffix, optimizer, scaler, device = initialize_model_and_optimizer(args)
        train_loader, val_loader, test_loader = data_loader(args, device)
        # train_dataset, val_dataset, test_dataset = data_loader(args, device)
        cost_tr_list, cost_val_list = train_and_evaluate(model, suffix, train_loader, val_loader, args, device, optimizer, scaler)

        logger.print_statistics(run)
        model.load_state_dict(torch.load(f'models/{args.dataset}/' + f'{args.method}-{suffix}.pkl'))

        cost_te = evaluate(model, test_loader, device, args)
        if device == 0:
            print(f'Test Cost: {cost_te:.4f}')
        cost_list.append(cost_te)

    results = logger.print_statistics()

    results = np.array(cost_list)
    if device == 0:
        print(f'Final Test: {results.mean():.4f} ± {results.std():.4f}')

    # save results
    if device == 0:
        if args.save_result:
            save_result(args, results)
    
    dist.destroy_process_group()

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
    main_training_loop(args)

    time_elapsed = time.time() - time_start
    
    if device == 0:
        print(f'\ntime elapsed: {time_elapsed:.2f} seconds')