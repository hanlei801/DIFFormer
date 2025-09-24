import torch
import numpy as np
from typing import List, Union
from torch_geometric.data import Data, Batch


Edge_Index = Union[np.ndarray, None]
Edge_Weight = Union[np.ndarray, None]
Node_Features = List[Union[np.ndarray, None]]
Targets = List[Union[np.ndarray, None]]
Additional_Features = List[np.ndarray]


class StaticGraphTemporalSignal(object):
    
    def __init__(
        self,
        edge_index: Edge_Index,
        edge_weight: Edge_Weight,
        features: Node_Features,
        targets: Targets,
        **kwargs: Additional_Features
        
        ):
        """
        新增 batch_size 参数。
        """
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.features = features
        self.targets = targets
        self.additional_feature_keys = []
        for key, value in kwargs.items():
            setattr(self, key, value)
            self.additional_feature_keys.append(key)

        self._check_temporal_consistency()
        self._set_snapshot_count()
        self.__len__()

    def _check_temporal_consistency(self):
        assert len(self.features) == len(
            self.targets
        ), "Temporal dimension inconsistency."
        for key in self.additional_feature_keys:
            assert len(self.targets) == len(
                getattr(self, key)
            ), "Temporal dimension inconsistency."

    def _set_snapshot_count(self):
        self.snapshot_count = len(self.features)
    
    def __len__(self):
        return self.snapshot_count

    def _get_edge_index(self):
        if self.edge_index is None:
            return self.edge_index
        else:
            return torch.LongTensor(self.edge_index)

    def _get_edge_weight(self):
        if self.edge_weight is None:
            return self.edge_weight
        else:
            return torch.FloatTensor(self.edge_weight)

    def _get_features(self, time_index: int):
        if self.features[time_index] is None:
            return self.features[time_index]
        else:
            return torch.FloatTensor(self.features[time_index])

    def _get_target(self, time_index: int):
        if self.targets[time_index] is None:
            return self.targets[time_index]
        else:
            if self.targets[time_index].dtype.kind == "i":
                return torch.LongTensor(self.targets[time_index])
            elif self.targets[time_index].dtype.kind == "f":
                return torch.FloatTensor(self.targets[time_index])

    def _get_additional_feature(self, time_index: int, feature_key: str):
        feature = getattr(self, feature_key)[time_index]
        if feature.dtype.kind == "i":
            return torch.LongTensor(feature)
        elif feature.dtype.kind == "f":
            return torch.FloatTensor(feature)

    def _get_additional_features(self, time_index: int):
        additional_features = {
            key: self._get_additional_feature(time_index, key)
            for key in self.additional_feature_keys
        }
        return additional_features


    def __getitem__(self, time_index: Union[int, slice]):
        """
        支持单时间点、时间切片和批处理。
        """
        # print(f"Accessing time_index: {time_index}")

        if isinstance(time_index, slice):  # 时间切片
            sliced_features = self.features[time_index]
            sliced_targets = self.targets[time_index]
            additional_features = {
                key: getattr(self, key)[time_index] for key in self.additional_feature_keys
            }
            snapshot = StaticGraphTemporalSignal(
                edge_index=self.edge_index,
                edge_weight=self.edge_weight,
                features=sliced_features,
                targets=sliced_targets,
                **additional_features
            )
            # return snapshot
        
        elif isinstance(time_index, int):  # 单个时间点
            # 获取单个时间点的数据
            x = self._get_features(time_index)
            edge_index = self._get_edge_index()
            edge_weight = self._get_edge_weight()
            y = self._get_target(time_index)
            additional_features = self._get_additional_features(time_index)

            # 返回单个时间点的数据封装为 Data 实例
            snapshot = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_weight,
                y=y,
                **additional_features
            )
            # return snapshot
                
        else:
            raise ValueError("Invalid time_index type. Must be int or slice.")
        
        return snapshot
    

    def __iter__(self):
        self.t = 0
        return self

    def __next__(self):
        if self.t >= len(self.features):
            raise StopIteration
        data = self[self.t]
        self.t += 1
        return data

    
import os
import numpy as np
import scipy.io as io
from torch_geometric.loader import DataLoader
from torch_geometric_temporal.signal import temporal_signal_split

class AdcircSSHDatasetLoader(object):
    def __init__(self, local_rank, raw_data_dir=os.path.join(os.path.dirname(os.path.dirname(os.getcwd())), "ADCIRC_SSH"), \
                 ids: list = ['1006'], dataset_name: str = 'train'):
        self.data_path = raw_data_dir
        self.ids = ids
        self.dataset_name = dataset_name
        self.local_rank = local_rank
        self._read_web_data()

    def _read_web_data(self):
        self._sshs = []
        for id in self.ids:
            self.data_file = os.path.join(self.data_path, f"{id}.mat")
            self._ssh = io.loadmat(self.data_file)['ssh'].astype("float32")
            self._sshs.append(self._ssh)

    def _get_edges(self):
        self.edge_file = os.path.join(self.data_path, "edges_nodir.mat")
        self._edges = io.loadmat(self.edge_file)['edges'].astype("float32").T - 1

    def _get_edge_weights(self):
        self._edge_weights = np.ones(self._edges.shape[1])

    def _get_targets_and_features(self):

        if self.dataset_name == 'train':

            mean_ssh = []
            std_ssh = []
            for i in range(len(self._sshs)):
                self._sshs[i] = self._sshs[i]
                mean_ssh.append(np.mean(self._sshs[i], ))
                std_ssh.append(np.std(self._sshs[i], ))
            mean_sshs = np.mean(np.array(mean_ssh), )
            std_sshs = np.mean(np.array(std_ssh), )
            print("mean_sshs:", mean_sshs)
            print("std_sshs:", std_sshs)
            np.savetxt(os.path.join(os.path.dirname(os.getcwd()), "main/mean_std.dat"), [mean_sshs, std_sshs])
        else:
            mean_std = np.loadtxt(os.path.join(os.path.dirname(os.getcwd()), "main/mean_std.dat"))
            mean_sshs = mean_std[0]
            std_sshs = mean_std[1]
            print("mean_sshs:", mean_sshs)
            print("std_sshs:", std_sshs)
    
        self.features = []
        self.targets = []
        for j in range(len(self._sshs)):
            stacked_target = self._sshs[j].T
            print(stacked_target.max(), stacked_target.min())
            # print(stacked_target.shape)
            # 标准化
            standardized_target = (stacked_target - mean_sshs) / std_sshs
            print(standardized_target.max(), standardized_target.min())
            # print(standardized_target.shape)
            feature = [
                standardized_target[i: i + self.num_timesteps_in, :].T
                for i in range(standardized_target.shape[0] - self.num_timesteps_in - self.num_timesteps_out + 1)
            ]
            target = [
                standardized_target[i + self.num_timesteps_in: i + self.num_timesteps_in + self.num_timesteps_out, :].T
                for i in range(standardized_target.shape[0] - self.num_timesteps_in - self.num_timesteps_out + 1)
            ]
            self.features.extend(feature)
            self.targets.extend(target)
        # print("features:", len(self.features))
        # print("targets:", len(self.targets))
        self.features = np.array(self.features)
        self.targets = np.array(self.targets)
        print("features:", self.features.shape)
        print("targets:", self.targets.shape)
        

    def split_dataset(self, dataset, train_ratio=0.7, val_ratio=0.2):
        """划分数据集为训练集、验证集和测试集。
        Args:
            dataset: 完整的 StaticGraphTemporalSignalBatch 数据集。
            train_ratio: 训练集比例。
            val_ratio: 验证集比例。
        Returns:
            train_dataset: 训练数据集。
            val_dataset: 验证数据集。
            test_dataset: 测试数据集。
        """
        assert train_ratio + val_ratio <= 1, "训练集和验证集比例之和不能大于 1"

        # 第一步：划分训练集和剩余部分
        if self.dataset_name == 'train':
            train_dataset, val_dataset = temporal_signal_split(dataset, train_ratio=train_ratio)

            return train_dataset, val_dataset, None

        else:
            test_dataset = dataset
            return None, None, test_dataset
        # # 第二步：从剩余部分划分验证集和测试集
        # val_ratio_adjusted = val_ratio / (1 - train_ratio)
        # val_dataset, test_dataset = temporal_signal_split(val_test_dataset, train_ratio=val_ratio_adjusted)

        # return train_dataset, val_dataset, test_dataset

    def get_dataset(self, batch_size: int = 32, num_timesteps_in: int = 12, num_timesteps_out: int = 12,
                train_ratio: float = 0.7, val_ratio: float = 0.2, seed: int = 3405):
        """
        获取划分后的训练、验证和测试数据集对应的 DataLoader。
        
        Args:
            batch_size: 批次大小。
            num_timesteps_in: 输入时间步的数量。
            num_timesteps_out: 输出时间步的数量。
            train_ratio: 训练集比例。
            val_ratio: 验证集比例。
            seed: 随机数种子，用于分布式生成器。
        Returns:
            train_loader: 训练集 DataLoader。
            val_loader: 验证集 DataLoader。
            test_loader: 测试集 DataLoader。
        """
        self.num_timesteps_in = num_timesteps_in
        self.num_timesteps_out = num_timesteps_out
        self.batch_size = batch_size

        # 生成数据集
        self._get_edges()
        self._get_edge_weights()
        self._get_targets_and_features()

        # 创建 StaticGraphTemporalSignalBatch 数据集
        dataset = StaticGraphTemporalSignal(
            self._edges, self._edge_weights, self.features, self.targets, 
            # self.batch_size
        )
        # print(dataset[0])  # 输出第一个时间点的数据

        # 划分数据集
        train_dataset, val_dataset, test_dataset = self.split_dataset(
            dataset, train_ratio=train_ratio, val_ratio=val_ratio
        )
        if self.dataset_name == 'train':
            # print(f"训练集样本数：{len(train_dataset)}")
            # print(f"验证集样本数：{len(val_dataset)}")
            # 分布式生成器
            # generator = self.get_ddp_generator(seed)

            # 包装为 DataLoader
            # train_sampler = torch.utils.data.SequentialSampler(train_dataset)
            # val_sampler = torch.utils.data.SequentialSampler(val_dataset)

             # 包装为 DataLoader
            # train_loader = DataLoader(
                # train_dataset, 
                # batch_size=self.batch_size,  # 每次加载 4 个时间点的数据
                # shuffle=False,
                # sampler=train_sampler,
                # num_workers=4,  # 多线程加载数据
                # generator=generator,
                # collate_fn=Batch.from_data_list  # 自动将多个 Data 实例封装为 Batch
            # )
            
            # val_loader = DataLoader(
            #     val_dataset,
                # batch_size=self.batch_size,  # 每次加载 4 个时间点的数据
                # shuffle=False,
                # sampler=val_sampler,
                # num_workers=4,  # 多线程加载数据
                # generator=generator,
                # collate_fn=Batch.from_data_list
            # )
            
            return train_dataset, val_dataset
        else:
            print(f"测试集样本数：{len(test_dataset)}")
            # 分布式生成器
            # test_sampler = torch.utils.data.SequentialSampler(test_dataset)
            # test_loader = DataLoader(
            #     test_dataset,
            #     batch_size=self.batch_size,  # 每次加载 4 个时间点的数据
            #     shuffle=False,
            #     sampler=test_sampler,
            #     num_workers=4,  # 多线程加载数据
            #     # generator=generator,
            #     collate_fn=Batch.from_data_list
            # )
            return test_dataset

        # return train_loader, val_loader, test_loader

    def get_ddp_generator(self, seed=3405):
        """
        获取分布式训练的随机数生成器。
        Args:
            seed: 随机数种子。
        Returns:
            generator: 配置了种子的随机生成器。
        """
        # local_rank = int(os.environ.get("LOCAL_RANK", 0))
        g = torch.Generator()
        g.manual_seed(seed + self.local_rank)
        return g




