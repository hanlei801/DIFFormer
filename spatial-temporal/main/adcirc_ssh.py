import os
import json
import zipfile
import numpy as np
import torch
import scipy.io as io
from torch_geometric.utils import dense_to_sparse
from six.moves import urllib
from my_static_graph_temporal_signal import StaticGraphTemporalSignal
from my_static_graph_temporal_signal_batch import StaticGraphTemporalSignalBatch
from pygt_loader import DataLoader

class AdcircSSHDatasetLoader(object):
    """ADCIRC SSH dataset loader.
    Args types:
        * **raw_data_dir** *(str)* - The directory where the raw data is stored.
        * **ids** *(str)* - The id of the dataset to be loaded.

    """ 

    def __init__(self, raw_data_dir=os.path.join(os.path.dirname(os.getcwd()), "ADCIRC_SSH"), ids: str = '1006'):
        super(AdcircSSHDatasetLoader, self).__init__()
        self.data_path = raw_data_dir
        self.ids = ids
        self._read_web_data()

    def _read_web_data(self):

        self.data_file = os.path.join(self.data_path, f"{self.ids}.mat")

        self._ssh = io.loadmat(self.data_file)['ssh'].astype("float32")
        

    def _get_edges(self):

        # self._edges = np.array(self._dataset["edges"]).T
        self.edge_file = os.path.join(self.data_path, "edges_nodir2.mat")
        self._edges = io.loadmat(self.edge_file)['edges'].astype("float32").T - 1
        self._sortIndices = io.loadmat(self.edge_file)['sortedIndices'].T - 1
        # print(self._sortIndices.shape)


    def _get_edge_weights(self):
        self._edge_weights = np.ones(self._edges.shape[1])

    def _get_targets_and_features(self):

        stacked_target = self._ssh.T
        # print(stacked_target.shape)

        stacked_target = stacked_target[:,self._sortIndices]
        
        # print(stacked_target.shape)

        standardized_target = (stacked_target - np.mean(stacked_target, axis=0)) / (
            np.std(stacked_target, axis=0)
        )
        self.features = [
            standardized_target[i : i + self.num_timesteps_in, :].T
            for i in range(standardized_target.shape[0] - self.num_timesteps_in - self.num_timesteps_out + 1)
        ]

        if self.num_timesteps_out == 1:

            self.targets = [
                standardized_target[i + self.num_timesteps_in, :].T
                for i in range(standardized_target.shape[0] - self.num_timesteps_in - self.num_timesteps_out + 1)  
        ]

        else:
            self.targets = [
                standardized_target[i + self.num_timesteps_in : i + self.num_timesteps_in + self.num_timesteps_out, :].T
                for i in range(standardized_target.shape[0] - self.num_timesteps_in - self.num_timesteps_out + 1)  
        ]

    def get_dataset(self, batch_size: int = 32, num_timesteps_in: int = 12, num_timesteps_out: int = 12) -> StaticGraphTemporalSignalBatch:
        """Returning the Adcirc Output data iterator.

        Args types:
            * **num_timesteps_in** *(int)* - The number of input time steps.
            * **num_timesteps_out** *(int)* - The number of output time steps.
        Return types:
            * **dataset** *(StaticGraphTemporalSignal)* - The Adcirc Output dataset.
        """
        self.num_timesteps_in = num_timesteps_in
        self.num_timesteps_out = num_timesteps_out
        self.batch_size = batch_size
        self._get_edges()
        self._get_edge_weights()
        self._get_targets_and_features()
        # print(self._edges.shape)
        # # print(self._edge_weights)
        # print(len(self.features))
        # print(len(self.targets))
        # print(self.features[0].shape)
        # print(self.targets[0].shape)
        # dataset = DataLoader(self._edges, self._edge_weights, self.features, self.targets, self.batch_size)
        dataset = StaticGraphTemporalSignalBatch(
            self._edges, self._edge_weights, self.features, self.targets, 
            self.batch_size
        )

        # print(dir(dataset))

        return dataset
    
