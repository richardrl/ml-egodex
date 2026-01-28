'''
For licensing see accompanying LICENSE.txt file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.

A PyTorch dataset for sampling horizon-length clips, ensuring no episode boundary crossings.
Uses torchcodec for MP4 files and h5py for HDF5 files.
'''

import h5py
import numpy as np
import torch
from utils.data_utils import index_episodes
from torchcodec.decoders import VideoDecoder
from utils.skeleton_tfs import WRISTS

# loads only the wrist transforms by default. change as desired.
DEFAULT_QUERY_TFS = WRISTS


class SimpleClipsDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path, query_tfs=DEFAULT_QUERY_TFS, horizon=1):
        # a list of transforms that the dataset will return
        self.query_tfs = query_tfs
        self.horizon = horizon

        # get episode paths and lengths
        self.dataset_path_list, self.episode_len = index_episodes(dataset_path)
        
        # Valid starting points: only indices where a full clip of length `horizon` fits
        self.valid_starts_per_episode = [max(0, ep_len - horizon + 1) for ep_len in self.episode_len]
        self.cumulative_valid = np.cumsum(self.valid_starts_per_episode)

    def __len__(self):
        return self.cumulative_valid[-1] if len(self.cumulative_valid) > 0 else 0
    
    def _locate_transition(self, index):
        # find a particular data point within an episode
        assert index < self.cumulative_valid[-1]
        episode_index = np.argmax(self.cumulative_valid > index)  # argmax returns first True index
        start_ts = index - (self.cumulative_valid[episode_index] - self.valid_starts_per_episode[episode_index])
        return episode_index, start_ts
    
    def __getitem__(self, index):
        episode_id, frame_id = self._locate_transition(index)
        hdf5_file = self.dataset_path_list[episode_id]
        mp4_file = hdf5_file[:-5] + '.mp4'

        # grab info from HDF5
        with h5py.File(hdf5_file, "r") as root:
            tfdtype = root['/transforms/camera'][0].dtype 

            # get SE(3) transforms for the full clip
            # shape: (horizon, num_query_tfs, 4, 4)
            tfs = np.zeros([self.horizon, len(self.query_tfs), 4, 4], dtype=tfdtype)
            for i, tf_name in enumerate(self.query_tfs):
                tfs[:, i] = root['/transforms/' + tf_name][frame_id:frame_id + self.horizon]

            # camera extrinsics for the full clip
            # shape: (horizon, 4, 4)
            cam_ext = root['/transforms/camera'][frame_id:frame_id + self.horizon]
            cam_int = root['/camera/intrinsic'][:]
            
            # natural language description of task
            llm_type = root.attrs.get('llm_type', None)
            if llm_type == 'reversible' and 'which_llm_description' in root.attrs:
                direction = root.attrs['which_llm_description']
                lang_instruct = root.attrs['llm_description' if direction == '1' else 'llm_description2']
            elif 'llm_description' in root.attrs:
                lang_instruct = root.attrs['llm_description']
            else:
                lang_instruct = "" 

            # add joint prediction confidences for the full clip, if present
            confs = None
            if 'confidences' in root.keys():
                confs = np.zeros([self.horizon, len(self.query_tfs)], dtype=tfdtype)
                for i, tf_name in enumerate(self.query_tfs):
                    confs[:, i] = root['/confidences/' + tf_name][frame_id:frame_id + self.horizon]

        # grab image frames for the full clip
        decoder = VideoDecoder(mp4_file, device='cpu')
        imgs = torch.stack([decoder[frame_id + t] for t in range(self.horizon)])

        return tfs, cam_ext, cam_int, imgs, lang_instruct, confs

