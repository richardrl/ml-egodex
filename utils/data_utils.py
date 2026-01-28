'''
For licensing see accompanying LICENSE.txt file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
'''
import os
import h5py
import numpy as np
import fnmatch
import pickle
import hashlib
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


def _get_episode_length(hdf5_path):
    """Worker function to get episode length from a single HDF5 file."""
    try:
        with h5py.File(hdf5_path, "r") as root:
            return len(root['/transforms/leftHand'])
    except Exception as e:
        print(f"Error loading {hdf5_path}: {e}")
        return 0


def index_episodes(dataset_path, use_cache=True, num_workers=32):
    # Cache file path based on dataset path hash
    cache_dir = os.path.join(dataset_path, ".cache")
    path_hash = hashlib.md5(dataset_path.encode()).hexdigest()[:8]
    cache_file = os.path.join(cache_dir, f"index_{path_hash}.pkl")

    # Try loading from cache
    if use_cache and os.path.exists(cache_file):
        print(f"Loading cached index from {cache_file}")
        with open(cache_file, "rb") as f:
            cached = pickle.load(f)
            return cached["hdf5_files"], cached["episode_len"]

    # find all hdf5 files
    hdf5_files = []
    for root, dirs, files in os.walk(dataset_path):
        for filename in fnmatch.filter(files, "*.hdf5"):
            hdf5_files.append(os.path.join(root, filename))
    print(f"Found {len(hdf5_files)} hdf5 files")

    # get lengths of all hdf5 files in parallel
    all_episode_len = [0] * len(hdf5_files)

    if num_workers > 1:
        print(f"Loading episode lengths with {num_workers} workers...")
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_get_episode_length, path): i
                       for i, path in enumerate(hdf5_files)}
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc='Loading episode lengths'):
                idx = futures[future]
                all_episode_len[idx] = future.result()
    else:
        for i, path in enumerate(tqdm(hdf5_files, desc='Loading episode lengths...')):
            all_episode_len[i] = _get_episode_length(path)

    # Save to cache
    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump({"hdf5_files": hdf5_files, "episode_len": all_episode_len}, f)
        print(f"Saved index cache to {cache_file}")

    return hdf5_files, all_episode_len

def get_camera_intrinsics():
    # utility function to get camera intrinsics, if not getting it from the data. it is always the same.
    return np.array([[736.6339, 0., 960.], [0., 736.6339, 540.], [0., 0., 1.]], dtype=np.float32)

def convert_to_camera_frame(tfs, cam_ext):
    '''
    tfs: a set of transforms in the world frame, shape N x 4 x 4
    cam_ext: camera extrinsics in the world frame, shape 4 x 4
    '''
    return np.linalg.inv(cam_ext)[None] @ tfs

def convert_clip_to_current_camera_frame(tfs, cam_ext_t):
    '''
    Stabilize a horizon-length tensor of transforms in the current camera frame.
    
    For each transform in world frame at timestep t+i, left multiply by 
    world_wrt_camera at timestep t.
    
    tfs: transforms in world frame, shape (horizon, 2, 4, 4) for left/right hands
    cam_ext_t: camera extrinsics at current timestep t (camera_wrt_world), shape 4 x 4
    
    Returns: transforms in camera frame at timestep t, shape (horizon, 2, 4, 4)
    '''
    world_wrt_camera_t = np.linalg.inv(cam_ext_t)
    return world_wrt_camera_t[None] @ tfs
