'''
Simple script to load the EgoDex dataset from the extracted parts.
'''

import os
from simple_dataset import SimpleDataset
from torch.utils.data import DataLoader
from utils.skeleton_tfs import WRISTS

DATASET_ROOT = "/data/pulkitag/hamer_diffusion_policy_project/datasets/egodex"

def main():
    # Load from all parts
    # parts = ["part1", "part2", "part3", "part4", "part5"]
    parts = ["part2", "part3", "part4", "part5"]

    for part in parts:
        part_path = os.path.join(DATASET_ROOT, part)
        if not os.path.exists(part_path):
            print(f"Skipping {part} (not found)")
            continue

        print(f"\n=== Loading {part} ===")
        dataset = SimpleDataset(part_path, query_tfs=WRISTS)
        print(f"Total frames: {len(dataset)}")

        import pdb; pdb.set_trace()
        dataset[0]
        # Test loading a single sample
        if len(dataset) > 0:
            tfs, cam_ext, cam_int, img, lang_instruct, confs = dataset[0]
            print(f"Transforms shape: {tfs.shape}")
            print(f"Camera extrinsics shape: {cam_ext.shape}")
            print(f"Camera intrinsics shape: {cam_int.shape}")
            print(f"Image shape: {img.shape}")
            print(f"Language instruction: {lang_instruct}")

if __name__ == "__main__":
    main()
