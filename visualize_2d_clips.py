'''
For licensing see accompanying LICENSE.txt file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.

Script for visualizing horizon-length clips of 3D skeletal annotations.
Freezes the current RGB frame and animates future hand poses on top of it,
with all poses expressed in the current camera frame.
'''
import argparse
from simple_clips_dataset import SimpleClipsDataset
from utils.skeleton_tfs import RIGHT_FINGERS, RIGHT_INDEX, RIGHT_THUMB, RIGHT_RING, RIGHT_MIDDLE, RIGHT_LITTLE
from utils.skeleton_tfs import LEFT_FINGERS, LEFT_INDEX, LEFT_THUMB, LEFT_RING, LEFT_MIDDLE, LEFT_LITTLE
from utils.draw_utils import draw_line_sequence, imgs_to_mp4, map_fingers_to_colors
from utils.data_utils import convert_clip_to_current_camera_frame
from utils.skeleton_tfs import WRISTS
import numpy as np

QUERY_TFS = RIGHT_FINGERS + ['rightHand', 'rightForearm'] + LEFT_FINGERS + ['leftHand', 'leftForearm']
# QUERY_TFS = WRISTS


def main(args):
    # use clips dataset to load horizon-length sequences
    dataset = SimpleClipsDataset(args.data_dir, query_tfs=QUERY_TFS, horizon=args.horizon)

    tf2idx = {k: i for i, k in enumerate(QUERY_TFS)}

    def get_finger_pts(finger_tf_names, tfs_single_frame, right=True):
        hand_name = 'rightHand'
        if not right:
            hand_name = 'leftHand'
        
        finger_points = [tfs_single_frame[tf2idx[hand_name], :3, -1]]  # grab 3D position from SE(3) pose
        for tfname in finger_tf_names:
            finger_points.append(tfs_single_frame[tf2idx[tfname], :3, -1])

        return finger_points
    
    right_dict = {'index': RIGHT_INDEX, 'thumb': RIGHT_THUMB, 'middle': RIGHT_MIDDLE, 'ring': RIGHT_RING, 'little': RIGHT_LITTLE}
    left_dict = {'index': LEFT_INDEX, 'thumb': LEFT_THUMB, 'middle': LEFT_MIDDLE, 'ring': LEFT_RING, 'little': LEFT_LITTLE}

    def draw_hand(hand_dict, tfs_single_frame, cam_img, cam_int, right=True):
        # draw fingers
        for finger in ['little', 'ring', 'middle', 'index', 'thumb']:  # roughly stack lines so closer fingers are drawn on top
            points = get_finger_pts(hand_dict[finger], tfs_single_frame, right)
            draw_line_sequence(points, cam_img, cam_int,
                           color=map_fingers_to_colors([finger])[0].tolist())
        
        # draw forearm
        if right:
            forearm_points = [tfs_single_frame[tf2idx['rightForearm'], :3, -1]]
            forearm_points.append(tfs_single_frame[tf2idx['rightHand'], :3, -1])
        else:
            forearm_points = [tfs_single_frame[tf2idx['leftForearm'], :3, -1]]
            forearm_points.append(tfs_single_frame[tf2idx['leftHand'], :3, -1])
        draw_line_sequence(forearm_points, cam_img, cam_int,
                           color=map_fingers_to_colors(['middle'])[0].tolist())

    out_imgs = []
    num_clips = min(args.num_clips, len(dataset))
    print(f"Number of clips: {num_clips}")
    
    # Sample clip indices spaced by horizon to avoid overlapping clips
    # selected_indices = np.random.choice(len(dataset), size=num_clips, replace=False)
    # selected_indices = list(range(0, num_clips))
    selected_indices = list(range(0, num_clips * args.horizon, args.horizon))


    for clip_idx in selected_indices:
        print(f"Visualizing clip {clip_idx + 1} of {num_clips}")
        # cam_int is the third return value
        # but since it may be corrupted
        cam_int = dataset[0][2]
        tfs, cam_ext, _, imgs, _, _ = dataset[clip_idx]
        
        # tfs shape: (horizon, num_tfs, 4, 4)
        # Convert all transforms to the current camera frame (stabilized)
        tfs_in_cam = convert_clip_to_current_camera_frame(tfs, cam_ext)
        
        # Get the current (t=0) RGB image - this will be frozen unless --use_corresponding_images is set
        current_img = imgs[0].detach().cpu().numpy().transpose(1, 2, 0)  # C x H x W -> H x W x C
        
        # Animate: for each timestep in the horizon, draw hands on the image
        for t in range(args.horizon):
            if args.use_corresponding_images:
                # Use the timestep-corresponding image
                frame_img = imgs[t].detach().cpu().numpy().transpose(1, 2, 0).copy()
            else:
                # Use frozen current image
                frame_img = current_img.copy()
            
            # Draw hands at timestep t (using transforms in current camera frame)
            tfs_at_t = tfs_in_cam[t]  # shape: (num_tfs, 4, 4)
            draw_hand(right_dict, tfs_at_t, frame_img, cam_int, right=True)
            draw_hand(left_dict, tfs_at_t, frame_img, cam_int, right=False)
            
            out_imgs.append(frame_img)

    # write to video
    imgs_to_mp4(out_imgs, args.output_mp4)
    print('Done. Video saved to: {}'.format(args.output_mp4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', help='path to data directory')
    parser.add_argument('--horizon', type=int, default=16, help='number of frames per clip')
    parser.add_argument('--num_clips', type=int, default=5, help='number of clips to visualize')
    parser.add_argument('--output_mp4', help='where to save the output video', default='output_clips.mp4')
    parser.add_argument('--use_corresponding_images', action='store_true', 
                        help='use timestep-corresponding RGB image instead of frozen current image')
    args = parser.parse_args()

    try:
        main(args)
    except ValueError as exp:
        print("Error:", exp)

