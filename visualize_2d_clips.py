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
from utils.draw_utils import draw_line_sequence, draw_line, imgs_to_mp4, map_fingers_to_colors
from utils.data_utils import convert_clip_to_current_camera_frame, convert_to_camera_frame
from utils.skeleton_tfs import WRISTS, PSEUDO_TCP
import numpy as np
from PIL import Image, ImageDraw


def draw_coordinate_frame(img, intrinsics, objectFrame_wrt_cam, axis_length=0.1):
    """
    Draw RGB coordinate frame axes at the given SE(3) transform.
    Red = X-axis, Green = Y-axis, Blue = Z-axis
    
    img: RGB image (H, W, C) as numpy array
    intrinsics: 3x3 camera intrinsic matrix
    objectFrame_wrt_cam: 4x4 SE(3) transform representing object_frame_wrt_camera_frame
                         This transforms points from object frame to camera frame:
                         p_cam = objectFrame_wrt_cam @ p_obj
    axis_length: length of each axis in meters
    
    Returns: modified RGB image as numpy array
    """
    # Build homogeneous coordinates for origin and axis endpoints in object frame
    # Column 0: origin [0,0,0,1]
    # Columns 1-3: axis endpoints [axis_length, 0, 0, 1], [0, axis_length, 0, 1], [0, 0, axis_length, 1]
    objFrameVectors_wrt_objFrame = np.concatenate([np.eye(3) * axis_length, np.ones((1, 3))], axis=0)
    objFrameVectors_wrt_objFrame = np.concatenate([np.array([0, 0, 0, 1])[:, None], objFrameVectors_wrt_objFrame], axis=1)
    
    # Transform to camera frame: p_cam = objectFrame_wrt_cam @ p_obj
    objFrameVectors_wrt_cam = objectFrame_wrt_cam @ objFrameVectors_wrt_objFrame
    
    # Project to image plane: p_img = K @ p_cam (then divide by z)
    objFramePts_wrt_imageplane = intrinsics @ objFrameVectors_wrt_cam[:3, :]
    
    # Normalize by z to get pixel coordinates (u, v)
    objFramePts_wrt_imageplane = objFramePts_wrt_imageplane[:2, :] / objFramePts_wrt_imageplane[2:3, :]
    
    # Render onto image using PIL
    pil_img = Image.fromarray(img)
    img_out = pil_img.copy()
    draw = ImageDraw.Draw(img_out, "RGB")
    
    origin_img_coords = tuple(objFramePts_wrt_imageplane[:, 0])
    
    draw.line([origin_img_coords, tuple(objFramePts_wrt_imageplane[:, 1])], fill=(255, 0, 0), width=10)   # X axis - red
    draw.line([origin_img_coords, tuple(objFramePts_wrt_imageplane[:, 2])], fill=(0, 255, 0), width=10)   # Y axis - green
    draw.line([origin_img_coords, tuple(objFramePts_wrt_imageplane[:, 3])], fill=(0, 0, 255), width=10)   # Z axis - blue
    
    return np.array(img_out)

QUERY_TFS = RIGHT_FINGERS + ['rightHand', 'rightForearm'] + LEFT_FINGERS + ['leftHand', 'leftForearm']
# QUERY_TFS = WRISTS
QUERY_TFS = PSEUDO_TCP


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
    selected_indices = np.random.choice(len(dataset), size=num_clips, replace=False)
    # selected_indices = list(range(0, num_clips))
    # selected_indices = list(range(0, num_clips * args.horizon, args.horizon))


    for clip_idx in selected_indices:
        print(f"Visualizing clip {clip_idx + 1} of {num_clips}")
        # cam_int is the third return value
        # but since it may be corrupted
        cam_int = dataset[0][2]
        tfs, cam_ext, _, imgs, _, _ = dataset[clip_idx]
        # cam_ext shape: (horizon, 4, 4)
        
        # tfs shape: (horizon, num_tfs, 4, 4)
        if args.per_timestep_camera:
            # Convert each timestep's transforms to that timestep's camera frame
            # This is done per-timestep in the loop below
            tfs_in_cam = None
        else:
            # Convert all transforms to the current (t=0) camera frame (stabilized)
            tfs_in_cam = convert_clip_to_current_camera_frame(tfs, cam_ext[0])
        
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
            
            # Get transforms in camera frame for this timestep
            if args.per_timestep_camera:
                # Convert this timestep's transforms to this timestep's camera frame
                tfs_t_in_cam = convert_to_camera_frame(tfs[t], cam_ext[t])
            else:
                # Use pre-computed stabilized transforms
                tfs_t_in_cam = tfs_in_cam[t]
            
            # Draw hands at timestep t
            try:
                draw_hand(right_dict, tfs_t_in_cam, frame_img, cam_int, right=True)
                draw_hand(left_dict, tfs_t_in_cam, frame_img, cam_int, right=False)
            except Exception as e:
                print("Unable to draw hand. Did you query all the hand transforms?")
            # Draw coordinate frames for all query transforms (RGB = XYZ axes)
            if args.show_frames:
                # Rotation matrices for hand frame adjustment
                # +90 degrees about x-axis (for right hand)
                Rx_pos90 = np.array([[1, 0, 0, 0],
                                     [0, 0, -1, 0],
                                     [0, 1, 0, 0],
                                     [0, 0, 0, 1]])
                # -90 degrees about x-axis (for left hand)
                Rx_neg90 = np.array([[1, 0, 0, 0],
                                     [0, 0, 1, 0],
                                     [0, -1, 0, 0],
                                     [0, 0, 0, 1]])
                
                for i, tf_name in enumerate(QUERY_TFS):
                    tf_to_draw = tfs_t_in_cam[i].copy()
                    # Apply rotation adjustment for hand frames
                    if 'right' in tf_name.lower():
                        tf_to_draw = tf_to_draw @ Rx_pos90
                    elif 'left' in tf_name.lower():
                        tf_to_draw = tf_to_draw @ Rx_neg90
                    frame_img = draw_coordinate_frame(frame_img, cam_int, tf_to_draw)
            
            out_imgs.append(frame_img)

    # write to video
    imgs_to_mp4(out_imgs, args.output_mp4)
    print('Done. Video saved to: {}'.format(args.output_mp4))


if __name__ == "__main__":
    # sample command
#     python3 visualize_2d_clips.py --data_dir=/data/pulkitag/hamer_diffusion_policy_project/datasets/egodex/part2 --use_co
# rresponding_images --show_frames --num_clips=10 --per_timestep_camera --horizon=48
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', help='path to data directory')
    parser.add_argument('--horizon', type=int, default=16, help='number of frames per clip')
    parser.add_argument('--num_clips', type=int, default=5, help='number of clips to visualize')
    parser.add_argument('--output_mp4', help='where to save the output video', default='output_clips.mp4')
    parser.add_argument('--use_corresponding_images', action='store_true', 
                        help='use timestep-corresponding RGB image instead of frozen current image')
    parser.add_argument('--show_frames', action='store_true',
                        help='display RGB coordinate frames (XYZ axes) for all query transforms')
    parser.add_argument('--per_timestep_camera', action='store_true',
                        help='convert each timestep to its respective camera frame instead of stabilizing to current (t=0) camera frame')
    args = parser.parse_args()

    try:
        main(args)
    except ValueError as exp:
        print("Error:", exp)

