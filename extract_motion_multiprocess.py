import os
import torch
import numpy as np
import cv2
import sys
import argparse
import multiprocessing as mp
from multiprocessing import Pool
import time
from pathlib import Path

sys.path.append('/home/ubuntu/sahithi/LivePortraitTrain')
from src.utils.crop import crop_image_by_bbox
from src.config.crop_config import CropConfig
from src.utils.cropper import Cropper
import tyro
from src.config.argument_config import ArgumentConfig
from src.modules.motion_extractor import MotionExtractor
from src.utils.camera import headpose_pred_to_degree

def prepare_videos_static(imgs, device):
    if isinstance(imgs, list):
        _imgs = np.array(imgs)[..., np.newaxis]
    elif isinstance(imgs, np.ndarray):
        _imgs = imgs
    else:
        raise ValueError(f'imgs type error: {type(imgs)}')
    y = _imgs.astype(np.float32) / 255.
    y = np.clip(y, 0, 1)
    y = torch.from_numpy(y).permute(0, 4, 3, 1, 2)
    y = y.to(device)
    return y

def get_kp_info_static(x, motion_extractor):
    with torch.no_grad():
        x = x.to(next(motion_extractor.parameters()).device)
        kp_info = motion_extractor(x)
        
        # (flag_refine_info=True)
        bs = kp_info['kp'].shape[0]
        kp_info['pitch'] = headpose_pred_to_degree(kp_info['pitch'])[:, None]  # Bx1
        kp_info['yaw'] = headpose_pred_to_degree(kp_info['yaw'])[:, None]  # Bx1
        kp_info['roll'] = headpose_pred_to_degree(kp_info['roll'])[:, None]  # Bx1
        kp_info['kp'] = kp_info['kp'].reshape(bs, -1, 3)  # BxNx3
        kp_info['exp'] = kp_info['exp'].reshape(bs, -1, 3)  # BxNx3
        
        for k, v in kp_info.items():
            if isinstance(v, torch.Tensor):
                kp_info[k] = v.float()
        return kp_info

def extend_bbox_custom(bbox_lst, extend_left_right=0.1, extend_bottom=0.2):
    extended_bboxes = []
    for bbox in bbox_lst:
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        left_right_extend = width * extend_left_right
        bottom_extend = height * extend_bottom
        new_x1 = x1 - left_right_extend
        new_x2 = x2 + left_right_extend
        new_y1 = y1
        new_y2 = y2 + bottom_extend
        extended_bbox = [new_x1, new_y1, new_x2, new_y2]
        extended_bboxes.append(extended_bbox)
    return extended_bboxes

def process_single_video(video_path, bbox_dir, output_dir, motion_extractor, device):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    motion_output_path = os.path.join(output_dir, f"{video_name}_motion_data.npy")
    
    if os.path.exists(motion_output_path):
        # print(f"Skipping {video_name} - motion data already exists")
        return True
    
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"✗ Could not open video: {video_name}")
            return False
        
        bbox_file_path = os.path.join(bbox_dir, f"{video_name}_face_bbox.npy")
        if not os.path.exists(bbox_file_path):
            print(f"✗ No bbox file for: {video_name}")
            cap.release()
            return False
            
        bbox_data = np.load(bbox_file_path, allow_pickle=True).item()
        avg_bbox = bbox_data['global_bbox']
        
        # Skip if bbox is None
        if avg_bbox is None:
            print(f"✗ No bbox data for: {video_name}")
            cap.release()
            return False
            
        extended_avg_bbox = extend_bbox_custom([avg_bbox], extend_left_right=0.1, extend_bottom=0.2)[0]
        
        x1, y1, x2, y2 = extended_avg_bbox
        width = x2 - x1
        height = y2 - y1
        if abs(width - height) > 2:
            print(f"✗ Bbox not square for {video_name}: width={width}, height={height}")
            cap.release()
            return False
        
        motion_data = {
            'pitch': [],
            'yaw': [],
            'roll': [],
            't': [],
            'scale': [],
            'exp': [],
            'kp': []
        }
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        i = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cropped_frame = crop_image_by_bbox(frame_rgb, extended_avg_bbox, dsize=256)['img_crop']
            
            h, w = cropped_frame.shape[:2]
            if h != 256 or w != 256:
                x = cv2.resize(cropped_frame, (256, 256))
            else:
                x = cropped_frame.copy()
            
            x = x[np.newaxis].astype(np.float32) / 255.
            x = np.clip(x, 0, 1)
            img_tensor = torch.from_numpy(x).permute(0, 3, 1, 2)
            img_tensor = img_tensor.to(device)
            
            x_i_info = get_kp_info_static(img_tensor, motion_extractor)
            
            for key in motion_data.keys():
                motion_data[key].append(x_i_info[key].squeeze(0).detach().cpu().numpy())
            
            del img_tensor, x_i_info
            i += 1
            if torch.cuda.is_available() and (i % 50 == 0):
                torch.cuda.empty_cache()
        
        cap.release()
        
        for key in motion_data.keys():
            motion_data[key] = np.array(motion_data[key])
        
        np.save(motion_output_path, motion_data)
        print(f"✓ Successfully processed: {video_name}")
        return True
        
    except Exception as e:
        print(f"✗ Error processing {video_name}: {e}")
        return False

def worker_process(args):
    video_path, bbox_dir, output_dir, pretrained_ckpt_path, gpu_id = args
    
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    
    # Initialize motion extractor
    motion_extractor_params = {'num_kp': 21}
    motion_extractor = MotionExtractor(**motion_extractor_params).to(device)
    motion_extractor.load_state_dict(torch.load(pretrained_ckpt_path, map_location=lambda storage, loc: storage))
    motion_extractor.eval()
    
    return process_single_video(video_path, bbox_dir, output_dir, motion_extractor, device)

def find_video_files(root_dir: Path, extensions: tuple = ('.mp4', '.mov', '.MOV', '.MP4')):
    """Recursively find all video files in subdirectories"""
    video_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(extensions):
                video_files.append(Path(root) / file)
    return sorted(video_files)

def main():
    parser = argparse.ArgumentParser(description="Motion Extraction with Multiprocessing")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory containing videos")
    parser.add_argument("--bbox_dir", type=str, required=True, help="Directory containing bbox files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for motion data")
    parser.add_argument("--num_processes", type=int, default=4, help="Number of processes to use")
    parser.add_argument("--pretrained_ckpt", type=str, 
                       default="/home/ubuntu/sahithi/LivePortraitTrain/pretrained_weights/liveportrait/base_models/motion_extractor.pth",
                       help="Path to pretrained motion extractor checkpoint")
    args = parser.parse_args()
    
    video_dir = Path(args.video_dir)
    bbox_dir = Path(args.bbox_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all video files
    video_files = find_video_files(video_dir)
    print(f"Found {len(video_files)} video files")
    
    # Filter to videos with bbox files that haven't been processed yet
    remaining_videos = []
    for video_path in video_files:
        video_name = video_path.stem
        bbox_file_path = bbox_dir / f"{video_name}_face_bbox.npy"
        motion_output_path = output_dir / f"{video_name}_motion_data.npy"
        
        if bbox_file_path.exists() and not motion_output_path.exists():
            remaining_videos.append(video_path)
        elif motion_output_path.exists():
            print(f"Skipping {video_name} - already processed")
    
    print(f"Remaining videos to process: {len(remaining_videos)}")
    
    if not remaining_videos:
        print("No videos to process!")
        return
    
    # Prepare arguments for multiprocessing
    # Use only available GPUs (cycle through them)
    num_gpus = torch.cuda.device_count()
    video_args = [(str(video_path), str(bbox_dir), str(output_dir), args.pretrained_ckpt, i % num_gpus) 
                 for i, video_path in enumerate(remaining_videos)]
    
    # Use multiprocessing
    print(f"Starting processing with {args.num_processes} processes...")
    start_time = time.time()
    
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=args.num_processes) as pool:
        results = pool.map(worker_process, video_args)
    
    end_time = time.time()
    print(f"\n{'='*60}")
    print(f"Processing completed in {end_time - start_time:.2f} seconds")
    print(f"Successfully processed: {sum(results)} / {len(results)} videos")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

