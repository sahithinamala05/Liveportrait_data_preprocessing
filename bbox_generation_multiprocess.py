import os
import sys
import cv2
import numpy as np
import torch
import argparse
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import subprocess
import multiprocessing as mp
from multiprocessing import Pool
import time
import glob

# Add LivePortrait src to path
sys.path.append('/home/ubuntu/sahithi/LivePortrait/src')
sys.path.append('/home/ubuntu/sahithi/LivePortrait')

from src.config.crop_config import CropConfig
from src.utils.io import load_video
from src.utils.cropper import Cropper

class LivePortraitBBoxDetector:
    """LivePortrait Bounding Box Detector - streamlined for face bbox extraction only"""
    
    def __init__(self, crop_cfg: CropConfig, device_id: int = 0):
        """Initialize with essential components only"""
        self.crop_cfg = crop_cfg
        self.device_id = device_id
        
        # Determine execution mode (GPU only if available and device_id >= 0)
        use_gpu = torch.cuda.is_available() and (self.device_id is not None) and (self.device_id >= 0)

        self.cropper = Cropper(crop_cfg=crop_cfg)

        # GPU memory optimization
        if use_gpu:
            torch.cuda.empty_cache()
            print(f"GPU memory optimized for device {device_id}")
        
        print(f"Initialized face bbox detector")

    def save_results(self, output_dir: str, video_name: str, face_bbox_data: Dict):
        """Save face bbox data as .npy file"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save face bbox data
        if face_bbox_data is not None:
            face_bbox_file = output_path / f"{video_name}_face_bbox.npy"
            np.save(face_bbox_file, face_bbox_data)
            # print(f"Saved face bbox data: {face_bbox_file}")

    def process_video(self, video_path: str, output_dir: str) -> bool:
        try:
            # Check video frame count first
            try:
                result = subprocess.run([
                    'ffprobe', '-v', 'error', '-select_streams', 'v:0', 
                    '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', video_path
                ], capture_output=True, text=True, timeout=10)
                
                if result.returncode == 0 and result.stdout.strip():
                    frame_count = int(result.stdout.strip())
                    
                    if frame_count > 15000:
                        print(f"SKIPPING: {Path(video_path).name} has {frame_count} frames (>15,000 limit)")
                        return False
            except Exception as e:
                print(f"Could not check frame count for {Path(video_path).name}: {e}")
                return False

            video_name = Path(video_path).stem
            
            driving_rgb_lst = load_video(video_path)
            face_bbox_data = self.cropper.crop_driving_video(driving_rgb_lst)
            
            del face_bbox_data['frame_crop_lst']
            
            self.save_results(output_dir, video_name, face_bbox_data)
            
            print(f"✓ Successfully processed: {video_name}")
            return True
            
        except Exception as e:
            print(f"✗ Error processing {Path(video_path).name}: {e}")
            return False

def process_video_worker(args):
    """Worker function for multiprocessing"""
    video_path, output_dir, device_id = args
    
    # Initialize bbox detector in each worker process
    crop_cfg = CropConfig()
    detector = LivePortraitBBoxDetector(crop_cfg=crop_cfg, device_id=device_id)
    return detector.process_video(video_path, output_dir)

def find_video_files(root_dir: Path, extensions: tuple = ('.mp4', '.mov', '.MOV', '.MP4')):
    """Recursively find all video files in subdirectories"""
    video_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(extensions):
                video_files.append(Path(root) / file)
    return sorted(video_files)

def main():
    parser = argparse.ArgumentParser(description="BBox Generation with Multiprocessing")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input video or directory")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory")
    parser.add_argument("--num_processes", type=int, default=4, help="Number of processes to use")
    args = parser.parse_args()
    
    input_path = Path(args.input_path)
    
    if input_path.is_file():
        crop_cfg = CropConfig()
        detector = LivePortraitBBoxDetector(crop_cfg=crop_cfg, device_id=0)
        detector.process_video(str(input_path), args.output_dir)
    elif input_path.is_dir():
        # Find all video files recursively
        video_files = find_video_files(input_path)
        print(f"Found {len(video_files)} video files")
        
        # Filter out already processed files
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        remaining_videos = []
        for video_path in video_files:
            video_name = video_path.stem
            output_file = output_path / f"{video_name}_face_bbox.npy"
            
            if output_file.exists():
                print(f"Skipping {video_path.name} - already processed")
                continue
                
            remaining_videos.append(video_path)
        
        print(f"Remaining videos to process: {len(remaining_videos)}")
        
        if remaining_videos:
            # Prepare arguments for multiprocessing
            # Assign device IDs cyclically
            video_args = [(str(video_path), args.output_dir, i % args.num_processes) 
                         for i, video_path in enumerate(remaining_videos)]
            
            # Use multiprocessing
            print(f"Starting processing with {args.num_processes} processes...")
            start_time = time.time()
            
            with Pool(processes=args.num_processes) as pool:
                results = pool.map(process_video_worker, video_args)
            
            end_time = time.time()
            print(f"\n{'='*60}")
            print(f"Processing completed in {end_time - start_time:.2f} seconds")
            print(f"Successfully processed: {sum(results)} / {len(results)} videos")
            print(f"{'='*60}")

if __name__ == "__main__":
    main()

