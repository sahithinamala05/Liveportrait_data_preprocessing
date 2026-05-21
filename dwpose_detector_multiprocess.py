import sys
import cv2
import numpy as np
import pickle
import argparse
from pathlib import Path
from typing import Dict, Optional
import os
import multiprocessing as mp
from multiprocessing import Pool, Manager
import time

os.chdir('/home/ubuntu/sahithi/LiveDealer/DWPose/ControlNet-v1-1-nightly/annotator')
sys.path.append('/home/ubuntu/sahithi/LiveDealer/DWPose/ControlNet-v1-1-nightly/annotator')

from dwpose import DWposeDetector
print("DWPose loaded successfully")

class DWPoseDetectorSimple:
    def __init__(self):
        self.dwpose_detector = DWposeDetector()
        print("DWPose initialized successfully")

    def detect_keypoints(self, frame: np.ndarray) -> Optional[Dict]:
        try:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            pose_estimation = self.dwpose_detector.pose_estimation
            candidate, subset = pose_estimation(frame_bgr)
            
            if candidate is not None and subset is not None:
                height, width = frame.shape[:2]
                return {
                    'keypoints': candidate,
                    'scores': subset,
                    'frame_dimensions': (height, width)
                }
            return None
        except Exception as e:
            print(f"Error in DWPose detection: {e}")
            return None

    def process_video(self, video_path: str, output_dir: str) -> bool:
        try:
            video_name = Path(video_path).stem
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            print(f"Processing video: {video_name}")
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Error: Could not open video {video_path}")
                return False
            
            dwpose_data = []
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                keypoints_data = self.detect_keypoints(frame_rgb)
                dwpose_data.append(keypoints_data)
                
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"  Processed {frame_count} frames...")
            
            cap.release()
            
            output_file = output_path / f"{video_name}_dwpose_keypoints.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(dwpose_data, f)
            
            print(f"Successfully processed {frame_count} frames")
            print(f"Results saved to: {output_file}")
            return True
            
        except Exception as e:
            print(f"Error processing video {video_path}: {e}")
            return False

def process_video_worker(args):
    """Worker function for multiprocessing"""
    video_path, output_dir = args
    
    # Initialize DWPose detector in each worker process
    detector = DWPoseDetectorSimple()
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
    parser = argparse.ArgumentParser(description="DWPose Keypoint Detection with Multiprocessing")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input video or directory")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory")
    parser.add_argument("--start", type=int, default=0, help="Start index when processing a directory")
    parser.add_argument("--num_processes", type=int, default=4, help="Number of processes to use")
    args = parser.parse_args()
    
    input_path = Path(args.input_path)
    
    if input_path.is_file():
        detector = DWPoseDetectorSimple()
        detector.process_video(args.input_path, args.output_dir)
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
            output_file = output_path / f"{video_name}_dwpose_keypoints.pkl"
            
            if output_file.exists():
                print(f"Skipping {video_path.name} - already processed")
                continue
                
            remaining_videos.append(video_path)
        
        print(f"Remaining videos to process: {len(remaining_videos)}")
        
        if remaining_videos:
            # Prepare arguments for multiprocessing
            video_args = [(str(video_path), args.output_dir) for video_path in remaining_videos[args.start:]]
            
            # Use multiprocessing
            print(f"Starting processing with {args.num_processes} processes...")
            start_time = time.time()
            
            with Pool(processes=args.num_processes) as pool:
                results = pool.map(process_video_worker, video_args)
            
            end_time = time.time()
            print(f"Processing completed in {end_time - start_time:.2f} seconds")
            print(f"Successfully processed: {sum(results)} videos")

if __name__ == "__main__":
    main()
