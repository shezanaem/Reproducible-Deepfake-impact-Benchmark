"""
Preprocessing script for GenVideo and DeepAction datasets.
Simplified version for AI-generated videos without face detection.

This script extracts frames from videos without face detection or alignment.
Supports GenVideo (Real, SEINE, SVD, ZeroScope) and DeepAction (Pexels, CogVideoX5B, StableDiffusion, Veo).

Output structure:
- videos/: original videos organized by method
- frames/: extracted frames organized by video name
"""

import os
import sys
import cv2
import yaml
import glob
import time
import shutil
import logging
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Tuple


def clean_output_directory(output_dir: Path, auto_clean: bool = False) -> bool:
    """
    Clean the output directory if it exists and contains files.

    Args:
        output_dir: Path to the output directory to clean
        auto_clean: If True, automatically clean without prompting

    Returns:
        True if directory was cleaned or didn't exist, False if user cancelled
    """
    if not output_dir.exists() or not any(output_dir.iterdir()):
        return True

    # Directory exists and has content
    if not auto_clean:
        response = input(f"\nDirectory {output_dir} exists. Delete it? (yes/no): ").strip().lower()
        if response not in ['yes', 'y']:
            return False

    # Delete directory
    shutil.rmtree(output_dir)
    return True


def create_logger(log_path: str) -> logging.Logger:
    """
    Create a logger object that saves messages to a file.

    Args:
        log_path: Path to save the log file

    Returns:
        Configured logger object
    """
    # Create log directory if it doesn't exist
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Create logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # File handler
    fh = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


def center_crop_resize(frame: np.ndarray, target_size: int = 256) -> np.ndarray:
    """
    Center crop and resize frame to target_size x target_size without distortion.

    Args:
        frame: Input frame (H, W, C)
        target_size: Target size for output (default 256)

    Returns:
        Cropped and resized frame (target_size, target_size, C)
    """
    h, w = frame.shape[:2]

    # Calculate the shorter side
    if h < w:
        # Height is shorter, scale based on height
        scale = target_size / h
        new_h = target_size
        new_w = int(w * scale)
    else:
        # Width is shorter or equal, scale based on width
        scale = target_size / w
        new_w = target_size
        new_h = int(h * scale)

    # Resize frame
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Center crop to target_size x target_size
    start_y = (new_h - target_size) // 2
    start_x = (new_w - target_size) // 2
    cropped = resized[start_y:start_y + target_size, start_x:start_x + target_size]

    return cropped


def is_video_already_processed(
    video_path: Path,
    output_dir: Path,
    mode: str,
    num_frames: int,
    stride: int,
    video_name_prefix: str = ""
) -> bool:
    """
    Check if a video has already been fully processed by checking if expected frames exist.

    Args:
        video_path: Path to input video file
        output_dir: Directory where frames should be saved
        mode: 'fixed_num_frames' or 'fixed_stride'
        num_frames: Number of frames to extract (for fixed_num_frames mode)
        stride: Frame stride (for fixed_stride mode)
        video_name_prefix: Prefix to add to video name (e.g., "0_" for DeepAction)

    Returns:
        True if video is already processed, False otherwise
    """
    try:
        video_name = f"{video_name_prefix}{video_path.stem}" if video_name_prefix else video_path.stem
        video_output_dir = output_dir / video_name

        # If output directory doesn't exist, not processed
        if not video_output_dir.exists():
            return False

        # Check if expected number of frames exist
        existing_frames = list(video_output_dir.glob("frame_*.png"))

        if len(existing_frames) == 0:
            return False

        # For fixed_num_frames mode, we need to check against the video
        if mode == 'fixed_num_frames':
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return False
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            expected_frames = min(total_frames, num_frames) if total_frames > 0 else 0
        elif mode == 'fixed_stride':
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return False
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            expected_frames = len(list(range(0, total_frames, stride))) if total_frames > 0 else 0
        else:
            return False

        # If we have the expected number of frames, consider it processed
        return len(existing_frames) >= expected_frames

    except Exception:
        return False


def process_video(
    video_path: Path,
    output_dir: Path,
    mode: str,
    num_frames: int,
    stride: int,
    target_size: int = 256,
    video_name_prefix: str = ""
) -> Tuple[bool, str]:
    """
    Process a single video file by extracting frames.
    No face detection or alignment - just extract frames.
    Supports resuming from interrupted processing.

    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        mode: 'fixed_num_frames' or 'fixed_stride'
        num_frames: Number of frames to extract (for fixed_num_frames mode)
        stride: Frame stride (for fixed_stride mode)
        target_size: Target size for output frames (default 256)
        video_name_prefix: Prefix to add to video name (e.g., "0_" for DeepAction)

    Returns:
        Tuple of (success, message)
    """
    try:
        # Check if video is already fully processed
        if is_video_already_processed(video_path, output_dir, mode, num_frames, stride, video_name_prefix):
            return True, f"Skipped (already processed): {video_path.name}"

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, f"Failed to open video: {video_path}"

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            cap.release()
            return False, f"Video has no frames: {video_path}"

        # Determine frame indices to extract
        if mode == 'fixed_num_frames':
            if total_frames < num_frames:
                frame_indices = list(range(total_frames))
            else:
                frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        elif mode == 'fixed_stride':
            frame_indices = list(range(0, total_frames, stride))
        else:
            cap.release()
            return False, f"Invalid mode: {mode}"

        # Create output directory with optional prefix
        video_name = f"{video_name_prefix}{video_path.stem}" if video_name_prefix else video_path.stem
        video_output_dir = output_dir / video_name
        video_output_dir.mkdir(parents=True, exist_ok=True)

        # Check which frames already exist (for resume functionality)
        existing_frames = set()
        for frame_file in video_output_dir.glob("frame_*.png"):
            try:
                # Extract frame index from filename (e.g., frame_0001.png -> 1)
                frame_num = int(frame_file.stem.split('_')[1])
                existing_frames.add(frame_num)
            except (IndexError, ValueError):
                continue

        # Process frames
        successful_frames = 0
        skipped_frames = len(existing_frames)
        frame_idx = 0

        for target_frame_idx in frame_indices:
            # Skip if frame already exists
            if frame_idx in existing_frames:
                frame_idx += 1
                continue

            # Seek to target frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
            ret, frame = cap.read()

            if not ret:
                frame_idx += 1
                continue

            # Center crop and resize to target_size x target_size
            processed_frame = center_crop_resize(frame, target_size)

            # Save processed frame
            output_path = video_output_dir / f"frame_{frame_idx:04d}.png"
            cv2.imwrite(str(output_path), processed_frame)
            successful_frames += 1
            frame_idx += 1

        cap.release()

        total_processed = successful_frames + skipped_frames
        if total_processed == 0:
            return False, f"No frames extracted from video: {video_path}"

        if skipped_frames > 0:
            return True, f"Processed {video_path.name}: {successful_frames} new, {skipped_frames} existing ({total_processed}/{len(frame_indices)} total)"
        else:
            return True, f"Processed {successful_frames}/{len(frame_indices)} frames from {video_path.name}"

    except Exception as e:
        return False, f"Error processing {video_path}: {str(e)}"


def get_genvideo_video_dirs(dataset_path: Path, real_folder: str, fake_folder: str, logger: logging.Logger) -> Tuple[Path, Path]:
    """
    Get the original video directories for GenVideo dataset without moving files.

    Args:
        dataset_path: Path to GenVideo dataset (e.g., f:/datasets/GenVideo/SEINE)
        real_folder: Name of real video folder ('Real')
        fake_folder: Name of fake video folder ('SEINE', 'SVD', or 'ZeroScope')
        logger: Logger instance

    Returns:
        Tuple of (real_videos_dir, fake_videos_dir)
    """
    genvideo_root = dataset_path.parent
    real_videos_dir = genvideo_root / real_folder
    fake_videos_dir = genvideo_root / fake_folder / f"train_{fake_folder}"

    logger.info(f"Real videos directory: {real_videos_dir}")
    logger.info(f"Fake videos directory: {fake_videos_dir}")

    return real_videos_dir, fake_videos_dir


def get_deepaction_video_paths(dataset_path: Path, real_folder: str, fake_folder: str, logger: logging.Logger) -> Tuple[list, list]:
    """
    Get all video file paths from DeepAction dataset without moving files.
    Returns tuples of (video_path, prefix) where prefix is like "0_", "1_", etc.

    Args:
        dataset_path: Path to DeepAction dataset (e.g., f:/datasets/DeepAction/CogVideoX5B)
        real_folder: Name of real video folder ('Pexels')
        fake_folder: Name of fake video folder ('CogVideoX5B', 'StableDiffusion', or 'Veo')
        logger: Logger instance

    Returns:
        Tuple of (real_video_list, fake_video_list), where each list contains (video_path, prefix) tuples
    """
    deepaction_root = dataset_path.parent

    real_video_list = []
    fake_video_list = []

    real_source = deepaction_root / real_folder
    if real_source.exists():
        logger.info(f"Finding real videos in {real_source}")
        numbered_dirs = [d for d in real_source.iterdir() if d.is_dir() and d.name.isdigit()]
        for num_dir in sorted(numbered_dirs, key=lambda x: int(x.name)):
            video_files = list(num_dir.glob("*.mp4"))
            for video_file in video_files:
                real_video_list.append((video_file, f"{num_dir.name}_"))
        logger.info(f"Found {len(real_video_list)} real videos")
    else:
        logger.warning(f"Real video folder not found: {real_source}")

    fake_source = deepaction_root / fake_folder
    if fake_source.exists():
        logger.info(f"Finding fake videos in {fake_source}")
        numbered_dirs = [d for d in fake_source.iterdir() if d.is_dir() and d.name.isdigit()]
        for num_dir in sorted(numbered_dirs, key=lambda x: int(x.name)):
            video_files = list(num_dir.glob("*.mp4"))
            for video_file in video_files:
                fake_video_list.append((video_file, f"{num_dir.name}_"))
        logger.info(f"Found {len(fake_video_list)} fake videos")
    else:
        logger.warning(f"Fake video folder not found: {fake_source}")

    return real_video_list, fake_video_list


def is_dataset_already_processed(output_dir: Path, expected_video_count: int, logger: logging.Logger) -> bool:
    """
    Check if a dataset has already been processed by comparing the number of 
    subdirectories (each video should have its own subdirectory) with expected video count.

    Args:
        output_dir: Path to the frames output directory
        expected_video_count: Number of videos that should be processed
        logger: Logger instance

    Returns:
        True if dataset is already processed, False otherwise
    """
    if not output_dir.exists():
        return False

    subdirs = [d for d in output_dir.iterdir() if d.is_dir()]
    processed_count = len(subdirs)

    if processed_count == expected_video_count and processed_count > 0:
        logger.info(f"Dataset already processed: {output_dir}")
        logger.info(f"Found {processed_count} video subdirectories matching expected count")
        return True
    elif processed_count > 0:
        logger.warning(f"Found {processed_count} processed videos, but expected {expected_video_count}")
        logger.warning(f"Directory may be incomplete or corrupted: {output_dir}")
        return False

    return False


def preprocess_dataset(
    video_paths: list,
    output_dir: Path,
    mode: str,
    num_frames: int,
    stride: int,
    logger: logging.Logger,
    auto_clean: bool = False,
    use_prefix: bool = False
) -> None:
    """
    Preprocess all videos in the dataset.

    Args:
        video_paths: List of video file paths to process, or list of (video_path, prefix) tuples if use_prefix=True
        output_dir: Path to output directory for frames
        mode: Frame extraction mode
        num_frames: Number of frames to extract
        stride: Frame stride
        logger: Logger instance
        auto_clean: If True, automatically clean existing output without prompting
        use_prefix: If True, video_paths contains (video_path, prefix) tuples
    """
    logger.info("="*80)
    logger.info("Processing video frames...")
    logger.info("="*80)

    if len(video_paths) == 0:
        logger.error("No videos provided for processing")
        return

    if is_dataset_already_processed(output_dir, len(video_paths), logger):
        logger.info("Skipping processing - dataset already complete")
        return

    logger.info(f"Found {len(video_paths)} videos to process")
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_dir.exists():
        existing_subdirs = [d for d in output_dir.iterdir() if d.is_dir()]
        if len(existing_subdirs) > 0:
            logger.info(f"Found {len(existing_subdirs)} existing video directories - will resume from where it left off")

    start_time = time.time()
    logger.info(f"Mode: {mode}")
    if mode == 'fixed_num_frames':
        logger.info(f"Extracting {num_frames} frames per video")
    else:
        logger.info(f"Extracting every {stride} frames")

    success_count = 0
    fail_count = 0
    skipped_count = 0

    for video_item in tqdm(video_paths, desc="Processing frames"):
        try:
            if use_prefix:
                video_path, prefix = video_item
            else:
                video_path = video_item
                prefix = ""

            success, message = process_video(video_path, output_dir, mode, num_frames, stride, target_size=256, video_name_prefix=prefix)
            if success:
                if "already processed" in message or "Skipped" in message:
                    skipped_count += 1
                    logger.debug(message)
                else:
                    success_count += 1
                    if "existing" in message:
                        logger.info(message)
                    else:
                        logger.debug(message)
            else:
                fail_count += 1
                logger.warning(message)
        except Exception as e:
            fail_count += 1
            logger.error(f"Exception processing {video_item if not use_prefix else video_item[0]}: {str(e)}")

    elapsed_time = time.time() - start_time
    logger.info("Frame processing complete!")
    logger.info(f"Successfully processed: {success_count}/{len(video_paths)} videos")
    if skipped_count > 0:
        logger.info(f"Skipped (already complete): {skipped_count}/{len(video_paths)} videos")
    logger.info(f"Failed: {fail_count}/{len(video_paths)} videos")
    logger.info(f"Total time: {elapsed_time / 60:.2f} minutes")
    logger.info(f"Output saved to: {output_dir}")


def main():
    """Main preprocessing function."""
    config_path = Path(__file__).parent / 'config.yaml'

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        sys.exit(1)

    dataset_name = config['preprocess_genvideo_deepaction']['dataset_name']['default']
    dataset_root_path = Path(config['preprocess_genvideo_deepaction']['dataset_root_path']['default'])
    mode = config['preprocess_genvideo_deepaction']['mode']['default']
    num_frames = config['preprocess_genvideo_deepaction']['num_frames']['default']
    stride = config['preprocess_genvideo_deepaction']['stride']['default']

    log_dir = Path(config['preprocess_genvideo_deepaction']['processing']['log_dir']['default'])
    auto_clean = config['preprocess_genvideo_deepaction']['processing']['auto_clean_output']['default']

    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{dataset_name}.log"
    logger = create_logger(str(log_path))

    logger.info("=" * 80)
    logger.info("GenVideo/DeepAction - Preprocessing")
    logger.info("=" * 80)
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Frame extraction mode: {mode}")
    logger.info(f"Frames per video (if mode is fixed_num_frames): {num_frames}")
    logger.info(f"Frames stride (if mode is fixed_stride): {stride}")
    logger.info(f"Auto-clean output: {auto_clean}")
    logger.info("=" * 80)

    if dataset_name.startswith('GenVideo-'):
        fake_method = dataset_name.split('-')[1]
        dataset_path = dataset_root_path / "GenVideo" / fake_method
        logger.info(f"Processing GenVideo dataset with {fake_method}")
        logger.info("Step 1: Locating video directories...")
        real_videos_dir, fake_videos_dir = get_genvideo_video_dirs(dataset_path, "Real", fake_method, logger)
        real_video_paths = list(real_videos_dir.glob("*.mp4"))
        logger.info(f"Found {len(real_video_paths)} real videos in {real_videos_dir}")
        fake_video_paths = list(fake_videos_dir.glob("*.mp4"))
        logger.info(f"Found {len(fake_video_paths)} fake videos in {fake_videos_dir}")
        logger.info("Step 2: Extracting frames from real videos...")
        real_frames_dir = dataset_root_path / "GenVideo" / "Real" / "frames"
        preprocess_dataset(real_video_paths, real_frames_dir, mode, num_frames, stride, logger, auto_clean)
        logger.info("Step 3: Extracting frames from fake videos...")
        fake_frames_dir = dataset_root_path / "GenVideo" / fake_method / "frames"
        preprocess_dataset(fake_video_paths, fake_frames_dir, mode, num_frames, stride, logger, auto_clean)

    elif dataset_name.startswith('DeepAction-'):
        fake_method = dataset_name.split('-')[1]
        dataset_path = dataset_root_path / "DeepAction" / fake_method
        logger.info(f"Processing DeepAction dataset with {fake_method}")
        logger.info("Step 1: Locating video files...")
        real_video_list, fake_video_list = get_deepaction_video_paths(dataset_path, "Pexels", fake_method, logger)
        logger.info("Step 2: Extracting frames from real videos...")
        real_frames_dir = dataset_root_path / "DeepAction" / "Pexels" / "frames"
        preprocess_dataset(real_video_list, real_frames_dir, mode, num_frames, stride, logger, auto_clean, use_prefix=True)
        logger.info("Step 3: Extracting frames from fake videos...")
        fake_frames_dir = dataset_root_path / "DeepAction" / fake_method / "frames"
        preprocess_dataset(fake_video_list, fake_frames_dir, mode, num_frames, stride, logger, auto_clean, use_prefix=True)

    else:
        logger.error(f"Unknown dataset: {dataset_name}")
        logger.info("Supported datasets: GenVideo-SEINE, GenVideo-SVD, GenVideo-ZeroScope, "
                   "DeepAction-CogVideoX5B, DeepAction-StableDiffusion, DeepAction-Veo")
        sys.exit(1)

    logger.info("\n" + "=" * 80)
    logger.info("All preprocessing complete!")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
