"""
Preprocessing script for deepfake detection benchmark.
Uses MediaPipe for face detection and alignment.
"""

import os
import re
import cv2
import yaml
import shutil
import logging
import argparse
import numpy as np
import mediapipe as mp
import concurrent.futures
from tqdm import tqdm
from pathlib import Path
from typing import Optional, Tuple
from skimage import transform as trans


MEDIAPIPE_TO_81 = [
    162, 234, 93, 132, 58, 172, 136, 150, 149,
    176, 148, 152, 377, 400, 378, 379, 365,
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    168, 6, 197, 195,
    5, 4, 1, 275, 440,
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    61, 39, 37, 0, 267, 269, 291, 321, 314, 17, 84, 181,
    78, 82, 13, 312, 308, 317, 14, 87,
    103, 67, 109, 10, 338, 297, 332,
    251, 284, 54, 21, 68, 103,
]


class FaceProcessor:
    """Face detection and alignment using MediaPipe."""

    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_detection = self.mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence,
            model_selection=1
        )

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            min_detection_confidence=min_detection_confidence
        )

    def get_face_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        landmark_indices = {
            'left_eye': 33,
            'right_eye': 263,
            'nose': 1,
            'left_mouth': 61,
            'right_mouth': 291
        }

        h, w = image.shape[:2]
        landmarks = []
        for key in ['left_eye', 'right_eye', 'nose', 'left_mouth', 'right_mouth']:
            idx = landmark_indices[key]
            landmark = face_landmarks.landmark[idx]
            landmarks.append([landmark.x * w, landmark.y * h])

        return np.array(landmarks, dtype=np.float32)

    def _build_dst(self, output_size: int, scale: float) -> np.ndarray:
        dst = np.array([
            [30.2946, 51.6963],
            [65.5318, 51.5014],
            [48.0252, 71.7366],
            [33.5493, 92.3655],
            [62.7299, 92.2041]
        ], dtype=np.float32)

        dst[:, 0] += 8.0
        dst[:, 0] = dst[:, 0] * output_size / 112
        dst[:, 1] = dst[:, 1] * output_size / 112

        margin_rate = scale - 1
        x_margin = output_size * margin_rate / 2.0
        y_margin = output_size * margin_rate / 2.0

        dst[:, 0] += x_margin
        dst[:, 1] += y_margin

        dst[:, 0] *= output_size / (output_size + 2 * x_margin)
        dst[:, 1] *= output_size / (output_size + 2 * y_margin)
        return dst

    def align_face(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        output_size: int = 256,
        scale: float = 1.3
    ) -> Optional[np.ndarray]:
        dst = self._build_dst(output_size, scale)
        tform = trans.SimilarityTransform()
        tform.estimate(landmarks, dst)
        M = tform.params[0:2, :]

        return cv2.warpAffine(
            image, M, (output_size, output_size),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    def detect_and_align(
        self,
        image: np.ndarray,
        output_size: int = 256,
        scale: float = 1.3
    ) -> Optional[np.ndarray]:
        landmarks = self.get_face_landmarks(image)
        if landmarks is None:
            return None
        return self.align_face(image, landmarks, output_size, scale)

    def align_mask_with_transform(
        self,
        mask: np.ndarray,
        landmarks: np.ndarray,
        output_size: int = 256,
        scale: float = 1.3
    ) -> Optional[np.ndarray]:
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        dst = self._build_dst(output_size, scale)
        tform = trans.SimilarityTransform()
        tform.estimate(landmarks, dst)
        M = tform.params[0:2, :]

        return cv2.warpAffine(
            mask, M, (output_size, output_size),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    def get_face_landmarks_81(self, image: np.ndarray) -> Optional[np.ndarray]:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]

        landmarks = np.zeros((81, 2), dtype=np.float32)
        for i, mp_idx in enumerate(MEDIAPIPE_TO_81):
            lm = face_landmarks.landmark[mp_idx]
            landmarks[i] = [lm.x * w, lm.y * h]

        return landmarks

    def get_aligned_landmarks_81(
        self,
        image: np.ndarray,
        output_size: int = 256,
        scale: float = 1.3
    ) -> Optional[np.ndarray]:
        landmarks_5 = self.get_face_landmarks(image)
        if landmarks_5 is None:
            return None

        landmarks_81 = self.get_face_landmarks_81(image)
        if landmarks_81 is None:
            return None

        dst = self._build_dst(output_size, scale)
        tform = trans.SimilarityTransform()
        tform.estimate(landmarks_5, dst)

        ones = np.ones((81, 1), dtype=np.float32)
        pts_hom = np.hstack([landmarks_81, ones])
        transformed = (tform.params @ pts_hom.T).T

        return transformed[:, :2].astype(np.float32)

    def __del__(self):
        if hasattr(self, 'face_detection'):
            self.face_detection.close()
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()


def clean_output_directory(output_dir: Path, auto_clean: bool = False) -> bool:
    if not output_dir.exists() or not any(output_dir.iterdir()):
        return True

    if not auto_clean:
        response = input(f"\nDirectory {output_dir} exists. Delete it? (yes/no): ").strip().lower()
        if response not in ['yes', 'y']:
            return False

    shutil.rmtree(output_dir)
    return True


def create_logger(log_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def process_video(
    video_path: Path,
    output_dir: Path,
    mode: str,
    num_frames: int,
    stride: int,
    face_processor: FaceProcessor,
    output_size: int = 256,
    scale: float = 1.3,
    visualization: bool = False,
    save_landmarks: bool = False,
    landmarks_dir: Path = None,
    save_frames: bool = True
) -> Tuple[bool, str]:
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, f"Failed to open video: {video_path}"

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return False, f"Video has no frames: {video_path}"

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

        video_name = video_path.stem
        if save_frames:
            video_output_dir = output_dir / video_name
            video_output_dir.mkdir(parents=True, exist_ok=True)

        if save_landmarks and landmarks_dir is not None:
            video_landmarks_dir = landmarks_dir / video_name
            video_landmarks_dir.mkdir(parents=True, exist_ok=True)

        successful_frames = 0
        frame_idx = 0

        for target_frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            aligned_face = face_processor.detect_and_align(
                frame,
                output_size=output_size,
                scale=scale
            )

            if aligned_face is not None:
                if save_frames:
                    output_path = video_output_dir / f"frame_{frame_idx:04d}.png"
                    cv2.imwrite(str(output_path), aligned_face)
                successful_frames += 1

                if save_landmarks and landmarks_dir is not None:
                    landmarks_81 = face_processor.get_aligned_landmarks_81(
                        frame, output_size=output_size, scale=scale
                    )
                    if landmarks_81 is not None:
                        lm_path = video_landmarks_dir / f"frame_{frame_idx:04d}.npy"
                        np.save(str(lm_path), landmarks_81)

                if save_frames and visualization:
                    vis_dir = video_output_dir / "visualization"
                    vis_dir.mkdir(exist_ok=True)
                    vis_path = vis_dir / f"frame_{frame_idx:04d}_original.png"
                    cv2.imwrite(str(vis_path), frame)

            frame_idx += 1

        cap.release()
        if successful_frames == 0:
            return False, f"No faces detected in video: {video_path}"

        return True, f"Processed {successful_frames}/{len(frame_indices)} frames from {video_path.name}"

    except Exception as e:
        return False, f"Error processing {video_path}: {str(e)}"


def generate_landmarks_from_images(
    frames_dir: Path,
    landmarks_dir: Path,
    face_processor: FaceProcessor,
    logger: logging.Logger,
    auto_clean: bool = False
) -> int:
    if not clean_output_directory(landmarks_dir, auto_clean):
        logger.info("Landmark processing cancelled by user")
        return 0
    landmarks_dir.mkdir(parents=True, exist_ok=True)

    video_dirs = sorted([d for d in frames_dir.iterdir() if d.is_dir()])
    success_count = 0

    for video_dir in tqdm(video_dirs, desc=f"Landmarks [{frames_dir.name}]"):
        video_landmarks_dir = landmarks_dir / video_dir.name
        video_landmarks_dir.mkdir(parents=True, exist_ok=True)

        frame_files = sorted(list(video_dir.glob("*.png")) + list(video_dir.glob("*.jpg")))
        video_success = 0

        for frame_file in frame_files:
            lm_path = video_landmarks_dir / (frame_file.stem + '.npy')
            if lm_path.exists():
                video_success += 1
                continue

            image = cv2.imread(str(frame_file))
            if image is None:
                continue

            landmarks_81 = face_processor.get_face_landmarks_81(image)
            if landmarks_81 is not None:
                np.save(str(lm_path), landmarks_81)
                video_success += 1

        if video_success > 0:
            success_count += 1

    return success_count


def generate_masks_from_landmarks(
    frames_dir: Path,
    landmarks_dir: Path,
    masks_dir: Path,
    is_fake: bool,
    logger: logging.Logger,
    auto_clean: bool = False
) -> int:
    if not clean_output_directory(masks_dir, auto_clean):
        logger.info("Mask processing cancelled by user")
        return 0
    masks_dir.mkdir(parents=True, exist_ok=True)

    video_dirs = sorted([d for d in frames_dir.iterdir() if d.is_dir()])
    success_count = 0
    label_desc = "face-rect (manipulated)" if is_fake else "all-black (authentic)"

    for video_dir in tqdm(video_dirs, desc=f"Masks [{frames_dir.name}] {label_desc}"):
        video_masks_dir = masks_dir / video_dir.name
        video_masks_dir.mkdir(parents=True, exist_ok=True)

        frame_files = sorted(list(video_dir.glob("*.png")) + list(video_dir.glob("*.jpg")))
        if not frame_files:
            continue

        for frame_file in frame_files:
            image = cv2.imread(str(frame_file))
            if image is None:
                continue
            h, w = image.shape[:2]

            mask_img = np.zeros((h, w), dtype=np.uint8)

            if is_fake:
                lm_path = landmarks_dir / video_dir.name / (frame_file.stem + '.npy')
                if lm_path.exists():
                    landmarks = np.load(str(lm_path)).astype(np.float32)
                    x_min, y_min = landmarks.min(axis=0)
                    x_max, y_max = landmarks.max(axis=0)
                    pad = int(0.05 * max(h, w))
                    x1 = max(0, int(x_min) - pad)
                    y1 = max(0, int(y_min) - pad)
                    x2 = min(w, int(x_max) + pad)
                    y2 = min(h, int(y_max) + pad)
                    mask_img[y1:y2, x1:x2] = 255
                else:
                    mask_img[:] = 255

            mask_path = video_masks_dir / frame_file.name
            cv2.imwrite(str(mask_path), mask_img)

        success_count += 1

    return success_count


def _process_video_worker(args):
    return process_video(*args)


def preprocess_dataset(
    dataset_path: Path,
    mode: str,
    num_frames: int,
    stride: int,
    face_config: dict,
    num_workers: int,
    visualization: bool,
    logger: logging.Logger,
    process_frames: bool = True,
    process_masks: bool = False,
    process_landmarks: bool = False,
    auto_clean: bool = False
) -> None:
    output_size = face_config['output_size']
    scale = face_config['scale']
    min_detection_confidence = face_config['min_detection_confidence']

    frames_root = dataset_path / "thesis_test_frames"
    if frames_root.exists() and ((frames_root / "real").exists() or (frames_root / "fake").exists()):
        logger.info("=" * 80)
        logger.info(f"Detected pre-extracted frames under: {frames_root}")
        logger.info("=" * 80)
        face_processor = FaceProcessor(min_detection_confidence=min_detection_confidence)
        try:
            for split_name, is_fake in [("real", False), ("fake", True)]:
                split_frames_dir = frames_root / split_name
                if not split_frames_dir.exists():
                    continue
                split_lm_dir = dataset_path / "landmarks_81" / split_name
                split_mask_dir = dataset_path / "masks" / split_name

                if process_landmarks:
                    cnt_lm = generate_landmarks_from_images(
                        frames_dir=split_frames_dir,
                        landmarks_dir=split_lm_dir,
                        face_processor=face_processor,
                        logger=logger,
                        auto_clean=auto_clean
                    )
                    logger.info(f"[{split_name}] Landmarks generated for {cnt_lm} video folders -> {split_lm_dir}")

                if process_masks:
                    cnt_m = generate_masks_from_landmarks(
                        frames_dir=split_frames_dir,
                        landmarks_dir=split_lm_dir,
                        masks_dir=split_mask_dir,
                        is_fake=is_fake,
                        logger=logger,
                        auto_clean=auto_clean
                    )
                    logger.info(f"[{split_name}] Masks generated for {cnt_m} video folders -> {split_mask_dir}")
        finally:
            del face_processor
        return

    video_exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    video_paths = []
    for ext in video_exts:
        video_paths.extend(Path(dataset_path).rglob(ext))
    video_paths = sorted(set(video_paths))

    logger.info(f"Found {len(video_paths)} videos under {dataset_path}")
    if not video_paths:
        logger.warning("No video files found to preprocess.")
        return

    frames_out_dir = dataset_path / "frames"
    landmarks_out_dir = dataset_path / "landmarks_81"

    if process_frames:
        if not clean_output_directory(frames_out_dir, auto_clean):
            return
        frames_out_dir.mkdir(parents=True, exist_ok=True)

    if process_landmarks:
        if not clean_output_directory(landmarks_out_dir, auto_clean):
            return
        landmarks_out_dir.mkdir(parents=True, exist_ok=True)

    if process_frames or process_landmarks:
        workers = os.cpu_count() if num_workers <= 0 else num_workers
        if workers <= 1:
            face_processor = FaceProcessor(min_detection_confidence=min_detection_confidence)
            try:
                for vp in tqdm(video_paths, desc="Processing videos"):
                    ok, msg = process_video(
                        video_path=vp,
                        output_dir=frames_out_dir,
                        mode=mode,
                        num_frames=num_frames,
                        stride=stride,
                        face_processor=face_processor,
                        output_size=output_size,
                        scale=scale,
                        visualization=visualization,
                        save_landmarks=process_landmarks,
                        landmarks_dir=landmarks_out_dir if process_landmarks else None,
                        save_frames=process_frames
                    )
                    (logger.info if ok else logger.warning)(msg)
            finally:
                del face_processor
        else:
            tasks = [
                (
                    vp, frames_out_dir, mode, num_frames, stride,
                    FaceProcessor(min_detection_confidence=min_detection_confidence),
                    output_size, scale, visualization, process_landmarks,
                    landmarks_out_dir if process_landmarks else None, process_frames
                )
                for vp in video_paths
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for ok, msg in tqdm(ex.map(_process_video_worker, tasks), total=len(tasks), desc="Processing videos"):
                    (logger.info if ok else logger.warning)(msg)


def _default_config_path() -> Path:
    here = Path(__file__).resolve().parent / "config.yaml"
    if here.exists():
        return here
    return Path("/home/tempadmin2/Desktop/CV/Advanced Topics in Computer Vision/DeepfakeImpact_Stage/preprocessing/config.yaml")


def _get_val(section: dict, key: str, fallback=None):
    node = section.get(key, fallback)
    if isinstance(node, dict) and "default" in node:
        return node["default"]
    return node


def main():
    parser = argparse.ArgumentParser(description="Preprocess deepfake benchmark datasets.")
    parser.add_argument("--config", type=str, default=str(_default_config_path()), help="Path to config.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="Override preprocess.dataset_name default")
    args, _ = parser.parse_known_args()

    cfg_path = Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prep_cfg = cfg["preprocess"]
    dataset_name = args.dataset or _get_val(prep_cfg, "dataset_name", "wild_deepfake")
    dataset_root = Path(_get_val(prep_cfg, "dataset_root_path"))
    mode = _get_val(prep_cfg, "mode", "fixed_stride")
    num_frames = int(_get_val(prep_cfg, "num_frames", 32))
    stride = int(_get_val(prep_cfg, "stride", 10))

    face_node = prep_cfg.get("face_detection", {})
    face_config = {
        "min_detection_confidence": float(_get_val(face_node, "min_detection_confidence", 0.5)),
        "output_size": int(_get_val(face_node, "output_size", 256)),
        "scale": float(_get_val(face_node, "scale", 1.1)),
    }

    proc_node = prep_cfg.get("processing", {})
    num_workers = int(_get_val(proc_node, "num_workers", 1))
    log_dir = Path(_get_val(proc_node, "log_dir"))
    visualization = bool(_get_val(proc_node, "visualization", False))
    auto_clean = bool(_get_val(proc_node, "auto_clean_output", True))

    targets_node = prep_cfg.get("process_targets", {})
    process_frames = bool(_get_val(targets_node, "process_frames", False))
    process_masks = bool(_get_val(targets_node, "process_masks", True))
    process_landmarks = bool(_get_val(targets_node, "process_landmarks", True))

    log_path = log_dir / f"preprocess_{dataset_name}.log"
    logger = create_logger(str(log_path))

    dataset_path = dataset_root / dataset_name
    logger.info(f"Using config: {cfg_path}")
    logger.info(f"Dataset: {dataset_name} -> {dataset_path}")

    preprocess_dataset(
        dataset_path=dataset_path,
        mode=mode,
        num_frames=num_frames,
        stride=stride,
        face_config=face_config,
        num_workers=num_workers,
        visualization=visualization,
        logger=logger,
        process_frames=process_frames,
        process_masks=process_masks,
        process_landmarks=process_landmarks,
        auto_clean=auto_clean,
    )


if __name__ == "__main__":
    main()
