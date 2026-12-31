"""
Rearrange script for deepfake detection benchmark.

Generates structured JSON files organizing preprocessed video frames,
masks, and landmarks into train/val/test splits.
"""

import os
import json
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm


def load_split_files(dataset_path):
    """Load train/val/test split JSON files for FaceForensics++."""
    splits_dir = os.path.join(dataset_path, 'splits')
    video_to_split = {}

    for split_name in ['train', 'val', 'test']:
        split_file = os.path.join(splits_dir, f'{split_name}.json')
        if not os.path.exists(split_file):
            continue
        with open(split_file, 'r', encoding='utf-8') as f:
            pairs = json.load(f)
        for pair in pairs:
            if len(pair) >= 2:
                d1, d2 = str(pair[0]), str(pair[1])
                for key in (d1, d2, f"{d1}_{d2}", f"{d2}_{d1}"):
                    video_to_split[key] = split_name

    return video_to_split


def collect_files(target_dir, extensions):
    """Collect sorted file paths matching given extensions in target_dir."""
    if not target_dir or not os.path.exists(target_dir):
        return []
    matched = [
        os.path.join(target_dir, fname)
        for fname in os.listdir(target_dir)
        if fname.lower().endswith(extensions) and os.path.isfile(os.path.join(target_dir, fname))
    ]
    return sorted(matched)


def collect_frames(frames_dir):
    return collect_files(frames_dir, ('.png', '.jpg', '.jpeg'))


def collect_masks(masks_dir):
    return collect_files(masks_dir, ('.png', '.jpg', '.jpeg'))


def collect_landmarks(landmarks_dir):
    return collect_files(landmarks_dir, ('.npy',))


def align_frames_masks_landmarks(frames, masks, landmarks):
    """Align frames, masks, and landmarks by filename stem intersection."""
    if not frames:
        return frames, masks, landmarks

    def stem(p):
        return os.path.splitext(os.path.basename(p))[0]

    frame_map = {stem(p): p for p in frames}
    common_ids = set(frame_map.keys())

    mask_map = {stem(p): p for p in masks} if masks else {}
    if mask_map:
        common_ids &= set(mask_map.keys())

    lm_map = {stem(p): p for p in landmarks} if landmarks else {}
    if lm_map:
        common_ids &= set(lm_map.keys())

    if not mask_map and not lm_map:
        return frames, [], []

    sorted_ids = sorted(common_ids)
    aligned_frames = [frame_map[fid] for fid in sorted_ids]
    aligned_masks = [mask_map[fid] for fid in sorted_ids] if mask_map else []
    aligned_landmarks = [lm_map[fid] for fid in sorted_ids] if lm_map else []
    return aligned_frames, aligned_masks, aligned_landmarks


def find_dataset_path(dataset_root_path, dataset_name):
    """Locate dataset directory under dataset_root_path (case-insensitive fallback)."""
    default_path = os.path.join(dataset_root_path, dataset_name)
    if os.path.exists(default_path):
        return default_path

    if os.path.exists(dataset_root_path):
        target_lower = dataset_name.lower()
        for entry in os.listdir(dataset_root_path):
            full_entry = os.path.join(dataset_root_path, entry)
            if os.path.isdir(full_entry) and entry.lower() == target_lower:
                return full_entry

    return default_path


def process_faceforensics(dataset_root_path, compression_level='c23'):
    """Process FaceForensics++ dataset and return structured dictionary."""
    dataset_path = find_dataset_path(dataset_root_path, 'FaceForensics++')
    video_to_split = load_split_files(dataset_path)
    dataset_dict = {'FaceForensics++': {}}

    method_to_label = {
        'Deepfakes': 'FF-DF',
        'Face2Face': 'FF-F2F',
        'FaceSwap': 'FF-FS',
        'NeuralTextures': 'FF-NT',
        'youtube': 'FF-real',
    }

    real_label = 'FF-real'
    dataset_dict['FaceForensics++'][real_label] = {'train': {}, 'val': {}, 'test': {}}
    real_frames_path = os.path.join(dataset_path, 'original_sequences', 'youtube', compression_level, 'frames')
    real_landmarks_path = os.path.join(dataset_path, 'original_sequences', 'youtube', compression_level, 'landmarks')
    has_real_landmarks = os.path.exists(real_landmarks_path)

    if os.path.exists(real_frames_path):
        for video_name in tqdm(sorted(os.listdir(real_frames_path)), desc="FF++ real"):
            video_frames_dir = os.path.join(real_frames_path, video_name)
            if not os.path.isdir(video_frames_dir):
                continue
            frames = collect_frames(video_frames_dir)
            if not frames:
                continue
            landmarks = collect_landmarks(os.path.join(real_landmarks_path, video_name)) if has_real_landmarks else []
            frames, _, landmarks = align_frames_masks_landmarks(frames, [], landmarks)
            split = video_to_split.get(video_name, 'train')
            dataset_dict['FaceForensics++'][real_label][split][video_name] = {
                'label': 'real',
                'frames': frames,
                'masks': [],
                'landmarks': landmarks,
            }

    manipulated_path = os.path.join(dataset_path, 'manipulated_sequences')
    excluded_methods = {'FaceShifter', 'DeepFakeDetection'}
    if os.path.exists(manipulated_path):
        method_dirs = [
            d for d in os.listdir(manipulated_path)
            if os.path.isdir(os.path.join(manipulated_path, d)) and d not in excluded_methods
        ]
        for method in sorted(method_dirs):
            method_label = method_to_label.get(method, method)
            dataset_dict['FaceForensics++'][method_label] = {'train': {}, 'val': {}, 'test': {}}
            method_frames_path = os.path.join(manipulated_path, method, compression_level, 'frames')
            if not os.path.exists(method_frames_path):
                continue
            method_masks_path = os.path.join(manipulated_path, method, compression_level, 'masks')
            method_landmarks_path = os.path.join(manipulated_path, method, compression_level, 'landmarks')
            has_masks = os.path.exists(method_masks_path)
            has_landmarks = os.path.exists(method_landmarks_path)

            for video_name in tqdm(sorted(os.listdir(method_frames_path)), desc=f"FF++ {method}"):
                video_frames_dir = os.path.join(method_frames_path, video_name)
                if not os.path.isdir(video_frames_dir):
                    continue
                frames = collect_frames(video_frames_dir)
                if not frames:
                    continue
                masks = collect_masks(os.path.join(method_masks_path, video_name)) if has_masks else []
                landmarks = collect_landmarks(os.path.join(method_landmarks_path, video_name)) if has_landmarks else []
                frames, masks, landmarks = align_frames_masks_landmarks(frames, masks, landmarks)
                split = video_to_split.get(video_name, 'train')
                dataset_dict['FaceForensics++'][method_label][split][video_name] = {
                    'label': 'fake',
                    'frames': frames,
                    'masks': masks,
                    'landmarks': landmarks,
                }

    return dataset_dict


def process_celebdf(dataset_root_path, dataset_name='Celeb-DF-v2'):
    """Process Celeb-DF (v1 or v2) dataset."""
    dataset_path = find_dataset_path(dataset_root_path, dataset_name)
    test_videos = set()
    test_list_file = os.path.join(dataset_path, 'List_of_testing_videos.txt')
    if os.path.exists(test_list_file):
        with open(test_list_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    test_videos.add(parts[1])

    dataset_dict = {dataset_name: {}}
    folders = {
        'Celeb-real': ('CelebDF-real', 'real'),
        'YouTube-real': ('CelebDF-YouTube', 'real'),
        'Celeb-synthesis': ('CelebDF-fake', 'fake'),
    }

    for folder_name, (label, video_type) in folders.items():
        dataset_dict[dataset_name][label] = {'train': {}, 'val': {}, 'test': {}}
        frames_path = os.path.join(dataset_path, folder_name, 'frames')
        if not os.path.exists(frames_path):
            continue
        landmarks_path = os.path.join(dataset_path, folder_name, 'landmarks')
        masks_path = os.path.join(dataset_path, folder_name, 'masks')
        has_landmarks = os.path.exists(landmarks_path)
        has_masks = os.path.exists(masks_path)

        for video_dir in os.listdir(frames_path):
            video_frames_path = os.path.join(frames_path, video_dir)
            if not os.path.isdir(video_frames_path):
                continue
            frames = collect_frames(video_frames_path)
            if not frames:
                continue
            landmarks = collect_landmarks(os.path.join(landmarks_path, video_dir)) if has_landmarks else []
            masks = collect_masks(os.path.join(masks_path, video_dir)) if has_masks else []
            frames, masks, landmarks = align_frames_masks_landmarks(frames, masks, landmarks)

            split = 'test' if f"{folder_name}/{video_dir}.mp4" in test_videos else 'train'
            entry = {'label': video_type, 'frames': frames, 'masks': masks, 'landmarks': landmarks}
            dataset_dict[dataset_name][label][split][video_dir] = entry
            if split == 'test':
                dataset_dict[dataset_name][label]['val'][video_dir] = entry

    return dataset_dict


def process_wilddeepfake(dataset_root_path):
    """Process WildDeepfake dataset."""
    base_path = find_dataset_path(dataset_root_path, 'wild_deepfake')
    dataset_path = os.path.join(base_path, 'deepfake_in_the_wild')
    if not os.path.exists(dataset_path):
        dataset_path = base_path

    dataset_dict = {'WildDeepfake': {}}
    folders = {
        'fake_train': ('WildDF-fake', 'fake', 'train'),
        'fake_test': ('WildDF-fake', 'fake', 'test'),
        'real_train': ('WildDF-real', 'real', 'train'),
        'real_test': ('WildDF-real', 'real', 'test'),
    }

    for folder_name, (label, video_type, split) in folders.items():
        if label not in dataset_dict['WildDeepfake']:
            dataset_dict['WildDeepfake'][label] = {'train': {}, 'val': {}, 'test': {}}
        frames_path = os.path.join(dataset_path, folder_name, 'frames')
        if not os.path.exists(frames_path):
            continue
        landmarks_path = os.path.join(dataset_path, folder_name, 'landmarks')
        masks_path = os.path.join(dataset_path, folder_name, 'masks')
        has_landmarks = os.path.exists(landmarks_path)
        has_masks = os.path.exists(masks_path)

        for video_dir in tqdm(os.listdir(frames_path), desc=f"WildDF {folder_name}"):
            video_frames_path = os.path.join(frames_path, video_dir)
            if not os.path.isdir(video_frames_path):
                continue
            frames = collect_frames(video_frames_path)
            if not frames:
                continue
            landmarks = collect_landmarks(os.path.join(landmarks_path, video_dir)) if has_landmarks else []
            masks = collect_masks(os.path.join(masks_path, video_dir)) if has_masks else []
            frames, masks, landmarks = align_frames_masks_landmarks(frames, masks, landmarks)
            entry = {'label': video_type, 'frames': frames, 'masks': masks, 'landmarks': landmarks}
            dataset_dict['WildDeepfake'][label][split][video_dir] = entry
            if split == 'test':
                dataset_dict['WildDeepfake'][label]['val'][video_dir] = entry

    return dataset_dict


def parse_args():
    parser = argparse.ArgumentParser(description="Rearrange preprocessed dataset frames into JSON.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).parent / "config.yaml"))
    parser.add_argument("--dataset", type=str, default="all")
    parser.add_argument("--compression", type=str, default="c23")
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).parent / "dataset_json"))
    return parser.parse_args()


def main():
    args = parse_args()
    config = {}
    if os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}

    root_candidates = [
        config.get("preprocess", {}).get("dataset_root_path", {}).get("default"),
        config.get("rearrange", {}).get("dataset_root_path", {}).get("default"),
        "/home/tempadmin2/Desktop/CV/Advanced Topics in Computer Vision/DeepfakeImpact_Stage/datasets",
    ]
    dataset_root = next((p for p in root_candidates if p and os.path.exists(p)), root_candidates[-1])

    os.makedirs(args.output_dir, exist_ok=True)
    target = args.dataset.lower()

    generators = {
        "faceforensics++": ("FaceForensics++", lambda: process_faceforensics(dataset_root, args.compression)),
        "ff_c23": ("FaceForensics++", lambda: process_faceforensics(dataset_root, args.compression)),
        "celeb-df-v2": ("Celeb-DF-v2", lambda: process_celebdf(dataset_root, "Celeb-DF-v2")),
        "celeb_df_v2": ("Celeb-DF-v2", lambda: process_celebdf(dataset_root, "Celeb-DF-v2")),
        "wilddeepfake": ("WildDeepfake", lambda: process_wilddeepfake(dataset_root)),
        "wild_deepfake": ("WildDeepfake", lambda: process_wilddeepfake(dataset_root)),
    }

    if target == "all":
        selected = ["faceforensics++", "celeb_df_v2", "wild_deepfake"]
    elif target in generators:
        selected = [target]
    else:
        raise ValueError(f"Unsupported dataset '{args.dataset}'. Choose from 'all' or {list(generators.keys())}")

    for key in selected:
        out_name, fn = generators[key]
        data = fn()
        out_file = os.path.join(args.output_dir, f"{out_name}.json")
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
