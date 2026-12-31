"""
LSDA Dataset - Latent Space Data Augmentation for Deepfake Detection.

LSDA requires a special data organization during training:
- Data is organized in groups of 5 videos: 1 real + 4 fake (one per manipulation method)
- Each group shares the same target identity (same video ID)
- Within each group, one frame is randomly selected from each video
- The label for each video within a group is its domain ID:
  0=real, 1=Deepfakes, 2=Face2Face, 3=FaceSwap, 4=NeuralTextures

At test/inference time, standard frame-level evaluation is used.

Key features:
- Training: returns grouped data (num_groups, 5, C, H, W) with domain labels
- Testing: returns individual frames (C, H, W) with binary labels
- Custom collate_fn to reshape flat batch into grouped format
- Custom sampler to ensure each batch contains complete groups
"""

import os
import json
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
from typing import Dict, Any, List, Optional


class LSDAGroupSampler(Sampler):
    """
    Custom sampler for LSDA that samples complete groups.
    
    Each group consists of videos_per_group videos (1 real + N fake methods).
    Each video has num_frames frames. The sampler selects a random frame index
    for each group, and returns all video frames at that index.
    
    This ensures the DataLoader receives data organized in complete groups.
    """
    def __init__(self, num_groups, num_frames_per_vid, videos_per_group=5, batch_size=10):
        self.num_groups = num_groups
        self.num_frames_per_vid = num_frames_per_vid
        self.videos_per_group = videos_per_group
        self.batch_size = batch_size
        assert self.batch_size % self.videos_per_group == 0, \
            "Batch size should be a multiple of videos_per_group."
        self.groups_per_batch = self.batch_size // self.videos_per_group

    def __iter__(self):
        group_indices = list(range(self.num_groups))
        random.shuffle(group_indices)

        # For each batch
        for i in range(0, len(group_indices), self.groups_per_batch):
            selected_groups = group_indices[i:i+self.groups_per_batch]
            
            # For each group
            for group in selected_groups:
                frame_idx = random.randint(0, self.num_frames_per_vid - 1)
                
                # Return the frame for each video in this group using the same frame_idx
                for video_offset in range(self.videos_per_group):
                    yield group * self.videos_per_group * self.num_frames_per_vid + \
                          video_offset * self.num_frames_per_vid + frame_idx

    def __len__(self):
        return self.num_groups * self.videos_per_group


class LSDADataset(Dataset):
    """
    Dataset for LSDA method.
    
    Training mode:
        Organizes data in groups of (1 real + N fake methods).
        Returns individual frame samples that are collated into groups by collate_fn.
        N is determined dynamically from the dataset's manipulation methods.
        
    Test/Val mode:
        Returns individual frames for standard frame-level evaluation.
        Uses BaseDataset-like logic for loading from JSON.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize LSDA dataset.
        
        Args:
            config: Configuration dictionary
            mode: 'train', 'val', or 'test'
            transform: Transform to apply to images
            sampler: Frame sampler (not used; LSDA has its own sampling)
        """
        super().__init__()
        self.config = config
        self.mode = mode
        self.transform = transform
        
        # Get dataset config
        dataset_config = config['dataset']
        self.json_path = dataset_config['json_path']
        self.dataset_name = dataset_config.get('name', 'FaceForensics++')
        self.resolution = dataset_config.get('resolution', 256)
        
        # LSDA-specific config
        lsda_config = config.get('model', {})
        self.num_frames = lsda_config.get('num_frames_per_vid', 32)
        
        # Load JSON data
        self.data = self._load_json()
        
        # Dynamically detect real/fake keys from JSON
        self._detect_real_fake_keys()
        
        # Set videos_per_group based on actual fake methods
        self.videos_per_group = 1 + len(self.fake_methods)  # 1 real + N fake
        self.forgery_num = len(self.fake_methods)
        
        if mode == 'train':
            self._build_training_data()
        else:
            self._build_test_data()
    
    def _load_json(self) -> Dict:
        """Load dataset JSON file."""
        json_file_path = os.path.join(self.json_path, self.dataset_name + '.json')
        if not os.path.exists(json_file_path):
            raise FileNotFoundError(f"JSON file not found: {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if self.dataset_name not in data:
            raise ValueError(f"Dataset '{self.dataset_name}' not found in JSON")
        
        return data[self.dataset_name]
    
    def _detect_real_fake_keys(self):
        """
        Dynamically detect real and fake method keys from the JSON data.
        Uses label field from the first video entry in each method to classify.
        Also respects manipulation_methods from config if provided.
        """
        configured_methods = self.config['dataset'].get('manipulation_methods', None)
        
        self.real_keys = []
        all_fake_keys = []  # all fake keys in JSON
        self.fake_methods = []
        self.domain_labels = {}
        
        for method_key in self.data.keys():
            # Check the label of the first video in any available split
            is_real = False
            for split in ['train', 'val', 'test']:
                split_data = self.data[method_key].get(split, {})
                if split_data:
                    first_vid = next(iter(split_data.values()))
                    if first_vid.get('label', '').lower() == 'real':
                        is_real = True
                    break
            
            if is_real:
                self.real_keys.append(method_key)
            else:
                all_fake_keys.append(method_key)
                # Only include if it matches configured manipulation_methods (or no filter set)
                if configured_methods is None or method_key in configured_methods:
                    self.fake_methods.append(method_key)
        
        # Fallback: if configured_methods didn't match any fake key, use all detected fakes
        if not self.fake_methods and all_fake_keys:
            print(f"[LSDA] WARNING: configured manipulation_methods {configured_methods} "
                  f"not found in dataset. Using auto-detected fake keys: {sorted(all_fake_keys)}")
            self.fake_methods = list(all_fake_keys)
        
        # Sort for deterministic ordering
        self.real_keys.sort()
        self.fake_methods.sort()
        
        # Build domain label mapping: 0 = real, 1..N = fake methods
        self.domain_labels['real'] = 0
        for i, fm in enumerate(self.fake_methods):
            self.domain_labels[fm] = i + 1
        
        print(f"[LSDA] Dataset: {self.dataset_name}")
        print(f"[LSDA] Real keys: {self.real_keys}")
        print(f"[LSDA] Fake methods ({len(self.fake_methods)}): {self.fake_methods}")
        print(f"[LSDA] Domain labels: {self.domain_labels}")
    
    def _is_ff_dataset(self):
        """Check if this is a FaceForensics++ dataset with identity-matched naming."""
        return self.dataset_name == 'FaceForensics++'
    
    def _build_training_data(self):
        """
        Build training data organized in groups.
        
        Each group: 1 real video + N fake videos.
        - For FF++: real-fake matching by identity (fake_id starts with real_id + '_')
        - For other datasets: random pairing of real and fake videos
        
        Data is stored as a flat list for the custom sampler to index.
        """
        # Collect all real videos across all real keys
        all_real_videos = []  # list of (vid_id, vid_info)
        for real_key in self.real_keys:
            real_split_data = self.data.get(real_key, {}).get(self.mode, {})
            for vid_id, vid_info in sorted(real_split_data.items()):
                if vid_info['frames']:
                    all_real_videos.append((vid_id, vid_info))
        
        # Collect all fake videos per method
        all_fake_videos = {}  # method -> list of (vid_id, vid_info)
        for fake_method in self.fake_methods:
            method_data = self.data.get(fake_method, {}).get(self.mode, {})
            vids = [(vid_id, vid_info) for vid_id, vid_info in sorted(method_data.items())
                    if vid_info['frames']]
            all_fake_videos[fake_method] = vids
        
        self.groups = []
        self.img_lines = []
        
        if self._is_ff_dataset():
            self._build_groups_ff(all_real_videos, all_fake_videos)
        else:
            self._build_groups_random(all_real_videos, all_fake_videos)
        
        self.num_groups = len(self.groups)
        expected_len = self.num_groups * self.videos_per_group * self.num_frames
        assert len(self.img_lines) == expected_len, \
            f"Expected {expected_len} entries, got {len(self.img_lines)}"
        
        print(f"[LSDA-TRAIN] {self.num_groups} groups, {self.videos_per_group} videos/group, "
              f"{self.num_frames} frames/video, {len(self.img_lines)} total entries")
    
    def _build_groups_ff(self, all_real_videos, all_fake_videos):
        """
        Build groups for FaceForensics++ using identity-based real-fake matching.
        Fake video ID starts with real_video_id + '_'.
        """
        for real_vid_id, real_vid_info in all_real_videos:
            real_frames = real_vid_info['frames']
            
            group_videos = {}
            all_methods_found = True
            
            for fake_method in self.fake_methods:
                matching_fake = None
                for fake_vid_id, fake_vid_info in all_fake_videos.get(fake_method, []):
                    if fake_vid_id.startswith(real_vid_id + '_'):
                        matching_fake = (fake_vid_id, fake_vid_info)
                        break
                
                if matching_fake is None or len(matching_fake[1]['frames']) == 0:
                    all_methods_found = False
                    break
                
                group_videos[fake_method] = matching_fake
            
            if not all_methods_found:
                continue
            
            self._add_group(real_vid_id, real_frames, group_videos)
    
    def _build_groups_random(self, all_real_videos, all_fake_videos):
        """
        Build groups by randomly pairing real videos with fake videos.
        Used for datasets without identity-based real-fake correspondence
        (CelebDF, DFDCP, WildDeepfake, UADFV, etc.).
        """
        # Determine max number of groups we can create
        min_fake_count = min(
            (len(vids) for vids in all_fake_videos.values()),
            default=0
        )
        max_groups = min(len(all_real_videos), min_fake_count)
        
        if max_groups == 0:
            print(f"[LSDA-TRAIN] WARNING: Cannot form groups. "
                  f"Real videos: {len(all_real_videos)}, "
                  f"Fake videos per method: {{{', '.join(f'{k}: {len(v)}' for k, v in all_fake_videos.items())}}}")
            return
        
        # Shuffle for random pairing
        random.shuffle(all_real_videos)
        shuffled_fakes = {}
        for fm in self.fake_methods:
            fakes = list(all_fake_videos[fm])
            random.shuffle(fakes)
            shuffled_fakes[fm] = fakes
        
        for group_idx in range(max_groups):
            real_vid_id, real_vid_info = all_real_videos[group_idx]
            real_frames = real_vid_info['frames']
            
            group_videos = {}
            for fake_method in self.fake_methods:
                fake_vid_id, fake_vid_info = shuffled_fakes[fake_method][group_idx]
                group_videos[fake_method] = (fake_vid_id, fake_vid_info)
            
            self._add_group(real_vid_id, real_frames, group_videos)
    
    def _add_group(self, real_vid_id, real_frames, group_videos):
        """
        Add one group (1 real + N fake) to self.groups and self.img_lines.
        """
        group_entry = {
            'real_vid': real_vid_id,
            'real_frames': real_frames,
        }
        for fm in self.fake_methods:
            group_entry[fm] = {
                'vid': group_videos[fm][0],
                'frames': group_videos[fm][1]['frames'],
            }
        self.groups.append(group_entry)
        
        # Real video frames
        sampled_real = self._sample_frames(real_frames, self.num_frames)
        for frame_path in sampled_real:
            self.img_lines.append({
                'frame_path': frame_path,
                'domain_label': self.domain_labels['real'],
            })
        
        # Fake video frames for each method
        for fake_method in self.fake_methods:
            fake_frames = group_videos[fake_method][1]['frames']
            sampled_fake = self._sample_frames(fake_frames, self.num_frames)
            for frame_path in sampled_fake:
                self.img_lines.append({
                    'frame_path': frame_path,
                    'domain_label': self.domain_labels[fake_method],
                })
    
    def _build_test_data(self):
        """Build test/val data as individual frames (standard frame-level)."""
        self.frame_list = []
        
        # Use auto-detected fake methods (already filtered by config in _detect_real_fake_keys)
        manipulation_methods = self.fake_methods
        
        for method in manipulation_methods:
            if method not in self.data:
                continue
            method_data = self.data[method].get(self.mode, {})
            for vid_name, vid_info in method_data.items():
                label = 1 if vid_info['label'] == 'fake' else 0
                for frame_path in vid_info['frames']:
                    self.frame_list.append({
                        'frame_path': frame_path,
                        'label': label,
                        'video_name': vid_name,
                        'method': method,
                    })
        
        # Include real videos
        include_real = self.config['dataset'].get('include_real', True)
        if include_real:
            # Auto-detect real methods
            for method in self.data.keys():
                if method in manipulation_methods:
                    continue
                if self.mode not in self.data[method]:
                    continue
                method_data = self.data[method][self.mode]
                if not method_data:
                    continue
                first_vid = next(iter(method_data.values()))
                if first_vid.get('label', '').lower() == 'real':
                    for vid_name, vid_info in method_data.items():
                        # Sample frames for test
                        num_test_frames = self.config['dataset'].get('num_frames', 32)
                        frames = vid_info['frames']
                        if len(frames) > num_test_frames:
                            indices = np.linspace(0, len(frames) - 1, num_test_frames, dtype=int)
                            frames = [frames[i] for i in indices]
                        for frame_path in frames:
                            self.frame_list.append({
                                'frame_path': frame_path,
                                'label': 0,
                                'video_name': vid_name,
                                'method': method,
                            })
        
        print(f"[LSDA-{self.mode.upper()}] {len(self.frame_list)} frames")
    
    def _sample_frames(self, frames: List[str], num_frames: int) -> List[str]:
        """Sample exactly num_frames from a list of frame paths."""
        if len(frames) >= num_frames:
            indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
            return [frames[i] for i in indices]
        else:
            # Repeat last frame to fill
            return frames + [frames[-1]] * (num_frames - len(frames))
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Load an image from disk."""
        try:
            img = Image.open(image_path).convert('RGB')
            return img
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return Image.new('RGB', (self.resolution, self.resolution), (0, 0, 0))
    
    def __len__(self) -> int:
        if self.mode == 'train':
            return len(self.img_lines)
        else:
            return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.mode == 'train':
            return self._getitem_train(index)
        else:
            return self._getitem_test(index)
    
    def _getitem_train(self, index: int) -> Dict[str, Any]:
        """Get a training sample (single frame from a group)."""
        entry = self.img_lines[index]
        
        img = self._load_image(entry['frame_path'])
        
        # Apply transform
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': img,
            'label': entry['domain_label'],
        }
    
    def _getitem_test(self, index: int) -> Dict[str, Any]:
        """Get a test/val sample (individual frame)."""
        entry = self.frame_list[index]
        
        img = self._load_image(entry['frame_path'])
        
        # Apply transform
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': img,
            'label': entry['label'],
            'video_name': entry['video_name'],
            'method': entry['method'],
        }
    
    @staticmethod
    def collate_fn(batch):
        """
        Custom collate function for LSDA training.
        
        Reshapes flat batch of individual frames into grouped format:
        (batch_size,) -> (num_groups, videos_per_group, C, H, W)
        
        Dynamically infers videos_per_group from the domain labels.
        Each group should have consecutive domain labels {0, 1, ..., N}.
        """
        images = torch.stack([item['image'] for item in batch], dim=0)
        labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
        
        bs, c, h, w = images.shape
        
        # Infer videos_per_group from unique domain labels in the batch
        unique_domains = set(labels.numpy().tolist())
        videos_per_group = len(unique_domains)
        num_groups = bs // videos_per_group
        
        # Reshape to group dimension
        images_grouped = images.view(num_groups, videos_per_group, c, h, w)
        labels_grouped = labels.view(num_groups, videos_per_group)
        
        expected_labels = set(range(videos_per_group))
        
        # Filter valid groups
        valid_indices = []
        for i, group in enumerate(labels_grouped):
            if set(group.numpy().tolist()) == expected_labels:
                valid_indices.append(i)
        
        if valid_indices:
            images_grouped = images_grouped[valid_indices]
            labels_grouped = labels_grouped[valid_indices]
        else:
            raise ValueError(
                f"No valid groups found in this batch. "
                f"Expected labels {expected_labels}, got unique labels {unique_domains}."
            )
        
        return {'image': images_grouped, 'label': labels_grouped}
