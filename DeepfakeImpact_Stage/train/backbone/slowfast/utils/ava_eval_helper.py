# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
##############################################################################
#
# Based on:
# --------------------------------------------------------
# ActivityNet
# Copyright (c) 2015 ActivityNet
# Licensed under The MIT License
# [see https://github.com/activitynet/ActivityNet/blob/master/LICENSE for details]
# --------------------------------------------------------

"""Helper functions for AVA evaluation."""

from collections import defaultdict
import csv
import logging
import os
import pprint
import time

from fvcore.common.file_io import PathManager
import numpy as np

from slowfast.utils.ava_evaluation import (
    object_detection_evaluation,
    standard_fields,
)

logger = logging.getLogger(__name__)


def make_image_key(video_id, timestamp):
    """Returns a unique identifier for a video id & timestamp."""
    return f"{video_id},{int(timestamp):04d}"


def read_csv(csv_file, class_whitelist=None, load_score=False):
    """Loads boxes and class labels from a CSV file in the AVA format."""
    boxes = defaultdict(list)
    labels = defaultdict(list)
    scores = defaultdict(list)
    with PathManager.open(csv_file, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            assert len(row) in [7, 8], f"Wrong number of columns: {row}"
            image_key = make_image_key(row[0], row[1])
            x1, y1, x2, y2 = [float(n) for n in row[2:6]]
            action_id = int(row[6])
            if class_whitelist and action_id not in class_whitelist:
                continue
            score = float(row[7]) if load_score and len(row) >= 8 else 1.0
            boxes[image_key].append([y1, x1, y2, x2])
            labels[image_key].append(action_id)
            scores[image_key].append(score)
    return boxes, labels, scores


def read_exclusions(exclusions_file):
    """Reads a CSV file of excluded timestamps."""
    excluded = set()
    if exclusions_file:
        with PathManager.open(exclusions_file, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                assert len(row) == 2, f"Expected only 2 columns, got: {row}"
                excluded.add(make_image_key(row[0], row[1]))
    return excluded


def read_labelmap(labelmap_file):
    """Read label map and class ids."""
    labelmap = []
    class_ids = set()
    name = ""
    with PathManager.open(labelmap_file, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("name:"):
                parts = stripped.split('"')
                if len(parts) >= 2:
                    name = parts[1]
            elif stripped.startswith("id:") or stripped.startswith("label_id:"):
                class_id = int(stripped.split()[-1])
                labelmap.append({"id": class_id, "name": name})
                class_ids.add(class_id)
    return labelmap, class_ids


def evaluate_ava_from_files(labelmap, groundtruth, detections, exclusions):
    """Run AVA evaluation given annotation/prediction files."""
    categories, class_whitelist = read_labelmap(labelmap)
    excluded_keys = read_exclusions(exclusions)
    gt = read_csv(groundtruth, class_whitelist, load_score=False)
    dets = read_csv(detections, class_whitelist, load_score=True)
    return run_evaluation(categories, gt, dets, excluded_keys)


def evaluate_ava(
    preds,
    original_boxes,
    metadata,
    excluded_keys,
    class_whitelist,
    categories,
    groundtruth=None,
    video_idx_to_name=None,
    name="latest",
):
    """Run AVA evaluation given numpy arrays."""
    eval_start = time.time()

    detections = get_ava_eval_data(
        preds,
        original_boxes,
        metadata,
        class_whitelist,
        video_idx_to_name=video_idx_to_name,
    )

    gt_count = len(groundtruth[0]) if groundtruth is not None else 0
    logger.info("Evaluating with %d unique GT frames.", gt_count)
    logger.info("Evaluating with %d unique detection frames.", len(detections[0]))

    write_results(detections, f"detections_{name}.csv")
    if groundtruth is not None:
        write_results(groundtruth, f"groundtruth_{name}.csv")

    results = run_evaluation(categories, groundtruth, detections, excluded_keys)

    logger.info("AVA eval done in %f seconds.", time.time() - eval_start)
    return results.get("PascalBoxes_Precision/mAP@0.5IOU", 0.0)


def run_evaluation(
    categories, groundtruth, detections, excluded_keys, verbose=True
):
    """AVA evaluation main logic."""
    pascal_evaluator = object_detection_evaluation.PascalDetectionEvaluator(
        categories
    )

    if groundtruth is not None:
        gt_boxes, gt_labels, _ = groundtruth
        for image_key, box_list in gt_boxes.items():
            if image_key in excluded_keys:
                logger.info(
                    "Found excluded timestamp in ground truth: %s. It will be ignored.",
                    image_key,
                )
                continue
            pascal_evaluator.add_single_ground_truth_image_info(
                image_key,
                {
                    standard_fields.InputDataFields.groundtruth_boxes: np.array(
                        box_list, dtype=float
                    ),
                    standard_fields.InputDataFields.groundtruth_classes: np.array(
                        gt_labels[image_key], dtype=int
                    ),
                    standard_fields.InputDataFields.groundtruth_difficult: np.zeros(
                        len(box_list), dtype=bool
                    ),
                },
            )

    det_boxes, det_labels, det_scores = detections
    for image_key, box_list in det_boxes.items():
        if image_key in excluded_keys:
            logger.info(
                "Found excluded timestamp in detections: %s. It will be ignored.",
                image_key,
            )
            continue
        pascal_evaluator.add_single_detected_image_info(
            image_key,
            {
                standard_fields.DetectionResultFields.detection_boxes: np.array(
                    box_list, dtype=float
                ),
                standard_fields.DetectionResultFields.detection_classes: np.array(
                    det_labels[image_key], dtype=int
                ),
                standard_fields.DetectionResultFields.detection_scores: np.array(
                    det_scores[image_key], dtype=float
                ),
            },
        )

    metrics = pascal_evaluator.evaluate()
    if verbose:
        pprint.pprint(metrics, indent=2)
    return metrics


def get_ava_eval_data(
    scores,
    boxes,
    metadata,
    class_whitelist,
    verbose=False,
    video_idx_to_name=None,
):
    """Convert model predictions into AVA evaluation dictionaries."""
    out_scores = defaultdict(list)
    out_labels = defaultdict(list)
    out_boxes = defaultdict(list)

    for i in range(scores.shape[0]):
        video_idx = int(np.round(metadata[i][0]))
        sec = int(np.round(metadata[i][1]))

        if video_idx_to_name is not None:
            video = video_idx_to_name[video_idx]
        else:
            video = str(video_idx)

        key = make_image_key(video, sec)
        batch_box = boxes[i].tolist()
        # batch_box layout: [batch_idx, x1, y1, x2, y2] -> reorder to [batch_idx, y1, x1, y2, x2]
        reordered = [batch_box[j] for j in [0, 2, 1, 4, 3]]

        one_scores = scores[i].tolist()
        for cls_idx, score in enumerate(one_scores):
            action_id = cls_idx + 1
            if class_whitelist is None or action_id in class_whitelist:
                out_scores[key].append(score)
                out_labels[key].append(action_id)
                out_boxes[key].append(reordered[1:])

    return out_boxes, out_labels, out_scores


def write_results(detections, filename):
    """Write prediction results into AVA CSV format."""
    start = time.time()
    parent_dir = os.path.dirname(os.path.abspath(filename))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    boxes, labels, scores = detections
    with PathManager.open(filename, "w") as f:
        for key in boxes.keys():
            for box, label, score in zip(boxes[key], labels[key], scores[key]):
                # box is stored as [y1, x1, y2, x2]; AVA CSV expects x1, y1, x2, y2
                f.write(
                    f"{key},{box[1]:.03f},{box[0]:.03f},{box[3]:.03f},{box[2]:.03f},{label},{score:.04f}\n"
                )

    logger.info("AVA results wrote to %s in %.2f seconds.", filename, time.time() - start)
