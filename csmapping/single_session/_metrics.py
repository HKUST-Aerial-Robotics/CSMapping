"""The Table III segmentation metrics and dilation convention.

Adapted from VectorMapMerge (80897e6).
"""

import cv2
import numpy as np


def compute_iou(gt, pred, kernel_shape):
    kernel = np.ones(kernel_shape, np.uint8)
    gt = cv2.dilate(gt, kernel)
    pred = cv2.dilate(pred, kernel)
    intersection = np.logical_and(gt, pred)
    union = np.logical_or(gt, pred)
    iou = np.sum(intersection) / (np.sum(union) + 1e-6)
    return iou * 100


def compute_precision(gt, pred, kernel_shape):
    kernel = np.ones(kernel_shape, np.uint8)
    gt = cv2.dilate(gt, kernel)
    # pred = cv2.dilate(pred, kernel)
    intersection = np.logical_and(gt, pred)
    precision = np.sum(intersection) / (np.sum(pred) + 1e-6)
    return precision * 100


def compute_recall(gt, pred, kernel_shape):
    kernel = np.ones(kernel_shape, np.uint8)
    # gt = cv2.dilate(gt, kernel)
    pred = cv2.dilate(pred, kernel)
    intersection = np.logical_and(gt, pred)
    recall = np.sum(intersection) / (np.sum(gt) + 1e-6)
    return recall * 100


def evaluate_segmentation(
    cls_gen_image: np.ndarray,
    cls_gt_image: np.ndarray,
    kernel_size: int,
):
    kernel_shape = (kernel_size, kernel_size)
    cls_gt_image = cls_gt_image.astype(np.uint8)
    cls_gen_image = cls_gen_image.astype(np.uint8)
    iou = compute_iou(cls_gt_image, cls_gen_image, kernel_shape)
    precision = compute_precision(cls_gt_image, cls_gen_image, kernel_shape)
    recall = compute_recall(cls_gt_image, cls_gen_image, kernel_shape)
    # f1 = compute_f1(cls_gt_image, cls_gen_image, kernel_shape)
    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        # "f1": f1,
    }
