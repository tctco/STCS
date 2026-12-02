"""Rotated appearance crops from the STCS benchmark."""

import cv2
import numpy as np

from .tracking import geometry, padded_box


def appearance_crop(image, detection):
    x1, y1, x2, y2 = padded_box(detection.box, detection.mask.shape)
    image = image[y1:y2, x1:x2]
    mask = detection.mask[y1:y2, x1:x2]
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    if min(rect[1]) < 1:
        return np.where(mask[..., None], image, 255)
    pose, _ = geometry(detection)
    pose = pose - np.array([x1, y1])
    cropped_image, _ = crop_min_area_rect(image, rect, pose, False)
    cropped_mask, _ = crop_min_area_rect(mask, rect, pose, True)
    return np.where(cropped_mask[..., None], cropped_image, 255)


def get_shift(h, w, center, angle) -> tuple[np.ndarray, np.ndarray]:
    vec = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]).T
    R = cv2.getRotationMatrix2D(center, angle, 1)
    rotated = R @ vec
    shift = abs(rotated.min(axis=1)).round().astype(int)
    rotated += shift[:, None]
    newsize = rotated.max(axis=1).round().astype(int)
    return shift, newsize


def add_homo_coord_kpts(points: np.ndarray) -> np.ndarray:
    return np.hstack([points, np.ones((points.shape[0], 1))])


def crop_min_area_rect(img, rect, pose, ismask: bool, upper_kpt_index: int = 0, lower_kpt_index: int = 1):
    """Crop a rotated rectangle from an image with pose info."""
    # Get center, size, and angle from rect
    center, size, theta = rect
    # Convert to int
    center, size = list(map(int, center)), list(map(int, size))
    shift, newsize = get_shift(img.shape[0], img.shape[1], center, theta)
    padlist = [(shift[1], 0), (shift[0], 0), (0, 0)]
    pad_val = 255
    if ismask:
        padlist = padlist[:2]
        pad_val = 0
    padded_img = np.pad(img, padlist, mode="constant", constant_values=pad_val)
    center[0] += shift[0].item()
    center[1] += shift[1].item()
    R = cv2.getRotationMatrix2D(center, theta, 1)
    shifted_pose = pose + shift.reshape((1, 2))
    homogeneous_pose = add_homo_coord_kpts(shifted_pose)
    rotated_pose = (R @ homogeneous_pose.T).T
    rotated_pose[pose < 0] = 0
    rotated_img = cv2.warpAffine(
        padded_img,
        R,
        newsize,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=pad_val,
    )
    left_upper_corner = np.array(center) - np.array(size) // 2
    rotated_pose -= left_upper_corner
    out = cv2.getRectSubPix(rotated_img, size, center)
    center = np.array([out.shape[1], out.shape[0]]) / 2
    if size[0] > size[1]:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
        rotated_pose = rotated_pose[:, ::-1]
        rotated_pose[:, 0] = out.shape[1] - rotated_pose[:, 0]
    if rotated_pose[0, 1] >= 0 and rotated_pose[upper_kpt_index, 1] > rotated_pose[lower_kpt_index, 1]:
        out = cv2.rotate(out, cv2.ROTATE_180)
        R = cv2.getRotationMatrix2D(center, 180, 1)
        rotated_pose = (R @ (add_homo_coord_kpts(rotated_pose).T)).T
    return out, rotated_pose
