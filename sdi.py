import math

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms


DEFAULT_TAU_LOW = 0.35
DEFAULT_TAU_HIGH = 0.65


def select_scale(width, height, quality, low=DEFAULT_TAU_LOW, high=DEFAULT_TAU_HIGH):
    if max(width, height) < 64 or quality < low:
        return "S1"
    return "S3" if quality > high else "S2"


def quality_score(rgb, weights):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    probabilities = np.bincount(gray.ravel(), minlength=256) / gray.size
    nonzero = probabilities[probabilities > 0]
    resolution = min(1.0, max(gray.shape) / 224)
    clarity = min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 500)
    entropy = -np.sum(nonzero * np.log2(nonzero)) / 8
    return float(np.dot(weights, (resolution, clarity, entropy)))


class Oracles:
    def __init__(self, yolo_path, sam_path, device, half):
        self.yolo_path = yolo_path
        self.sam_path = sam_path
        self.device = device
        self.half = half
        self.detector = None
        self.predictor = None

    def detect(self, rgb):
        from ultralytics import YOLO

        if self.detector is None:
            self.detector = YOLO(str(self.yolo_path))
        result = self.detector.predict(
            Image.fromarray(rgb), conf=0.25, device=self.device, half=self.half,
            verbose=False,
        )[0]
        boxes = result.boxes
        bounds = boxes.xyxy
        valid = (bounds[:, 2] > bounds[:, 0]) & (bounds[:, 3] > bounds[:, 1])
        if not valid.any():
            return None
        return bounds[boxes.conf.masked_fill(~valid, -math.inf).argmax()].cpu().numpy()

    def segment(self, rgb, box):
        from segment_anything import SamPredictor, sam_model_registry
        from segment_anything.utils.amg import build_point_grid

        if self.predictor is None:
            model = sam_model_registry["vit_h"](checkpoint=str(self.sam_path))
            self.predictor = SamPredictor(model.eval().to(self.device))
        predictor = self.predictor
        height, width = rgb.shape[:2]
        with torch.autocast(self.device.type, enabled=self.half, dtype=torch.float16):
            predictor.set_image(rgb)
            if box is not None:
                masks, _, _ = predictor.predict(box=box, multimask_output=False)
                return masks[0] if masks[0].any() else None

            frame = np.array([[0, 0, width, height]])
            frame = predictor.transform.apply_boxes(frame, (height, width))
            frame = torch.as_tensor(frame, dtype=torch.float32, device=self.device)
            grid = build_point_grid(32) * [width, height]
            grid = predictor.transform.apply_coords(grid, (height, width))
            points = torch.as_tensor(grid, dtype=torch.float32, device=self.device)
            best_score, best_mask = -math.inf, None
            for batch in points.split(16):
                labels = torch.ones((len(batch), 1), dtype=torch.int64, device=self.device)
                masks, scores, _ = predictor.predict_torch(
                    batch[:, None, :], labels, frame.expand(len(batch), -1),
                    multimask_output=False,
                )
                scores = scores[:, 0].masked_fill(~masks[:, 0].flatten(1).any(1), -math.inf)
                index = scores.argmax()
                score = scores[index].item()
                if score > best_score:
                    best_score, best_mask = score, masks[index, 0].cpu().numpy()
            return best_mask

    @torch.inference_mode()
    def spatial_cue(self, rgb, scale):
        box = None
        if scale in ("S1", "S3"):
            box = self.detect(rgb)
            if scale == "S1" or box is None:
                return box, None
        return None, self.segment(rgb, box)


def crop_region(image, box=None, mask=None):
    if mask is not None:
        mask_area = np.count_nonzero(mask)
        if mask_area == 0:
            raise ValueError("An empty mask is an oracle miss")
    for _ in range(32):
        top, left, h, w = transforms.RandomResizedCrop.get_params(
            image, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)
        )
        right, bottom = left + w, top + h
        if box is not None:
            cx, cy = left + w / 2, top + h / 2
            if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
                continue
        if mask is not None and 2 * np.count_nonzero(mask[top:bottom, left:right]) < mask_area:
            continue
        return left, top, right, bottom
    if mask is not None:
        x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
        return x, y, x + w, y + h
    return tuple(map(float, box))


JITTER = transforms.RandomApply([transforms.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8)
GRAYSCALE = transforms.RandomGrayscale(p=0.2)
FLIP = transforms.RandomHorizontalFlip(p=0.5)


def augmented_view(image, region):
    cropped = image.resize(image.size, Image.Resampling.BILINEAR, box=region)
    view = GRAYSCALE(JITTER(cropped))
    if torch.rand(()).item() < 0.5:
        radius = torch.empty(()).uniform_(0.1, 2.0).item()
        view = view.filter(ImageFilter.GaussianBlur(radius))
    return FLIP(view)
