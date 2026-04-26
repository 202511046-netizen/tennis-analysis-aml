from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision import models


class CourtLineDetector:
    """
    Predict 14 tennis-court keypoints from a frame and draw a court overlay.
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = Path(model_path)
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

        self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 14 * 2)
        state = torch.load(self.model_path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> np.ndarray:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        outputs = self.model(image_tensor)
        keypoints = outputs.squeeze().detach().cpu().numpy().astype(np.float32)

        original_h, original_w = image.shape[:2]
        keypoints[::2] *= original_w / 224.0
        keypoints[1::2] *= original_h / 224.0
        return keypoints.reshape(-1, 2)

    def draw(self, image: np.ndarray, keypoints: np.ndarray,
             line_color=(40, 255, 255), glow_color=(0, 120, 255)) -> np.ndarray:
        out = image.copy()
        overlay = image.copy()

        def _stroke(p1, p2):
            cv2.line(overlay, p1, p2, glow_color, 8, cv2.LINE_AA)
            cv2.line(out, p1, p2, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.line(out, p1, p2, line_color, 2, cv2.LINE_AA)

        pts = np.round(keypoints).astype(np.int32)
        line_pairs = [
            (0, 1), (2, 3), (0, 2), (1, 3),
            (4, 5), (6, 7), (4, 6), (5, 7),
            (8, 9), (10, 11),
            (12, 13),
        ]
        for i, j in line_pairs:
            if i >= len(pts) or j >= len(pts):
                continue
            _stroke(tuple(pts[i]), tuple(pts[j]))

        if len(pts) >= 12:
            far_mid = tuple(np.round((pts[8].astype(np.float32) + pts[9].astype(np.float32)) / 2.0).astype(np.int32))
            near_mid = tuple(np.round((pts[10].astype(np.float32) + pts[11].astype(np.float32)) / 2.0).astype(np.int32))
            _stroke(far_mid, near_mid)

        for idx, (x, y) in enumerate(pts):
            cv2.circle(overlay, (x, y), 8, glow_color, -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), 3, line_color, -1, cv2.LINE_AA)

        out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0)
        return out
