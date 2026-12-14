"""
Export an Ultralytics YOLO detector (e.g. the snack + mouth YOLO11s of hand-object-interaction-tracking) for
actors/object_tracker.py. Needs ultralytics and onnx (the fes env has no ultralytics):

    python export_yolo_onnx.py --weights runs_yolo/yolo11s_mouth/weights/last.pt --frame-size 960 720 --batch 4 \
        [--out models/objects/yolo11s_mouth_960x720_b4.onnx] [--check-video some_960x720.mp4]

The graph takes B uint8 RGB frames (B, H, W, 3) and returns (B, 4 + C, N): box centre x, y, w, h in frame pixels and one
score per class, no NMS inside (TensorRT can take it; NMS is dlc_rtmpose_onnx.yolo_nms). Preprocessing is Ultralytics'
letterbox for video frames: the long side resized to the training imgsz, then grey (114) padding to a multiple of 32
split over both sides. <out>.json keeps the class names, imgsz, frame size and batch. --check-video compares the wrapped
model with Ultralytics' own predict on frames of a video before exporting.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

FES = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--frame-size', type=int, nargs=2, default=[960, 720], metavar=('W', 'H'))
ap.add_argument('--batch', type=int, default=1, help='frames per call = number of cameras')
ap.add_argument('--out')
ap.add_argument('--check-video')
a = ap.parse_args()


class Letterboxed(torch.nn.Module):
    """uint8 RGB (B, H, W, 3) -> the detector's (B, 4 + C, N) with boxes in frame pixels."""

    def __init__(self, model, frame_size, imgsz, stride=32):
        super().__init__()
        self.model = model
        w, h = frame_size
        self.scale = imgsz / max(w, h)
        self.size = (round(h * self.scale), round(w * self.scale))
        ph, pw = -self.size[0] % stride, -self.size[1] % stride
        self.top, self.left = ph // 2, pw // 2
        self.pad = (self.left, pw - self.left, self.top, ph - self.top)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).float() / 255
        if self.scale != 1:
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        y = self.model(F.pad(x, self.pad, value=114 / 255))
        xy = (y[:, :2] - torch.tensor([[[self.left], [self.top]]], dtype=y.dtype)) / self.scale
        return torch.cat([xy, y[:, 2:4] / self.scale, y[:, 4:]], 1)


def check(net, yolo, video, frame_size, n=20):
    """Box centres of the wrapped model (+ per-class NMS) vs Ultralytics predict on n frames: max distance in px."""
    import cv2
    import numpy as np
    from torchvision.ops import batched_nms
    cap, worst = cv2.VideoCapture(video), 0.0
    for _ in range(n):
        bgr = cap.read()[1]
        if bgr.shape[1::-1] != tuple(frame_size):
            raise ValueError(f'video frames {bgr.shape[1::-1]} != --frame-size {frame_size}')
        ref = yolo.predict(bgr, conf=0.25, imgsz=yolo.overrides['imgsz'], verbose=False)[0].boxes
        with torch.no_grad():
            y = net(torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))[None])[0]
        score, cls = y[4:].max(0)
        keep = score >= 0.25
        b = y[:4, keep].T
        xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        k = batched_nms(xyxy, score[keep], cls[keep], 0.7)
        ours, theirs = b[k, :2].numpy(), ref.xywh[:, :2].cpu().numpy()
        if len(ours) != len(theirs):
            print(f'  {len(ours)} boxes vs Ultralytics {len(theirs)}')
        if len(ours) and len(theirs):
            d = np.linalg.norm(ours[:, None] - theirs[None], axis=2)
            worst = max(worst, float(d.min(1).max()))
    print(f'check: largest box-centre difference to Ultralytics over {n} frames: {worst:.2f} px')


from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

yolo = YOLO(a.weights)
imgsz = int(yolo.overrides['imgsz'])
model = yolo.model.float().fuse().eval()
for m in model.modules():
    if isinstance(m, Detect):
        m.export, m.format, m.dynamic = True, 'onnx', False
names = [model.names[i] for i in range(len(model.names))]
net = Letterboxed(model, a.frame_size, imgsz).eval()
if a.check_video:
    check(net, yolo, a.check_video, a.frame_size)

w, h = a.frame_size
out = Path(a.out) if a.out else FES / 'models' / 'objects' / f'{Path(a.weights).parents[1].name}_{w}x{h}_b{a.batch}.onnx'
out.parent.mkdir(parents=True, exist_ok=True)
torch.onnx.export(net, torch.zeros(a.batch, h, w, 3, dtype=torch.uint8), str(out), input_names=['x'], output_names=['y'],
                  opset_version=17, dynamo=False)
out.with_suffix('.json').write_text(json.dumps(dict(names=names, imgsz=imgsz, frame_size=[w, h], batch=a.batch,
                                                    weights=str(Path(a.weights).resolve())), indent=1))
print(f'{out} ({names}, imgsz {imgsz}, {w}x{h}, batch {a.batch})')
