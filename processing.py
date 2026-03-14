import cv2
import torch
import numpy as np
from AdaptedUNet import AdaptedUNet
from collections import deque
import pygame
import time

pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

sounds = [
    pygame.mixer.Sound("sounds/CrashCymbal.wav"),
    pygame.mixer.Sound("sounds/RideCymbal.wav"),
    pygame.mixer.Sound("sounds/Floor.wav"),
    pygame.mixer.Sound("sounds/Bass.wav"),
    pygame.mixer.Sound("sounds/Snare.wav"),
    pygame.mixer.Sound("sounds/HiHat.wav"),
]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = AdaptedUNet(n_channels=3, n_classes=1, bilinear=True)
model_path = "models/best_model_v6.pth"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device).eval()

drum_img = cv2.imread("drums_overlay/drums.jpg")            # BGR 1920x1080
drum_mask = cv2.imread("drums_overlay/drums_mask.png", 0)    # grayscale 0/255

drum_img = cv2.resize(drum_img, (1920, 1080), interpolation=cv2.INTER_LINEAR)
drum_mask = cv2.resize(drum_mask, (1920, 1080), interpolation=cv2.INTER_NEAREST)

dm_bool = drum_mask > 127

roi_rects = [
        (150,  5,  620, 365), #0 – Crash Cymbal
        (1345, 40, 1845, 480), #1 – Ride Cymbal
        (1400, 570, 1840, 990), #2 – Floor Drum
        (825, 650, 1350, 1075), #3 – Bass Drum
        (400, 650, 780, 1050), #4 – Snare Drum
        (95, 380, 510, 645), #5 – Hi-Hat
    ]

FRAME_W, FRAME_H = 1920, 1080

history1 = deque(maxlen=3)
history2 = deque(maxlen=3)
next_allowed_hit = [0.0, 0.0]
skip = 2

def find_tip_endpoints(mask):
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if num_lbl <= 2:
        return None, None

    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) < 2:
        return None, None
    top2 = np.argsort(areas)[-2:] + 1

    tips = []
    for lbl in top2:
        ys, xs = np.where(labels == lbl)
        idx = np.argmin(ys)
        tips.append((int(xs[idx]), int(ys[idx])))

    tips = [t for _,t in sorted(zip(areas[top2-1], tips), reverse=True)]
    return tips[0], tips[1]

def preprocess_frame(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    scale = 512 / float(max(w, h))
    new_w, new_h = int(w * scale), int(h * scale)
    small = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top = (512 - new_h) // 2
    bottom = 512 - new_h - top
    left = (512 - new_w) // 2
    right = 512 - new_w - left
    padded = cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    tensor = (padded.astype(np.float32) / 255.0)
    tensor = torch.from_numpy(tensor).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor, padded, (w, h, scale, left, top, new_w, new_h)

def postprocess_mask(mask512, meta):
    w, h, scale, left, top, new_w, new_h = meta
    crop = mask512[top:top + new_h, left:left + new_w]
    full = cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)
    return full


def segment_and_unpad(frame):
    inp, padded, meta = preprocess_frame(frame)
    with torch.no_grad():
        out = model(inp)
        prob = torch.sigmoid(out)[0, 0].cpu().numpy()
    out = (prob > 0.5).astype(np.uint8) * 255
    ep1, ep2 = find_tip_endpoints(out)
    full_mask = postprocess_mask(out, meta)
    return padded, out, full_mask, ep1, ep2, meta

def process_tip(history: deque, ep: tuple, stick_id: int,
                next_allowed_hit: list,
                thresh_cos: float = -0.7,
                thresh_speed: float = 30,
                cooldown: float = 0.75) -> bool:

    now = time.time()
    history.append(ep)
    if len(history) == 3 and now >= next_allowed_hit[stick_id]:
        p0, p1, p2 = history[0], history[1], history[2]
        v_prev = np.array(p1) - np.array(p0)
        v_cur  = np.array(p2) - np.array(p1)
        dot = float(v_prev.dot(v_cur))
        mag = np.linalg.norm(v_prev) * np.linalg.norm(v_cur) + 1e-6
        cos_t = dot / mag
        speed = np.linalg.norm(v_cur)
        if cos_t < thresh_cos and speed > thresh_speed:
            next_allowed_hit[stick_id] = now + cooldown
            return True
    return False