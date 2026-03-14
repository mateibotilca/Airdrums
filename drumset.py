import cv2
import torch
import numpy as np
from AdaptedUNet import TinyUNet
import time
from collections import deque
import pygame

pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

sounds = [
    pygame.mixer.Sound("sounds/CrashCymbal.wav"),
    pygame.mixer.Sound("sounds/RideCymbal.wav"),
    pygame.mixer.Sound("sounds/Floor.wav"),
    pygame.mixer.Sound("sounds/Bass.wav"),
    pygame.mixer.Sound("sounds/Snare.wav"),
    pygame.mixer.Sound("sounds/HiHat.wav"),
]

# Configurare dispozitiv și încărcare model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = TinyUNet(n_channels=3, n_classes=1, bilinear=True)
model_path = "models/best_model_v6.pth"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device).eval()

# Post-proc mască: filtrare componente fantomă
def clean_mask(mask):
    # mask: uint8 0/255 la 512×512
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)

    # connected components
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(mask)
    MIN_AREA = 200
    MIN_RATIO = 5.0
    for lbl in range(1, num_lbl):
        x, y, w, h, area = stats[lbl]
        if area < MIN_AREA:
            continue
        ratio = max(w, h) / (min(w, h) + 1e-6)
        if ratio < MIN_RATIO:
            continue
        out[lbls == lbl] = 255
    return out


# Găsire două endpoint-uri
def find_tip_endpoints(mask):
    # mask:  np.uint8 512×512, binar (0 sau 255)
    # găsește componentele
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    # 0 este fundal, 1..num_lbl-1 sunt componentele
    if num_lbl <= 2:
        # ori 0 ori 1 componente utile -> nu avem doua bete separate
        return None, None

    # extrage ariile și alege primele 2 componente
    # stats[:, cv2.CC_STAT_AREA] e coloana 4
    areas = stats[1:, cv2.CC_STAT_AREA]
    # dacă nu sunt măcar 2 -> fail
    if len(areas) < 2:
        return None, None
    # indici în stats (minus 1) -> recuperăm label-urile
    top2 = np.argsort(areas)[-2:] + 1  # +1 ca să mapăm înapoi la labels

    tips = []
    for lbl in top2:
        ys, xs = np.where(labels == lbl)
        # pixel cu coordoana y minimă (vârful de sus al stick-ului)
        idx = np.argmin(ys)
        tips.append((int(xs[idx]), int(ys[idx])))

    # returnăm în ordinea descrescătoare a ariilor (opțional)
    tips = [t for _,t in sorted(zip(areas[top2-1], tips), reverse=True)]
    return tips[0], tips[1]

# Letterbox pre/postproc (512×512 <-> 1920×1080)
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
    padded = cv2.copyMakeBorder(small, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=[0, 0, 0])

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
    clean512 = (prob > 0.5).astype(np.uint8) * 255
    # curăţare fantome
#    clean512 = clean_mask(mask512)
    # endpoint-uri în 512×512
    ep1, ep2 = find_tip_endpoints(clean512)
    # transform la full HD
    full_mask = postprocess_mask(clean512, meta)
    return padded, clean512, full_mask, ep1, ep2, meta

# --- Funcția helper definită global ---
def process_tip(history: deque, ep: tuple, stick_id: int,
                next_allowed_hit: list,
                thresh_cos: float = -0.7,
                thresh_speed: float = 5,
                cooldown: float = 1) -> bool:

    now = time.time()
    # adaug noul punct în history
    history.append(ep)
    # dacă am 3 puncte și nu sunt în cooldown
    if len(history) == 3 and now >= next_allowed_hit[stick_id]:
        p0, p1, p2 = history[0], history[1], history[2]
        v_prev = np.array(p1) - np.array(p0)
        v_cur  = np.array(p2) - np.array(p1)
        dot = float(v_prev.dot(v_cur))
        mag = np.linalg.norm(v_prev) * np.linalg.norm(v_cur) + 1e-6
        cos_t = dot / mag
        speed = np.linalg.norm(v_cur)
        if cos_t < thresh_cos and speed > thresh_speed:
            # intrăm în cooldown și returnăm hit
            next_allowed_hit[stick_id] = now + cooldown
            return True
    return False

def main():
    # Setup inițial
    cap = cv2.VideoCapture(0, cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    # Încarc imaginea cu tobe și masca binară (0/255)
    drum_img = cv2.imread("drums_overlay/drums.jpg")            # BGR 1920x1080
    drum_mask = cv2.imread("drums_overlay/drums_mask.png", 0)    # grayscale 0/255

    drum_img = cv2.resize(drum_img, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    drum_mask = cv2.resize(drum_mask, (1920, 1080), interpolation=cv2.INTER_NEAREST)

    dm_bool = drum_mask > 127   # boolean mask 1920x1080

    # 1) ROI-urile existente
    roi_rects = [
        (150,  5,  620, 365),   # #0 – Crash Cymbal
        (1345, 40, 1845, 480),   # #1 – Ride Cymbal
        (1400, 570, 1840, 990),    # #2 – Floor Drum
        (825, 650, 1350, 1075),   # #3 – Bass Drum
        (400, 650, 780, 1050),   # #4 – Snare Drum
        (95, 380, 510, 645),    # #5 – Hi-Hat
        # poți adăuga mai multe dacă ai
    ]

    # 2) Buffer și praguri
    history1 = deque(maxlen=3)
    history2 = deque(maxlen=3)
    next_allowed_hit = [0.0, 0.0]
    skip = 2
    idx = 0

    print("Live cu overlay tobe + detecție. Apasă 'q' pentru ieșire.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1

        # Suprapunerea tobelor peste frame
        overlay = frame.copy()
        test = frame.copy()

        # desen ROI pe overlay
        for i,(x1,y1,x2,y2) in enumerate(roi_rects):
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(overlay, str(i), (x1 + 5, y1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)

            cv2.rectangle(test, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(test, str(i), (x1 + 5, y1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)

        cv2.imshow("Live + Drums Overlay", overlay)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Segmentare + detecție la fiecare skip
        if idx % skip == 0:
            padded, mask512, full_mask, ep1, ep2, meta = segment_and_unpad(frame)
            #disp = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

            # boolean stick mask
            sm_bool = full_mask > 127

            # drum only = drum_mask AND NOT stick_mask
            drum_only = dm_bool & (~sm_bool)

            # recreez overlay pornind de la frame
            overlay = frame.copy()
            # pun tobele doar în drum_only
            overlay[drum_only] = drum_img[drum_only]

            # desenez ROI pe acest overlay
            for (x1,y1,x2,y2) in roi_rects:
                cv2.rectangle(overlay, (x1,y1), (x2,y2), (0,200,0), 2)

            # Proiectare endpoint-uri + detecție lovitură
            w,h,scale,left,top,new_w,new_h = meta
            for stick_id, ep in enumerate((ep1, ep2)):
                if ep is None:
                    continue
                x512,y512 = ep
                # skip padding
                if not (left <= x512 < left+new_w and top <= y512 < top+new_h):
                    continue
                xf = int((x512 - left) / scale)
                yf = int((y512 - top)  / scale)

                # detectăm lovitura
                hit = process_tip(history1 if stick_id == 0 else history2,(xf, yf), stick_id, next_allowed_hit)

                # dacă hit și în ROI, redau sunet
                if hit:
                    for rid,(x1,y1,x2,y2) in enumerate(roi_rects):
                        if x1 <= xf < x2 and y1 <= yf < y2:
                            sounds[rid].play()
                            print(f"Hit în ROI #{rid} (stick {stick_id}) la ({xf},{yf})")
                            break

                # desenez endpoint cu prioritate peste overlay
                color = (0,255,0) if hit else (0,0,255)
                cv2.circle(overlay, (xf, yf), 8, color, -1)
                #cv2.circle(frame, (xf, yf), 8, color, -1)
                cv2.circle(test, (xf, yf), 8, color, -1)

            # Afișez ferestrele
            cv2.imshow("ROI", test)
            #cv2.imshow("Input padded", cv2.cvtColor(padded, cv2.COLOR_RGB2BGR))
            #cv2.imshow("Original image", frame)
            #cv2.imshow("Mask endpoints", mask512)
            #cv2.imshow("Frame endpoints", frame)
            #cv2.imshow("Mask 512×512", mask512)
            cv2.imshow("Live + Drums Overlay + Endpoints + ROI", overlay)
            #cv2.imshow("Live + Endpoints + ROI", disp)

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()
