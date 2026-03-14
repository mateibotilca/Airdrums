import tkinter as tk
from tkinter import scrolledtext
from PIL import Image, ImageTk
from typing import cast
import cv2, time, threading

from processing import (
    FRAME_W, FRAME_H,
    drum_img, dm_bool, roi_rects, sounds,
    segment_and_unpad, process_tip,
    history1, history2, next_allowed_hit, skip
)

img = Image.open("drums_overlay/logo.jpg").resize((607, 300))

class DrumApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("TOBE VIRTUALE")
        self.geometry("1000x650")
        self.resizable(False, True)
        self.configure(bg="#303e4f")

        self.logo_img = ImageTk.PhotoImage(img)
        self.logo_img = cast("_Image", self.logo_img)

        self.btn_style = {
            "font": ("Helvetica", 16),
            "bg": "#1abc9c",
            "fg": "#2c3e50",
            "activebackground": "#16a085",
            "activeforeground": "#ecf0f1",
            "bd": 0,
            "width": 15,
            "relief": tk.FLAT
        }

        self.frame_main = tk.Frame(self, bg="#303e4f")
        self.frame_instr = tk.Frame(self, bg="#303e4f")
        self.frame_video = tk.Frame(self, bg="#303e4f")
        for f in (self.frame_main, self.frame_instr, self.frame_video):
            f.place(relwidth=1, relheight=1)

        self._build_main()
        self._build_instr()
        self._build_video()

        self.cap = None
        self.running = False
        self.last_overlay = None

        self.show_frame(self.frame_main)

    def _build_main(self):
        logo_lbl = tk.Label(self.frame_main, image=self.logo_img, bg="#303e4f")
        logo_lbl.pack(pady=40)

        tk.Button(self.frame_main, text="Cântă", command=self.show_video, **self.btn_style).pack(pady=10)
        tk.Button(self.frame_main, text="Instrucțiuni", command=self.show_instr, **self.btn_style).pack(pady=10)
        tk.Button(self.frame_main, text="Ieșire", command=self.on_close, **self.btn_style).pack(pady=10)

    def _build_instr(self):
        lbl = tk.Label(self.frame_instr, text="Instrucțiuni", font=("Helvetica", 24, "bold"), fg="#ecf0f1", bg="#303e4f")
        lbl.pack(pady=20)

        txt = scrolledtext.ScrolledText(self.frame_instr, wrap=tk.WORD, font=("Arial", 15), bg="#303e4f",
                                        fg="#ecf0f1", width=100, height=20, bd=0, relief=tk.FLAT)
        instructions = (
            "Cum canti?\n"
            "- apasă butonul 'Cântă' pentru a incepe sa bati la tobele virtuale\n"
            "- vezi feed-ul video peste care sunt suprapuse tobele\n"
            "- lovește în zonele marcate și sunetul corespunzător va fi redat\n"
            "\n"
            "\n"
            "Alte observatii:\n"
            "- apasă butonul 'Stop' pentru a opri și reveni in meniul principal\n"
            "- apasă butonul 'Ieșire' pentru a închide aplicația"
        )
        txt.insert(tk.END, instructions)
        txt.config(state=tk.DISABLED)
        txt.pack(padx=20, pady=10)

        btn_back = tk.Button(
            self.frame_instr,
            text="Înapoi",
            command=lambda: self.show_frame(self.frame_main),
            **self.btn_style
        )
        btn_back.pack(pady=20)

    def _build_video(self):
        self.video_label = tk.Label(self.frame_video, bg="#2c3e50")
        self.video_label.pack(pady=10)

        btn_stop = tk.Button(
            self.frame_video,
            text="Stop",
            command=self.stop_video,
            **self.btn_style
        )
        btn_stop.pack(pady=10)

        self.cap = None
        self.running = False
        self.show_main()

        self.last_overlay = None

    def show_frame(self, frame):
        frame.lift()

    def show_instr(self):
        self.show_frame(self.frame_instr)

    def show_main(self):
        self.show_frame(self.frame_main)

    def show_video(self):
        self.frame_video.tkraise()
        if not self.running:
            self.running = True
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            threading.Thread(target=self.video_loop, daemon=True).start()

    def stop_video(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.show_main()

    def video_loop(self):
        idx = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            idx += 1

            if idx % skip == 0:
                padded, mask512, full_mask, ep1, ep2, meta = segment_and_unpad(frame)
                sm_bool = full_mask > 127
                overlay = frame.copy()
                drum_only = dm_bool & (~sm_bool)
                overlay[drum_only] = drum_img[drum_only]
                for x1, y1, x2, y2 in roi_rects:
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0,200,0), 2)
                w, h, scale, left, top, new_w, new_h = meta
                for sid, ep in enumerate((ep1, ep2)):
                    if not ep:
                        continue
                    x512, y512 = ep
                    if not (left <= x512 < left+new_w and top <= y512 < top+new_h):
                        continue
                    xf = int((x512 - left) / scale)
                    yf = int((y512 - top)  / scale)

                    hit = process_tip(
                        history1 if sid == 0 else history2,
                        (xf, yf), sid, next_allowed_hit
                    )
                    if hit:
                        for rid, (ax1, ay1, ax2, ay2) in enumerate(roi_rects):
                            if ax1 <= xf < ax2 and ay1 <= yf < ay2:
                                sounds[rid].play()
                                break

                    color = (0,255,0) if hit else (0,0,255)
                    cv2.circle(overlay, (xf, yf), 8, color, -1)
                self.last_overlay = overlay



            display = self.last_overlay if self.last_overlay is not None else frame

            GUI_W, GUI_H = 960, 540

            small = cv2.resize(display, (GUI_W, GUI_H), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img_pil)

            self.video_label.config(image=imgtk)  # type: ignore
            self.video_label.imgtk = imgtk

            time.sleep(0.01)

        if self.cap:
            self.cap.release()

    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.destroy()

