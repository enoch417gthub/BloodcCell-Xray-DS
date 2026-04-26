"""
gui_unified.py  ──  MediScan AI  ──  Unified Medical Diagnostic System
Fixed: Image persists when switching between Blood Cell and Chest X-Ray tasks
"""

import sys, os, math, datetime
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import torch
import customtkinter as ctk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ══════════════════════════════════════════════════════════════
#  PALETTE
# ══════════════════════════════════════════════════════════════
P = {
    "void": "#03070F", "deep": "#06101A", "surface": "#091624", "raised": "#0C1D2E",
    "border": "#142233", "border_hi": "#1E3A52",
    "phos": "#00FF9C", "phos_mid": "#00B86E", "phos_dim": "#004D2E",
    "crim": "#FF2D55", "crim_mid": "#B01E3C", "crim_dim": "#3D0A15",
    "pulse": "#00BFFF", "pulse_mid": "#007BAA", "pulse_dim": "#00293D",
    "amber": "#FFB800", "amber_mid": "#9A7000", "amber_dim": "#2E2100",
    "violet": "#BF7FFF", "violet_mid": "#6B3D99", "violet_dim": "#1E0D33",
    "text": "#D9EDF5", "text_mid": "#5C8EA8", "text_dim": "#243444",
}

BLOOD_COLORS = {"eosinophil": P["crim"], "lymphocyte": P["phos"], "monocyte": P["amber"], "neutrophil": P["violet"]}
XRAY_COLORS = {"normal": P["phos"], "pneumonia": P["pulse"], "tuberculosis": P["amber"]}

TASKS = {
    "blood_cell": {
        "label": "HemaScan", "tag": "HEMA", "mode_color": P["crim"], "mode_dim": P["crim_dim"],
        "classes": ["eosinophil", "lymphocyte", "monocyte", "neutrophil"],
        "colors": BLOOD_COLORS,
        "icons": {"eosinophil": "◈", "lymphocyte": "◉", "monocyte": "◐", "neutrophil": "◍"},
        "desc": {"eosinophil": "Allergic response", "lymphocyte": "Adaptive immunity", 
                 "monocyte": "Phagocytic", "neutrophil": "Bacterial defense"},
        "model_path": "checkpoints/blood_cell_best.pth",
        "mean": [0.6787, 0.6415, 0.6606], "std": [0.2624, 0.2616, 0.2591],
    },
    "chest_xray": {
        "label": "PulmoScan", "tag": "PULMO", "mode_color": P["pulse"], "mode_dim": P["pulse_dim"],
        "classes": ["normal", "pneumonia", "tuberculosis"],
        "colors": XRAY_COLORS,
        "icons": {"normal": "●", "pneumonia": "◈", "tuberculosis": "◉"},
        "desc": {"normal": "Healthy lungs", "pneumonia": "Alveolar inflammation", "tuberculosis": "Granulomatous infection"},
        "model_path": "checkpoints/chest_xray_best.pth",
        "mean": [0.5032, 0.5082, 0.5102], "std": [0.2465, 0.2464, 0.2471],
    }
}

def hex_to_rgb(h): h = h.lstrip("#"); return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
def rgb_to_hex(r, g, b): return f"#{int(r):02x}{int(g):02x}{int(b):02x}"
def blend(fg, bg, alpha=0.2): r1,g1,b1 = hex_to_rgb(fg); r2,g2,b2 = hex_to_rgb(bg); return rgb_to_hex(r2+(r1-r2)*alpha, g2+(g1-g2)*alpha, b2+(b1-b2)*alpha)

# ══════════════════════════════════════════════════════════════
#  COMPONENTS
# ══════════════════════════════════════════════════════════════
class HexBadge(tk.Canvas):
    def __init__(self, parent, color, icon, size=44, bg=P["surface"], **kw):
        super().__init__(parent, width=size, height=size, bg=bg, highlightthickness=0, **kw)
        self.color, self.icon, self.size, self.bg = color, icon, size, bg
        self._draw()
    def _draw(self):
        self.delete("all"); s = self.size; cx = cy = s/2; r = s*0.44
        pts = []
        for i in range(6):
            a = math.radians(60*i - 30)
            pts += [cx + r*math.cos(a), cy + r*math.sin(a)]
        fill = blend(self.color, self.bg, 0.18)
        self.create_polygon(pts, fill=fill, outline=self.color, width=1.5)
        self.create_text(cx, cy, text=self.icon, fill=self.color, font=("Courier New", 16, "bold"))
    def update(self, color, icon): self.color, self.icon = color, icon; self._draw()

class DataBar(tk.Canvas):
    def __init__(self, parent, height=8, color=P["phos"], bg_color=P["border"], **kw):
        super().__init__(parent, height=height, bg=P["surface"], highlightthickness=0, **kw)
        self.color, self.bg_color, self._val = color, bg_color, 0.0
        self.bind("<Configure>", self._draw)
    def _draw(self, e=None):
        self.delete("all"); w = self.winfo_width(); h = self.winfo_height()
        if w < 2: return
        self.create_rectangle(0, 0, w, h, fill=self.bg_color, outline="")
        fw = int(w * self._val)
        if fw > 2:
            self.create_rectangle(0, 1, fw, h-1, fill=self.color, outline="")
    def set(self, v, instant=False): self._val = max(0.0, min(1.0, v)); self._draw()

class ModeTab(tk.Canvas):
    def __init__(self, parent, label, tag, color, callback, bg=P["deep"]):
        super().__init__(parent, width=140, height=48, bg=bg, highlightthickness=0, cursor="hand2")
        self.label, self.tag, self.color, self.callback, self.bg = label, tag, color, callback, bg
        self._active = False
        self.bind("<Button-1>", lambda e: callback())
        self._draw()
    def _draw(self):
        self.delete("all"); w, h = self.winfo_width(), self.winfo_height()
        bg = blend(self.color, self.bg, 0.12) if self._active else self.bg
        self.create_rectangle(0, 0, w, h, fill=bg, outline="")
        if self._active:
            self.create_line(0, h-2, w, h-2, fill=self.color, width=2)
        tc = self.color if self._active else P["text_dim"]
        self.create_text(14, h//2 - 6, text=self.tag, anchor="w", fill=tc, font=("Courier New", 7, "bold"))
        self.create_text(14, h//2 + 6, text=self.label, anchor="w", fill=P["text"] if self._active else P["text_mid"], font=("Courier New", 9, "bold"))
    def set_active(self, v): self._active = v; self._draw()

class ScrollingLog(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=P["void"])
        self._text = tk.Text(self, bg=P["void"], fg=P["text_mid"], font=("Courier New", 8),
                             relief="flat", bd=0, state="disabled", wrap="none", highlightthickness=0)
        self._text.pack(fill="both", expand=True)
        self._text.tag_config("ok", foreground=P["phos"])
        self._text.tag_config("warn", foreground=P["amber"])
        self._text.tag_config("info", foreground=P["pulse"])
    def log(self, msg, level="ok"):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._text.config(state="normal")
        self._text.insert("end", f"[{ts}] {msg}\n", level)
        self._text.see("end")
        self._text.config(state="disabled")

class RadarChart(tk.Canvas):
    def __init__(self, parent, size=180, bg=P["surface"]):
        super().__init__(parent, width=size, height=size, bg=bg, highlightthickness=0)
        self.size, self.bg, self._labels, self._values, self._colors = size, bg, [], [], []
        self._draw_grid()
    def _draw_grid(self):
        self.delete("grid"); s = self.size; cx = cy = s/2; r = s*0.38; n = 4
        for ri in range(1, 5):
            rr = r * ri / 4
            pts = []
            for i in range(6):
                a = math.radians(60*i - 30)
                pts += [cx + rr*math.cos(a), cy + rr*math.sin(a)]
            self.create_polygon(pts, fill="", outline=P["border_hi"], width=1, tags="grid")
        for i in range(6):
            a = math.radians(60*i - 30)
            self.create_line(cx, cy, cx + r*math.cos(a), cy + r*math.sin(a), fill=P["border_hi"], width=1, tags="grid")
    def set_data(self, labels, values, colors, accent=P["phos"]):
        self.delete("data"); s = self.size; cx = cy = s/2; r = s*0.38; n = len(labels)
        if not values: return
        pts = []
        for i, v in enumerate(values):
            a = math.radians(360*i/n - 90)
            rr = r * min(1.0, max(0.0, v))
            pts += [cx + rr*math.cos(a), cy + rr*math.sin(a)]
        if len(pts) >= 6:
            fill = blend(accent, self.bg, 0.25)
            self.create_polygon(pts, fill=fill, outline=accent, width=2, tags="data")
            for i, (x, y) in enumerate(zip(pts[0::2], pts[1::2])):
                c = colors[i] if i < len(colors) else accent
                self.create_oval(x-3, y-3, x+3, y+3, fill=c, outline="", tags="data")
        for i, lbl in enumerate(labels):
            a = math.radians(360*i/n - 90)
            lx = cx + (r+16)*math.cos(a)
            ly = cy + (r+16)*math.sin(a)
            c = colors[i] if i < len(colors) else P["text_mid"]
            self.create_text(lx, ly, text=lbl[:4].upper(), fill=c, font=("Courier New", 7, "bold"), tags="data")

# ══════════════════════════════════════════════════════════════
#  MAIN APPLICATION (FIXED: image persists on task switch)
# ══════════════════════════════════════════════════════════════
class MediScanGUI:
    def __init__(self):
        self.root = ctk.CTk()
        self.root.title("MediScan AI — Unified Diagnostic System")
        self.root.geometry("1400x850")
        self.root.minsize(1200, 750)
        self.root.configure(fg_color=P["void"])

        self.models = {}
        self.transforms = {}
        self.current_task = "blood_cell"
        
        # FIX: Store image path and image object PER TASK
        self.task_image_path = {"blood_cell": None, "chest_xray": None}
        self.task_image_display = {"blood_cell": None, "chest_xray": None}
        self.task_image_photo = {"blood_cell": None, "chest_xray": None}
        self.task_predictions = {"blood_cell": None, "chest_xray": None}
        
        self._class_rows = {}
        
        self._load_models()
        self._build_ui()
        self._bind_keys()
        self._switch_task("blood_cell")
        self._tick_clock()
        
    def _load_models(self):
        from dataset_unified import get_transforms
        from model_unified import create_model
        for name, cfg in TASKS.items():
            try:
                if os.path.exists(cfg["model_path"]):
                    m = create_model(name)
                    m.load_state_dict(torch.load(cfg["model_path"], map_location="cpu"))
                    m.eval()
                    self.models[name] = m
                    self.transforms[name] = get_transforms(224, cfg["mean"], cfg["std"], "val")
                    print(f"✅ Loaded {name} model")
                else:
                    print(f"⚠️ {name} model not found")
                    self.models[name] = None
            except Exception as e:
                print(f"❌ Failed to load {name}: {e}")
                self.models[name] = None

    def _build_ui(self):
        # Header
        header = tk.Frame(self.root, bg=P["deep"], height=60)
        header.pack(fill="x")
        header.pack_propagate(False)
        
        tk.Label(header, text="MediScan AI", bg=P["deep"], fg=P["phos"],
                 font=("Courier New", 20, "bold")).pack(side="left", padx=20)
        tk.Label(header, text="Unified Medical Diagnostic System", bg=P["deep"], fg=P["text_mid"],
                 font=("Courier New", 9)).pack(side="left", padx=10)
        
        # Task selector
        selector = tk.Frame(header, bg=P["deep"])
        selector.pack(side="right", padx=20)
        
        self.tabs = {}
        for key, cfg in TASKS.items():
            tab = ModeTab(selector, cfg["label"], cfg["tag"], cfg["mode_color"], 
                         lambda k=key: self._switch_task(k))
            tab.pack(side="left", padx=3)
            self.tabs[key] = tab
        
        # Status
        status = tk.Frame(header, bg=P["phos_dim"], padx=12, pady=4)
        status.pack(side="right", padx=10)
        self.status_dot = tk.Canvas(status, width=10, height=10, bg=P["phos_dim"], highlightthickness=0)
        self.status_dot.pack(side="left", padx=(0, 6))
        self.status_dot.create_oval(2, 2, 8, 8, fill=P["phos"], outline="")
        self.status_label = tk.Label(status, text="READY", bg=P["phos_dim"], fg=P["phos"], font=("Courier New", 9, "bold"))
        self.status_label.pack(side="left")
        
        # Main body
        body = tk.Frame(self.root, bg=P["void"])
        body.pack(fill="both", expand=True, padx=20, pady=20)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=6)
        
        # LEFT PANEL - Input
        left = tk.Frame(body, bg=P["deep"], highlightbackground=P["border"], highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._build_left_panel(left)
        
        # RIGHT PANEL - Results
        right = tk.Frame(body, bg=P["deep"], highlightbackground=P["border"], highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        self._build_right_panel(right)
        
        # Footer
        footer = tk.Frame(self.root, bg=P["deep"], height=28)
        footer.pack(fill="x", side="bottom")
        tk.Label(footer, text="MediScan AI | Research Use Only | Not for Clinical Diagnosis",
                 bg=P["deep"], fg=P["text_dim"], font=("Courier New", 8)).pack(pady=5)
    
    def _build_left_panel(self, parent):
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        
        tk.Label(parent, text="SPECIMEN INPUT", bg=P["surface"], fg=P["crim"],
                 font=("Courier New", 10, "bold")).pack(fill="x", padx=12, pady=10)
        
        # Drop zone
        dz_frame = tk.Frame(parent, bg=P["void"], highlightbackground=P["border_hi"], highlightthickness=1)
        dz_frame.pack(fill="both", expand=True, padx=12, pady=10)
        
        self.drop_zone = tk.Canvas(dz_frame, bg=P["void"], highlightthickness=0, cursor="hand2")
        self.drop_zone.pack(fill="both", expand=True)
        self.drop_zone.bind("<Button-1>", lambda e: self.upload_image())
        
        self.img_info = tk.Label(parent, text="", bg=P["deep"], fg=P["text_mid"], font=("Courier New", 8))
        self.img_info.pack(fill="x", padx=12, pady=5)
        
        # Buttons
        btn_frame = tk.Frame(parent, bg=P["deep"])
        btn_frame.pack(fill="x", padx=12, pady=10)
        tk.Button(btn_frame, text="Load Image", command=self.upload_image,
                  bg=P["phos_dim"], fg=P["phos"], font=("Courier New", 10), padx=20, pady=6,
                  relief="flat", cursor="hand2").pack(side="left", padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear_image,
                  bg=P["surface"], fg=P["text_mid"], font=("Courier New", 10), padx=20, pady=6,
                  relief="flat", cursor="hand2").pack(side="left", padx=5)
    
    def _build_right_panel(self, parent):
        parent.rowconfigure(2, weight=1)
        parent.columnconfigure(0, weight=1)
        
        tk.Label(parent, text="ANALYSIS OUTPUT", bg=P["surface"], fg=P["phos"],
                 font=("Courier New", 10, "bold")).pack(fill="x", padx=12, pady=10)
        
        # Hero card
        hero = tk.Frame(parent, bg=P["surface"], highlightbackground=P["border_hi"], highlightthickness=1)
        hero.pack(fill="x", padx=12, pady=10)
        
        self.hero_stripe = tk.Frame(hero, bg=P["text_dim"], height=3)
        self.hero_stripe.pack(fill="x")
        
        hero_inner = tk.Frame(hero, bg=P["surface"])
        hero_inner.pack(fill="x", padx=18, pady=14)
        hero_inner.columnconfigure(1, weight=1)
        
        self.hero_badge = HexBadge(hero_inner, P["text_dim"], "?", 55)
        self.hero_badge.grid(row=0, column=0, rowspan=2, padx=(0, 16))
        
        self.pred_label = tk.Label(hero_inner, text="AWAITING IMAGE", bg=P["surface"], fg=P["text_mid"],
                                   font=("Courier New", 18, "bold"), anchor="w")
        self.pred_label.grid(row=0, column=1, sticky="ew")
        
        self.desc_label = tk.Label(hero_inner, text="Upload an image to begin", bg=P["surface"],
                                   fg=P["text_dim"], font=("Courier New", 9), anchor="w")
        self.desc_label.grid(row=1, column=1, sticky="ew")
        
        # Confidence
        conf_frame = tk.Frame(hero, bg=P["surface"])
        conf_frame.pack(fill="x", padx=18, pady=(0, 12))
        tk.Label(conf_frame, text="CONFIDENCE", bg=P["surface"], fg=P["text_mid"],
                 font=("Courier New", 7, "bold")).pack(side="left")
        self.conf_pct = tk.Label(conf_frame, text="—", bg=P["surface"], fg=P["phos"],
                                 font=("Courier New", 7, "bold"))
        self.conf_pct.pack(side="right")
        
        self.conf_bar = DataBar(hero, height=6)
        self.conf_bar.pack(fill="x", padx=18, pady=(0, 14))
        
        # Class probabilities
        tk.Label(parent, text="CLASS PROBABILITIES", bg=P["deep"], fg=P["text_mid"],
                 font=("Courier New", 8, "bold")).pack(anchor="w", padx=12, pady=(10, 5))
        
        self.class_container = tk.Frame(parent, bg=P["deep"])
        self.class_container.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        
        # Radar
        radar_frame = tk.Frame(parent, bg=P["surface"], highlightbackground=P["border"], highlightthickness=1)
        radar_frame.pack(fill="x", padx=12, pady=10)
        self.radar = RadarChart(radar_frame, size=170)
        self.radar.pack(pady=10)
        
        # Log
        log_frame = tk.Frame(parent, bg=P["void"], highlightbackground=P["border"], highlightthickness=1)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.log = ScrollingLog(log_frame)
        self.log.pack(fill="both", expand=True, padx=6, pady=6)
    
    def _switch_task(self, task):
        self.current_task = task
        cfg = TASKS[task]
        
        # Update tabs
        for k, tab in self.tabs.items():
            tab.set_active(k == task)
        
        # Update UI colors
        self.hero_stripe.configure(bg=cfg["mode_color"])
        
        # Rebuild class rows
        for w in self.class_container.winfo_children():
            w.destroy()
        self._class_rows = {}
        
        for cls in cfg["classes"]:
            row = self._make_class_row(cls, cfg["colors"].get(cls, P["phos"]), 
                                       cfg["icons"].get(cls, "◆"), cfg["desc"].get(cls, ""))
            row.pack(fill="x", pady=3)
            self._class_rows[cls] = row
        
        # FIX: Restore image if one was loaded for this task
        if self.task_image_path.get(task) is not None:
            # Restore the image display
            self._restore_image_for_task(task)
            # Restore prediction if it exists
            if self.task_predictions.get(task) is not None:
                self._restore_prediction(task)
        else:
            # Clear and show placeholder
            self._clear_display()
            self._draw_placeholder()
        
        self.log.log(f"Switched to {cfg['label']}", "info")
    
    def _restore_image_for_task(self, task):
        """Restore the image display for a specific task"""
        c = self.drop_zone
        c.delete("all")
        
        photo = self.task_image_photo.get(task)
        if photo is not None:
            w = c.winfo_width() or 400
            h = c.winfo_height() or 350
            c.create_image(w//2, h//2, image=photo, anchor="center")
            # Update image info
            path = self.task_image_path[task]
            if path and os.path.exists(path):
                sz = os.path.getsize(path) / 1024
                img = Image.open(path)
                self.img_info.config(text=f"{img.size[0]}x{img.size[1]} | {sz:.1f} KB")
    
    def _restore_prediction(self, task):
        """Restore the prediction results for a specific task"""
        pred_data = self.task_predictions[task]
        if pred_data is None:
            return
        
        cfg = TASKS[task]
        cls = pred_data["class"]
        conf = pred_data["confidence"]
        probs = pred_data["probabilities"]
        color = cfg["colors"].get(cls, P["phos"])
        icon = cfg["icons"].get(cls, "◆")
        desc = cfg["desc"].get(cls, "")
        
        # Update hero
        self.hero_badge.update(color, icon)
        self.pred_label.config(text=cls.upper(), fg=color)
        self.desc_label.config(text=desc)
        self.conf_pct.config(text=f"{conf*100:.1f}%")
        self.conf_bar.set(conf)
        
        # Update class rows
        for i, name in enumerate(cfg["classes"]):
            row = self._class_rows.get(name)
            if row:
                p = probs[i]
                row._bar.set(p)
                row._pct.set(f"{p*100:.1f}%")
                if name == cls:
                    row._lbl.config(fg=color)
                    row.config(highlightbackground=color)
                else:
                    row._lbl.config(fg=P["text_mid"])
                    row.config(highlightbackground=P["border"])
        
        # Update radar
        self.radar.set_data(cfg["classes"], probs, 
                           [cfg["colors"].get(c, P["phos"]) for c in cfg["classes"]],
                           accent=color)
    
    def _make_class_row(self, cls, color, icon, desc):
        row = tk.Frame(self.class_container, bg=P["surface"], highlightbackground=P["border"], highlightthickness=1)
        inner = tk.Frame(row, bg=P["surface"])
        inner.pack(fill="x", padx=10, pady=8)
        inner.columnconfigure(1, weight=1)
        
        badge = HexBadge(inner, color, icon, size=32)
        badge.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        
        tk.Label(inner, text=cls.upper(), bg=P["surface"], fg=color,
                 font=("Courier New", 10, "bold"), anchor="w").grid(row=0, column=1, sticky="ew")
        tk.Label(inner, text=desc, bg=P["surface"], fg=P["text_mid"],
                 font=("Courier New", 7), anchor="w").grid(row=1, column=1, sticky="ew")
        
        pct_var = tk.StringVar(value="0%")
        pct_lbl = tk.Label(inner, textvariable=pct_var, bg=P["surface"], fg=P["text_mid"],
                           font=("Courier New", 11, "bold"), width=6, anchor="e")
        pct_lbl.grid(row=0, column=2, rowspan=2, padx=(8, 0))
        
        bar = DataBar(row, height=5, color=color)
        bar.pack(fill="x", padx=10, pady=(0, 8))
        
        row._bar = bar
        row._pct = pct_var
        row._lbl = pct_lbl
        row._color = color
        return row
    
    def _draw_placeholder(self):
        c = self.drop_zone
        c.delete("all")
        w = c.winfo_width() or 400
        h = c.winfo_height() or 350
        if w < 10:
            self.root.after(100, self._draw_placeholder)
            return
        cx, cy = w//2, h//2
        cfg = TASKS[self.current_task]
        c.create_text(cx, cy-15, text=cfg["icon"] if "icon" in cfg else "⊕", 
                      fill=P["phos_dim"], font=("Courier New", 36))
        c.create_text(cx, cy+20, text=f"Click to upload {cfg['label']}", 
                      fill=P["text_mid"], font=("Courier New", 10))
        c.create_text(cx, cy+42, text="JPG · PNG · BMP", 
                      fill=P["text_dim"], font=("Courier New", 8))
    
    def _clear_display(self):
        """Clear the display without affecting stored task images"""
        self.drop_zone.delete("all")
        self.img_info.config(text="")
        self.hero_badge.update(P["text_dim"], "?")
        self.pred_label.config(text="AWAITING IMAGE", fg=P["text_mid"])
        self.desc_label.config(text="Upload an image to begin")
        self.conf_pct.config(text="—")
        self.conf_bar.set(0)
        
        for row in self._class_rows.values():
            row._bar.set(0)
            row._pct.set("0%")
            row._lbl.config(fg=P["text_mid"])
            row.config(highlightbackground=P["border"])
        
        cfg = TASKS[self.current_task]
        self.radar.set_data(cfg["classes"], [0]*len(cfg["classes"]),
                           [cfg["colors"].get(c, P["phos"]) for c in cfg["classes"]],
                           accent=cfg["mode_color"])
    
    def upload_image(self):
        path = filedialog.askopenfilename(title="Select Medical Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        
        # Store for current task
        self.task_image_path[self.current_task] = path
        
        # Display image
        c = self.drop_zone
        c.delete("all")
        img = Image.open(path).convert("RGB")
        w = c.winfo_width() or 400
        h = c.winfo_height() or 350
        thumb = img.copy()
        thumb.thumbnail((w-20, h-20), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(thumb)
        c.create_image(w//2, h//2, image=photo, anchor="center")
        c.image = photo
        
        # Store for persistence
        self.task_image_photo[self.current_task] = photo
        self.task_image_display[self.current_task] = img
        
        # Update info
        sz = os.path.getsize(path) / 1024
        self.img_info.config(text=f"{img.size[0]}x{img.size[1]} | {sz:.1f} KB")
        
        # Run prediction
        self._predict(path)
    
    def _predict(self, path):
        model = self.models.get(self.current_task)
        transform = self.transforms.get(self.current_task)
        
        if model is None:
            self.log.log(f"Model not available for {self.current_task}", "warn")
            return
        
        try:
            img = Image.open(path).convert("RGB")
            tensor = transform(img).unsqueeze(0)
            
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                pred_idx = probs.argmax().item()
                confidence = probs[pred_idx].item()
            
            cfg = TASKS[self.current_task]
            pred_class = cfg["classes"][pred_idx]
            color = cfg["colors"].get(pred_class, P["phos"])
            icon = cfg["icons"].get(pred_class, "◆")
            desc = cfg["desc"].get(pred_class, "")
            prob_list = probs.cpu().numpy().tolist()
            
            # Store prediction for persistence
            self.task_predictions[self.current_task] = {
                "class": pred_class, "confidence": confidence,
                "probabilities": prob_list, "color": color
            }
            
            # Update UI
            self.hero_badge.update(color, icon)
            self.pred_label.config(text=pred_class.upper(), fg=color)
            self.desc_label.config(text=desc)
            self.conf_pct.config(text=f"{confidence*100:.1f}%", fg=color if confidence>0.7 else P["amber"])
            self.conf_bar.set(confidence)
            
            for i, name in enumerate(cfg["classes"]):
                row = self._class_rows.get(name)
                if row:
                    p = prob_list[i]
                    row._bar.set(p)
                    row._pct.set(f"{p*100:.1f}%")
                    if name == pred_class:
                        row._lbl.config(fg=color)
                        row.config(highlightbackground=color)
                    else:
                        row._lbl.config(fg=P["text_mid"])
                        row.config(highlightbackground=P["border"])
            
            self.radar.set_data(cfg["classes"], prob_list,
                               [cfg["colors"].get(c, P["phos"]) for c in cfg["classes"]],
                               accent=color)
            
            self.log.log(f"Predicted: {pred_class.upper()} ({confidence*100:.1f}%)", "ok")
            
        except Exception as e:
            self.log.log(f"Prediction error: {e}", "warn")
    
    def clear_image(self):
        """Clear current task's image"""
        self.task_image_path[self.current_task] = None
        self.task_image_photo[self.current_task] = None
        self.task_image_display[self.current_task] = None
        self.task_predictions[self.current_task] = None
        
        self._clear_display()
        self._draw_placeholder()
        self.log.log("Cleared", "info")
    
    def _bind_keys(self):
        self.root.bind("<Control-o>", lambda e: self.upload_image())
        self.root.bind("<Control-x>", lambda e: self.clear_image())
        self.root.bind("<Control-t>", lambda e: self._toggle_task())
    
    def _toggle_task(self):
        tasks = list(TASKS.keys())
        idx = tasks.index(self.current_task)
        self._switch_task(tasks[(idx + 1) % len(tasks)])
    
    def _tick_clock(self):
        self.root.after(1000, self._tick_clock)
    
    def run(self):
        self.root.mainloop()

def main():
    from torch.multiprocessing import freeze_support
    freeze_support()
    app = MediScanGUI()
    app.run()

if __name__ == "__main__":
    main()