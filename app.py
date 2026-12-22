"""GUI-приложение (tkinter): вкладки Генератор / Обучение / Тестирование."""
import json, copy, threading, time
from collections import deque

import numpy as np
import cv2
import torch

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import DEVICE, T_FRAMES, H_IMG, W_IMG, IMG_DIR, GenConfig
from image_pool import get_pool, load_pool, reload_pool
from generator import generate_scene
from model import TemporalUNet
from trainer import Trainer
from preview import AnimPreview


class App:
    def __init__(self, root):
        self.root = root
        root.title("Temporal Segmentation AI v6.4")
        root.geometry("1500x950")

        load_pool(IMG_DIR)
        self.gen_cfg = GenConfig()
        self.model = TemporalUNet(base=32, T=T_FRAMES).to(DEVICE)
        self.trainer = Trainer(self.model, lr=1e-3)
        self.train_cfg_snapshot = None
        self.training_active = False
        self.anim_player = None

        self.show_outline_var = tk.BooleanVar(value=False)
        self.show_outline_test_var = tk.BooleanVar(value=False)

        self.cam = None
        self.cam_active = False
        self.cam_thread = None
        self.buffer = deque(maxlen=T_FRAMES)
        self._frame_idx = 0
        self._last_mask = None
        self._last_frame = None
        self._last_probs = None
        self._thr = 0.5
        self._infer_interval = 3
        self._cam_fps = 12
        self._buffer_idx = 0
        self._actual_fps = 0.0

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)
        self.tab_gen = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)
        self.tab_test = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_gen, text="  Генератор  ")
        self.notebook.add(self.tab_train, text="  Обучение  ")
        self.notebook.add(self.tab_test, text="  Тестирование  ")

        self._build_gen_tab()
        self._build_train_tab()
        self._build_test_tab()
    # ─────────── редактор генератора ───────────
    def _build_gen_tab(self):
        top = ttk.Frame(self.tab_gen); top.pack(fill="x", padx=6, pady=4)
        self.play_btn = ttk.Button(top, text="⏸ Пауза", width=10,
                                   command=self._toggle_preview_play)
        self.play_btn.pack(side="left", padx=2)
        ttk.Button(top, text="🔄 Новые сцены",
                   command=self._refresh_preview).pack(side="left", padx=2)
        ttk.Button(top, text="🖼 Перезагрузить фото",
                   command=self._reload_images).pack(side="left", padx=2)
        ttk.Button(top, text="💾 Сохранить конфиг",
                   command=self._save_cfg).pack(side="left", padx=2)
        ttk.Button(top, text="📂 Загрузить конфиг",
                   command=self._load_cfg).pack(side="left", padx=2)
        ttk.Button(top, text="↺ Сброс",
                   command=self._reset_cfg).pack(side="left", padx=2)
        ttk.Checkbutton(top, text="Обводка маски",
                        variable=self.show_outline_var,
                        command=self._refresh_preview).pack(side="left", padx=(12, 2))

        ttk.Label(top, text="  FPS:").pack(side="left", padx=(12, 2))
        self._fps_var = tk.IntVar(value=10)

        def _on_fps(*_):
            if self.anim_player is not None:
                try:
                    self.anim_player.set_fps(int(self._fps_var.get()))
                except Exception:
                    pass
        self._fps_var.trace_add("write", _on_fps)
        ttk.Scale(top, from_=1, to=30, variable=self._fps_var,
                  orient="horizontal", length=120).pack(side="left", padx=2)

        body = ttk.Frame(self.tab_gen); body.pack(fill="both", expand=True)
        left = ttk.Frame(body); left.pack(side="left", fill="y", padx=4)
        mid = ttk.Frame(body); mid.pack(side="left", fill="y", padx=4)
        right_col = ttk.Frame(body); right_col.pack(side="left", fill="y", padx=4)
        preview_col = ttk.Frame(body); preview_col.pack(side="right", fill="both",
                                                        expand=True, padx=4)

        # ─── ЛЕВАЯ КОЛОНКА: движение, инерция, веса форм ───
        sec = ttk.LabelFrame(left, text="🚶 Инерционное движение")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "speed_min", "Мин. нач. скорость", 0.0, 3.0, 0.1)
        self._slider(sec, "speed_max", "Макс. нач. скорость", 0.5, 8.0, 0.1)
        self._slider(sec, "force_std", "Случайная сила / кадр", 0.0, 1.5, 0.05)
        self._slider(sec, "damping", "Затухание (трение)", 0.0, 0.5, 0.01)

        sec = ttk.LabelFrame(left, text="🔄 Хаотичная инерция")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "mass_min", "Мин. масса", 0.2, 2.0, 0.1)
        self._slider(sec, "mass_max", "Макс. масса", 0.5, 6.0, 0.1)
        self._slider(sec, "mass_change_prob", "Шанс смены массы", 0.0, 0.5, 0.01)
        self._slider(sec, "brake_prob", "Шанс торможения", 0.0, 0.2, 0.005)

        sec = ttk.LabelFrame(left, text="🧩 Веса форм")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "w_blob_compound", "Составной блоб", 0.0, 3.0, 0.1)
        self._slider(sec, "w_limb", "Конечность", 0.0, 3.0, 0.1)
        self._slider(sec, "w_rounded_poly", "Сглаж. многоугольник", 0.0, 3.0, 0.1)
        self._slider(sec, "w_star_branch", "Звезда / ветвление", 0.0, 3.0, 0.1)
        self._slider(sec, "w_composite", "Композит", 0.0, 3.0, 0.1)

        # ─── СРЕДНЯЯ КОЛОНКА: цвет и размер объекта ───
        sec = ttk.LabelFrame(mid, text="📐 Размер объекта")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "obj_size_min", "Мин. размер (px)", 8, 30, 1, integer=True)
        self._slider(sec, "obj_size_max", "Макс. размер (px)", 12, 45, 1, integer=True)

        sec = ttk.LabelFrame(mid, text="🎨 Цвет объекта (HSV)")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "color_sat_min", "Мин. насыщенность", 0.0, 1.0, 0.05)
        self._slider(sec, "color_sat_max", "Макс. насыщенность", 0.0, 1.0, 0.05)
        self._slider(sec, "color_val_min", "Мин. яркость", 0.0, 1.0, 0.05)
        self._slider(sec, "color_val_max", "Макс. яркость", 0.0, 1.0, 0.05)
        self._slider(sec, "color_hue_shift", "Сдвиг оттенка (оборотов)", 0.0, 0.5, 0.01)
        self._slider(sec, "grayscale_prob", "Шанс серого объекта", 0.0, 1.0, 0.05)
        self._slider(sec, "color_jitter", "Jitter цвета (RGB-шум)", 0.0, 0.3, 0.01)
        self._slider(sec, "blend_with_bg_prob", "Шанс слияния с фоном", 0.0, 1.0, 0.05)
        # ─── ПРАВАЯ КОЛОНКА: фон, объекты, шумы ───
        sec = ttk.LabelFrame(right_col, text="🖼 Фон")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "bg_gradient", "Градиент-оверлей", 0.0, 1.0, 0.05)
        self._slider(sec, "bg_noise", "Шум фона", 0.0, 1.0, 0.05)
        self._slider(sec, "bg_texture", "Текстура fBm", 0.0, 1.0, 0.05)
        self._slider(sec, "bg_sky", "Небо / горизонт", 0.0, 1.0, 0.05)

        sec = ttk.LabelFrame(right_col, text="🎨 Цветокоррекция фона")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "bg_color_jitter",
                     "Случ. яркость/контр./HSV", 0.0, 1.0, 0.05)
        self._slider(sec, "bg_brightness",
                     "Сдвиг яркости (-тёмн/+светл)", -0.3, 0.3, 0.01)
        self._slider(sec, "bg_hue_shift",
                     "Сдвиг оттенка (оборотов)", 0.0, 0.5, 0.01)
        self._slider(sec, "bg_tint_prob",
                     "Шанс RGB-тинта", 0.0, 1.0, 0.05)

        sec = ttk.LabelFrame(right_col, text="👥 Объекты")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "moving_objects", "Движущихся (в маске)", 1, 5, 1, integer=True)
        self._slider(sec, "static_objects", "Неподвижных (без маски)", 0, 6, 1, integer=True)
        self._slider(sec, "empty_scene_prob", "Шанс пустой сцены", 0.0, 0.5, 0.01)

        sec = ttk.LabelFrame(right_col, text="⚡ Шумы")
        sec.pack(fill="x", pady=3)
        self._slider(sec, "noise_std", "Статический (сцена)", 0.0, 0.1, 0.005)
        self._slider(sec, "temporal_noise_std", "Динамический (кадры)", 0.0, 0.1, 0.005)

        # ─── ПРЕВЬЮ ───
        self.preview_lbl = ttk.Label(preview_col, text="Превью появится здесь")
        self.preview_lbl.pack(fill="both", expand=True, padx=4, pady=4)
        self.preview_info = tk.StringVar(value="")
        ttk.Label(preview_col, textvariable=self.preview_info,
                  foreground="gray").pack(anchor="w", padx=4)

        self.anim_player = AnimPreview(self, self.preview_lbl, self.preview_info)
        self.anim_player.regenerate()
        self.anim_player.play()

    def _slider(self, parent, attr, label, lo, hi, step, integer=False):
        frame = ttk.Frame(parent); frame.pack(fill="x", padx=4, pady=1)
        top = ttk.Frame(frame); top.pack(fill="x")
        ttk.Label(top, text=label, anchor="w").pack(side="left", fill="x", expand=True)
        var = tk.IntVar(value=int(getattr(self.gen_cfg, attr))) if integer \
            else tk.DoubleVar(value=float(getattr(self.gen_cfg, attr)))
        val_lbl = ttk.Label(top, text=str(var.get()), width=6)
        val_lbl.pack(side="right")

        def on_change(_v=None):
            try:
                v = var.get()
                setattr(self.gen_cfg, attr, v)
                val_lbl.config(text=f"{v:.3f}" if not integer else str(int(v)))
            except Exception:
                pass

        sc = ttk.Scale(frame, from_=lo, to=hi, variable=var,
                       orient="horizontal", command=on_change)
        sc.pack(fill="x", padx=2)

        if integer:
            def quant(*_):
                try:
                    v = int(round(var.get()))
                    if v != var.get():
                        var.set(v)
                except Exception:
                    pass
            var.trace_add("write", quant)

    def _toggle_preview_play(self):
        if self.anim_player is None:
            return
        self.anim_player.toggle()
        self.play_btn.config(text="⏸ Пауза" if self.anim_player.playing else "▶ Играть")

    def _refresh_preview(self):
        if self.anim_player is not None:
            self.anim_player.regenerate()

    def _reload_images(self):
        reload_pool()
        pool = get_pool()
        n = len(pool.images) if pool is not None else 0
        messagebox.showinfo("Фото", f"Загружено {n} фото из {IMG_DIR}")
        if self.anim_player is not None:
            self.anim_player.regenerate()

    def _save_cfg(self):
        p = filedialog.asksaveasfilename(defaultextension=".json",
                                         filetypes=[("JSON", "*.json")])
        if p:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.gen_cfg.to_dict(), f, indent=2, ensure_ascii=False)
            messagebox.showinfo("Сохранено", p)

    def _load_cfg(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not p:
            return
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            self.gen_cfg = GenConfig.from_dict(d)
            self._rebuild_gen_tab()
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def _reset_cfg(self):
        self.gen_cfg = GenConfig()
        self._rebuild_gen_tab()

    def _rebuild_gen_tab(self):
        if self.anim_player is not None:
            self.anim_player.close()
            self.anim_player = None
        for child in self.tab_gen.winfo_children():
            child.destroy()
        self._build_gen_tab()
    # ─────────── обучение ───────────
    def _build_train_tab(self):
        left = ttk.Frame(self.tab_train, width=320)
        left.pack(side="left", fill="y", padx=6, pady=6)
        ttk.Label(left, text="Параметры обучения",
                  font=("Arial", 12, "bold")).pack(pady=6)

        pf = ttk.LabelFrame(left, text="Гиперпараметры"); pf.pack(fill="x", padx=4, pady=4)
        self.bs_var = tk.IntVar(value=16)
        self.lr_var = tk.DoubleVar(value=1e-3)
        self.base_var = tk.IntVar(value=32)
        for i, (lbl, var) in enumerate([("Batch size:", self.bs_var),
                                        ("Learning rate:", self.lr_var),
                                        ("Base channels:", self.base_var)]):
            ttk.Label(pf, text=lbl).grid(row=i, column=0, sticky="w", padx=6, pady=3)
            ttk.Entry(pf, textvariable=var, width=10).grid(row=i, column=1, padx=6)

        bf = ttk.Frame(left); bf.pack(fill="x", padx=4, pady=6)
        self.start_btn = ttk.Button(bf, text="▶ Старт", command=self.start_training)
        self.start_btn.pack(side="left", padx=2)
        self.stop_btn = ttk.Button(bf, text="⏸ Стоп", command=self.stop_training,
                                   state="disabled")
        self.stop_btn.pack(side="left", padx=2)

        sf = ttk.Frame(left); sf.pack(fill="x", padx=4, pady=6)
        ttk.Button(sf, text="💾 Сохранить", command=self.save_model).pack(side="left", padx=2)
        ttk.Button(sf, text="📂 Загрузить", command=self.load_model).pack(side="left", padx=2)

        self.status_var = tk.StringVar(value="Готов")
        ttk.Label(left, textvariable=self.status_var, foreground="blue").pack(pady=6)
        self.iter_var = tk.StringVar(value="Итерация: 0")
        ttk.Label(left, textvariable=self.iter_var).pack()
        self.loss_var = tk.StringVar(value="Loss: —")
        ttk.Label(left, textvariable=self.loss_var).pack()
        ttk.Label(left, text=f"Устройство: {DEVICE}", foreground="gray").pack(pady=4)

        right = ttk.Frame(self.tab_train); right.pack(side="right", fill="both",
                                                     expand=True, padx=6, pady=6)
        self.fig = Figure(figsize=(8, 6), dpi=80)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Iteration"); self.ax.set_ylabel("Loss"); self.ax.grid(True)
        self.loss_line, = self.ax.plot([], [])
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def start_training(self):
        if self.training_active:
            return
        self.train_cfg_snapshot = copy.deepcopy(self.gen_cfg)
        self.trainer.set_lr(self.lr_var.get())
        self.training_active = True
        self.trainer.stop_event.clear()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("Обучение… (конфиг генератора заморожен)")
        threading.Thread(target=self._train_loop, daemon=True).start()

    def stop_training(self):
        self.training_active = False
        self.trainer.stop_event.set()
        self.status_var.set("Остановка…")

    def _train_loop(self):
        it = len(self.trainer.losses)
        while self.training_active and not self.trainer.stop_event.is_set():
            try:
                loss = self.trainer.train_step(self.bs_var.get(),
                                               self.train_cfg_snapshot)
                self.trainer.losses.append(loss); it += 1
                self.root.after(0, self._update_train_ui, it, loss)
            except Exception as e:
                print("train error:", e)
                self.root.after(0, lambda e=e: self.status_var.set(f"Ошибка: {e}"))
                break
        self.root.after(0, self._training_stopped)

    def _update_train_ui(self, it, loss):
        self.iter_var.set(f"Итерация: {it}")
        self.loss_var.set(f"Loss: {loss:.4f}")
        if it % 10 == 0 or it < 200:
            ls = self.trainer.losses
            self.loss_line.set_data(range(len(ls)), ls)
            if ls:
                self.ax.set_xlim(0, max(len(ls), 100))
                self.ax.set_ylim(0, min(max(max(ls), 1.0), 10.0))
            self.canvas.draw_idle()

    def _training_stopped(self):
        self.training_active = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("Готов")

    def save_model(self):
        p = filedialog.asksaveasfilename(defaultextension=".pt",
                                         filetypes=[("PyTorch", "*.pt")])
        if p:
            self.trainer.save(p)
            messagebox.showinfo("Сохранено", p)

    def load_model(self):
        p = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not p:
            return
        try:
            ckpt = torch.load(p, map_location=DEVICE)
            self.model = TemporalUNet(base=ckpt.get("base", 32),
                                      T=ckpt.get("T", T_FRAMES)).to(DEVICE)
            self.model.load_state_dict(ckpt["model_state"])
            self.trainer = Trainer(self.model, lr=self.lr_var.get())
            self.trainer.losses = ckpt.get("losses", [])
            ls = self.trainer.losses
            self.loss_line.set_data(range(len(ls)), ls)
            if ls:
                self.ax.set_xlim(0, max(len(ls), 100))
                self.ax.set_ylim(0, min(max(max(ls), 1.0), 10.0))
            self.canvas.draw_idle()
            messagebox.showinfo("Загружено", "OK")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
    # ─────────── тестирование ───────────
    def _build_test_tab(self):
        left = ttk.Frame(self.tab_test, width=320)
        left.pack(side="left", fill="y", padx=6, pady=6)
        ctrl = ttk.LabelFrame(left, text="Управление")
        ctrl.pack(fill="x", padx=6, pady=4)

        self.cam_btn = ttk.Button(ctrl, text="📷 Включить камеру",
                                  command=self.toggle_camera)
        self.cam_btn.pack(fill="x", padx=6, pady=4)
        ttk.Button(ctrl, text="🎲 Тест на синтетике",
                   command=self.test_synthetic).pack(fill="x", padx=6, pady=4)

        ttk.Checkbutton(ctrl, text="Обводка предсказания",
                        variable=self.show_outline_test_var,
                        command=lambda: self._render_views(self._last_frame,
                                                            self._last_probs)
                        if self._last_frame is not None else None
                        ).pack(anchor="w", padx=6, pady=2)

        ttk.Label(ctrl, text="Интервал инференса (кадры):").pack(
            anchor="w", padx=6, pady=(6, 0))
        self.infer_var = tk.IntVar(value=3)

        def _on_infer(*_):
            try:
                self._infer_interval = max(1, int(self.infer_var.get()))
            except Exception:
                pass
        self.infer_var.trace_add("write", _on_infer)
        ttk.Entry(ctrl, textvariable=self.infer_var, width=8).pack(
            anchor="w", padx=6, pady=2)

        ttk.Label(ctrl, text="FPS буфера (подгонка скорости):").pack(
            anchor="w", padx=6, pady=(6, 0))
        self.cam_fps_var = tk.IntVar(value=12)

        def _on_cam_fps(*_):
            try:
                v = max(1, int(self.cam_fps_var.get()))
                self._cam_fps = v
                self.cam_fps_lbl.config(text=f"{v} fps")
            except Exception:
                pass

        fps_row = ttk.Frame(ctrl)
        fps_row.pack(fill="x", padx=6, pady=2)
        ttk.Scale(fps_row, from_=1, to=30, variable=self.cam_fps_var,
                  orient="horizontal").pack(side="left", fill="x", expand=True)
        self.cam_fps_lbl = ttk.Label(fps_row, text="12 fps", width=7)
        self.cam_fps_lbl.pack(side="right", padx=(4, 0))
        self.cam_fps_var.trace_add("write", _on_cam_fps)

        ttk.Label(ctrl, text="Порог бинаризации:").pack(
            anchor="w", padx=6, pady=(6, 0))
        self.thr_var = tk.DoubleVar(value=0.5)
        self._thr = 0.5
        thr_row = ttk.Frame(ctrl); thr_row.pack(fill="x", padx=6, pady=2)
        ttk.Scale(thr_row, from_=0.05, to=0.95, variable=self.thr_var,
                  orient="horizontal").pack(side="left", fill="x", expand=True)
        self.thr_lbl = ttk.Label(thr_row, text="0.50", width=5)
        self.thr_lbl.pack(side="right", padx=(4, 0))

        def _on_thr(*_):
            try:
                self._thr = float(self.thr_var.get())
            except Exception:
                return
            self.thr_lbl.config(text=f"{self._thr:.2f}")
            if self._last_frame is not None:
                self._render_views(self._last_frame, self._last_probs)

        self.thr_var.trace_add("write", _on_thr)

        self.test_status = tk.StringVar(value="Модель не обучена")
        ttk.Label(left, textvariable=self.test_status, foreground="blue",
                  wraplength=290).pack(pady=6, padx=4)

        right = ttk.Frame(self.tab_test)
        right.pack(side="right", fill="both", expand=True, padx=6, pady=6)
        grid = ttk.Frame(right); grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=1); grid.columnconfigure(1, weight=1)
        grid.rowconfigure(0, weight=1); grid.rowconfigure(1, weight=1)

        tl = ttk.LabelFrame(grid, text="Кадр")
        tl.grid(row=0, column=0, sticky="nsew", padx=3, pady=3)
        self.preview_lbl2 = ttk.Label(tl); self.preview_lbl2.pack(fill="both", expand=True)

        tr = ttk.LabelFrame(grid, text="Выход ИИ (вероятности, градации серого)")
        tr.grid(row=0, column=1, sticky="nsew", padx=3, pady=3)
        self.gray_lbl = ttk.Label(tr); self.gray_lbl.pack(fill="both", expand=True)

        bot = ttk.LabelFrame(grid, text="Ground truth (для синтетики)")
        bot.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=3, pady=3)
        self.result_lbl = ttk.Label(bot); self.result_lbl.pack(fill="both", expand=True)
    def toggle_camera(self):
        if self.cam_active:
            self.cam_active = False
            if self.cam_thread is not None:
                self.cam_thread.join(timeout=1.0)
            if self.cam:
                self.cam.release()
                self.cam = None
            self.cam_btn.config(text="📷 Включить камеру")
            for lbl in (self.preview_lbl2, self.gray_lbl, self.result_lbl):
                lbl.config(image="")
                lbl.image = None
            self.buffer.clear()
            self._last_mask = None
            self._last_frame = None
            self._last_probs = None
            self.test_status.set("Камера выключена")
        else:
            self.cam = cv2.VideoCapture(0)
            if not self.cam.isOpened():
                messagebox.showerror("Ошибка", "Не удалось открыть камеру")
                return
            self.cam_active = True
            self._last_mask = None
            self._last_frame = None
            self._last_probs = None
            self.buffer.clear()
            self._buffer_idx = 0
            self._actual_fps = 0.0
            self.result_lbl.config(image="")
            self.result_lbl.image = None
            self.cam_btn.config(text="📷 Выключить камеру")
            self.test_status.set("Камера активна — копим 10 кадров…")
            self.cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
            self.cam_thread.start()

    def _camera_loop(self):
        self._frame_idx = 0
        last_probs = None
        acc = 0.0
        last_time = time.time()
        append_times = deque(maxlen=20)

        while self.cam_active:
            ok, frame = self.cam.read()
            if not ok:
                time.sleep(0.01)
                continue
            self._frame_idx += 1

            small = cv2.resize(frame, (W_IMG, H_IMG))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            now = time.time()
            dt = now - last_time
            last_time = now
            acc += dt

            target_fps = max(1, int(self._cam_fps))
            period = 1.0 / target_fps

            first = (self._buffer_idx == 0)
            if first or acc >= period - 1e-6:
                if not first:
                    acc -= period
                if acc < 0:
                    acc = 0.0

                self.buffer.append(rgb.transpose(2, 0, 1))
                self._buffer_idx += 1
                append_times.append(now)

                if len(append_times) >= 2:
                    span = append_times[-1] - append_times[0]
                    if span > 0:
                        self._actual_fps = (len(append_times) - 1) / span

                interval = max(1, int(self._infer_interval))
                if self._buffer_idx % interval == 0 and len(self.buffer) == T_FRAMES:
                    with torch.no_grad():
                        x = torch.from_numpy(np.stack(list(self.buffer))).unsqueeze(0).to(DEVICE)
                        probs = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()
                    last_probs = probs

                if self._buffer_idx % 5 == 1:
                    self.root.after(0, self._update_cam_status)

            if len(self.buffer) > 0:
                last_rgb = (self.buffer[-1].transpose(1, 2, 0) * 255).astype(np.uint8)
                self.root.after(0, self._render_views, last_rgb, last_probs)

    def _update_cam_status(self):
        if not self.cam_active:
            return
        self.test_status.set(
            f"Камера → буфер: {self._actual_fps:.1f} fps (цель {self._cam_fps}) | "
            f"{len(self.buffer)}/{T_FRAMES} кадров"
        )

    def _render_views(self, frame_rgb, probs):
        self._last_frame = frame_rgb
        self._last_probs = probs

        ov = frame_rgb.copy()
        if probs is not None:
            mask = (probs > self._thr).astype(np.uint8)
            self._last_mask = mask
            if self.show_outline_test_var.get():
                cnts, _ = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cnts, -1, (0, 255, 0), 1)
        else:
            self._last_mask = None
        ov = cv2.resize(ov, (320, 320), interpolation=cv2.INTER_NEAREST)
        self._set_image(self.preview_lbl2, ov)

        if probs is not None:
            g = np.clip(probs * 255.0, 0, 255).astype(np.uint8)
        else:
            g = np.zeros((H_IMG, W_IMG), np.uint8)
        g = cv2.resize(g, (320, 320), interpolation=cv2.INTER_NEAREST)
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        self._set_image(self.gray_lbl, g)

    def _set_image(self, label, rgb):
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        label.config(image=photo)
        label.image = photo

    def test_synthetic(self):
        frames, masks = generate_scene(cfg=self.gen_cfg)
        with torch.no_grad():
            x = torch.from_numpy(frames).unsqueeze(0).to(DEVICE)
            probs = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()

        last_rgb = (frames[-1].transpose(1, 2, 0) * 255).astype(np.uint8)
        self._render_views(last_rgb, probs)

        gt = masks[-1]
        gt_img = cv2.resize((gt * 255).astype(np.uint8), (320, 320),
                            interpolation=cv2.INTER_NEAREST)
        self._set_image(self.result_lbl, cv2.cvtColor(gt_img, cv2.COLOR_GRAY2RGB))
        self.test_status.set("Синтетический тест выполнен")

    def close(self):
        self.cam_active = False
        self.training_active = False
        self.trainer.stop_event.set()
        if self.anim_player is not None:
            self.anim_player.close()
        if self.cam_thread is not None:
            try:
                self.cam_thread.join(timeout=1.0)
            except Exception:
                pass
        if self.cam:
            self.cam.release()
        self.root.destroy()