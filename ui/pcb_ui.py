import json
import logging
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import yaml
from tkinter import filedialog

import customtkinter as ctk


APP_TITLE = "PCB YOLO Pipeline"
APP_SUBTITLE = "Visual setup and one-click runs for dataset, training, export, and inference"
APP_VERSION = "v1.2"

ACCENT = "#2d7ff9"
ACCENT_DARK = "#1f5fc6"
DANGER = "#b23b3b"
CARD_BG = "#1b1f27"
CARD_BG_LIGHT = "#f4f6fb"
TEXT_MUTED = "#9aa4b2"
MAX_RETRIES = 5
RETRY_DELAY = 1.0


class QueueLogHandler(logging.Handler):
    def __init__(self, log_q):
        super().__init__()
        self.log_q = log_q

    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_q.put(msg + "\n")
        except Exception:
            pass


def find_python_exe(root):
    candidate = os.path.join(root, "image_process", "Scripts", "python.exe")
    if os.path.exists(candidate):
        return candidate
    return os.path.join(root, "pcb_yolo", "image_process", "Scripts", "python.exe")


def abs_path(path, root):
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(root, path))


class PipelineUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1260x760")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.root_dir = os.path.dirname(os.path.abspath(__file__))
        self.repo_root = os.path.dirname(self.root_dir)
        self.state_file = os.path.join(self.repo_root, ".pcb_ui_state.json")

        self.last_exit_code = None
        self.is_running = False
        self.pipeline_running = False
        self.stop_event = threading.Event()
        self._step_progress_total = None
        self._step_progress_value = 0
        self._train_total_epochs = None
        self._train_progress_init = False
        self.log_q = queue.Queue()
        self.active_step = None
        self.active_steps = []
        self.completed_steps = 0

        self._ensure_pcb_yolo_path()
        self._build_layout()
        self._load_state()
        self._poll_logs()
        self._refresh_artifacts()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(self, width=280, corner_radius=12)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_rowconfigure(18, weight=1)

        brand = ctk.CTkFrame(sidebar, corner_radius=12, fg_color=CARD_BG)
        brand.grid(row=0, column=0, padx=16, pady=(18, 10), sticky="ew")
        brand.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            brand, text="PCB YOLO", font=ctk.CTkFont(size=22, weight="bold")
        ).grid(row=0, column=0, padx=14, pady=(12, 2), sticky="w")
        ctk.CTkLabel(
            brand, text="Defect Detection Suite", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED
        ).grid(row=1, column=0, padx=14, pady=(0, 6), sticky="w")
        ctk.CTkLabel(
            brand, text=f"{APP_SUBTITLE}  |  {APP_VERSION}", font=ctk.CTkFont(size=10), text_color=TEXT_MUTED, wraplength=220
        ).grid(row=2, column=0, padx=14, pady=(0, 12), sticky="w")

        self.btn_run_all = ctk.CTkButton(
            sidebar,
            text="Run Full Pipeline >>",
            fg_color=ACCENT,
            hover_color=ACCENT_DARK,
            command=self.run_full_pipeline,
        )
        self.btn_run_all.grid(row=1, column=0, padx=18, pady=(0, 8), sticky="ew")

        self.btn_stop = ctk.CTkButton(
            sidebar,
            text="Stop Current !!",
            fg_color=DANGER,
            hover_color="#8f2f2f",
            command=self.stop_proc,
        )
        self.btn_stop.grid(row=2, column=0, padx=18, pady=(0, 12), sticky="ew")

        self.btn_wizard = ctk.CTkButton(
            sidebar,
            text="Guided Setup >>",
            border_width=1,
            fg_color="transparent",
            text_color=ACCENT,
            hover_color="#1a2538",
            command=self.open_setup_wizard,
        )
        self.btn_wizard.grid(row=3, column=0, padx=18, pady=(0, 16), sticky="ew")

        ctk.CTkLabel(
            sidebar, text="Python", font=ctk.CTkFont(size=12, weight="bold")
        ).grid(row=4, column=0, padx=18, pady=(2, 4), sticky="w")
        self.python_entry = ctk.CTkEntry(sidebar, placeholder_text="Path to python.exe")
        self.python_entry.grid(row=5, column=0, padx=18, pady=(0, 8), sticky="ew")

        self.pipeline_progress = ctk.CTkProgressBar(sidebar)
        self.pipeline_progress.set(0)
        self.pipeline_progress.grid(row=6, column=0, padx=18, pady=(6, 2), sticky="ew")
        self.pipeline_progress_label = ctk.CTkLabel(
            sidebar, text="Pipeline progress: 0/0", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED
        )
        self.pipeline_progress_label.grid(row=7, column=0, padx=18, pady=(0, 8), sticky="w")

        self.run_progress = ctk.CTkProgressBar(sidebar)
        self.run_progress.set(0)
        self.run_progress.grid(row=8, column=0, padx=18, pady=(2, 2), sticky="ew")
        self.run_progress_label = ctk.CTkLabel(
            sidebar, text="Step status: idle", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED
        )
        self.run_progress_label.grid(row=9, column=0, padx=18, pady=(0, 6), sticky="w")

        self.theme_toggle = ctk.CTkSwitch(
            sidebar, text="Light Mode", command=self.toggle_theme
        )
        self.theme_toggle.grid(row=10, column=0, padx=18, pady=(2, 12), sticky="w")

        ctk.CTkLabel(
            sidebar, text="Logs", font=ctk.CTkFont(size=12, weight="bold")
        ).grid(row=11, column=0, padx=18, pady=(6, 4), sticky="w")
        self.log_box = ctk.CTkTextbox(sidebar, height=180)
        self.log_box.grid(row=12, column=0, padx=18, pady=(0, 12), sticky="ew")
        self.log_box.configure(state="disabled")

        self.status_label = ctk.CTkLabel(
            sidebar, text="Idle", font=ctk.CTkFont(size=12)
        )
        self.status_label.grid(row=13, column=0, padx=18, pady=(8, 16), sticky="w")

        main = ctk.CTkTabview(self, corner_radius=14)
        main.grid(row=0, column=1, sticky="nsew", padx=16, pady=16)

        self.tab_pipeline = main.add("Pipeline")
        self.tab_prepare = main.add("Prepare")
        self.tab_train = main.add("Train")
        self.tab_export = main.add("Export")
        self.tab_deploy = main.add("Deploy")
        self.tab_settings = main.add("Settings")

        self._build_pipeline_tab()
        self._build_prepare_tab()
        self._build_train_tab()
        self._build_export_tab()
        self._build_deploy_tab()
        self._build_settings_tab()

    def _build_pipeline_tab(self):
        frame = self.tab_pipeline
        frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            frame, text="Full Pipeline", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, padx=18, pady=(18, 8), sticky="w")
        ctk.CTkLabel(
            frame,
            text="Select the steps you want to run. Steps execute in order.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, padx=18, pady=(0, 12), sticky="w")

        status_card = ctk.CTkFrame(frame, corner_radius=12, fg_color=CARD_BG)
        status_card.grid(row=2, column=0, padx=18, pady=(0, 12), sticky="ew")
        status_card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            status_card, text="Status Board", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 8), sticky="w")

        self.step_status_labels = {}
        for idx, name in enumerate(["Prepare", "Train", "Export", "Deploy"]):
            ctk.CTkLabel(status_card, text=f"{name}:", text_color=TEXT_MUTED).grid(
                row=idx + 1, column=0, padx=12, pady=4, sticky="w"
            )
            label = ctk.CTkLabel(status_card, text="Idle")
            label.grid(row=idx + 1, column=1, padx=12, pady=4, sticky="w")
            self.step_status_labels[name.lower()] = label

        artifacts_card = ctk.CTkFrame(frame, corner_radius=12, fg_color=CARD_BG)
        artifacts_card.grid(row=3, column=0, padx=18, pady=(0, 12), sticky="ew")
        artifacts_card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            artifacts_card, text="Detected Artifacts", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 8), sticky="w")

        ctk.CTkLabel(artifacts_card, text="Dataset:", text_color=TEXT_MUTED).grid(
            row=1, column=0, padx=12, pady=4, sticky="w"
        )
        self.dataset_status_label = ctk.CTkLabel(artifacts_card, text="Unknown")
        self.dataset_status_label.grid(row=1, column=1, padx=12, pady=4, sticky="w")

        ctk.CTkLabel(artifacts_card, text="Trained model:", text_color=TEXT_MUTED).grid(
            row=2, column=0, padx=12, pady=4, sticky="w"
        )
        self.model_status_label = ctk.CTkLabel(artifacts_card, text="Unknown")
        self.model_status_label.grid(row=2, column=1, padx=12, pady=4, sticky="w")

        ctk.CTkLabel(artifacts_card, text="Exported model:", text_color=TEXT_MUTED).grid(
            row=3, column=0, padx=12, pady=4, sticky="w"
        )
        self.export_status_label = ctk.CTkLabel(artifacts_card, text="Unknown")
        self.export_status_label.grid(row=3, column=1, padx=12, pady=4, sticky="w")

        self.chk_prepare = ctk.CTkCheckBox(frame, text="1) Prepare dataset")
        self.chk_prepare.select()
        self.chk_prepare.grid(row=4, column=0, padx=18, pady=6, sticky="w")

        self.chk_train = ctk.CTkCheckBox(frame, text="2) Train model")
        self.chk_train.select()
        self.chk_train.grid(row=5, column=0, padx=18, pady=6, sticky="w")

        self.chk_export = ctk.CTkCheckBox(frame, text="3) Export model")
        self.chk_export.select()
        self.chk_export.grid(row=6, column=0, padx=18, pady=6, sticky="w")

        self.chk_deploy = ctk.CTkCheckBox(frame, text="4) Deploy / Inference")
        self.chk_deploy.select()
        self.chk_deploy.grid(row=7, column=0, padx=18, pady=6, sticky="w")

        self.auto_delete_after_train = ctk.CTkCheckBox(
            frame,
            text="Delete dataset after successful training (model must exist)",
        )
        self.auto_delete_after_train.grid(
            row=8, column=0, padx=18, pady=6, sticky="w"
        )

        ctk.CTkButton(
            frame, text="Run Selected Steps", command=self.run_full_pipeline
        ).grid(row=9, column=0, padx=18, pady=(12, 8), sticky="w")

    def _build_prepare_tab(self):
        frame = self.tab_prepare
        frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Prepare Dataset", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=18, pady=(18, 4), sticky="w")
        ctk.CTkLabel(
            frame,
            text="Use a local dataset or download from Roboflow with your API key.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, columnspan=2, padx=18, pady=(0, 12), sticky="w")

        ctk.CTkLabel(frame, text="Config").grid(
            row=2, column=0, padx=18, pady=6, sticky="w"
        )
        self.prepare_config = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/configs/data_config.yaml")
        self.prepare_config.grid(row=2, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_file(self.prepare_config)
        ).grid(row=2, column=2, padx=8, pady=6, sticky="w")

        self.prepare_download = ctk.CTkCheckBox(frame, text="Download from Roboflow")
        self.prepare_download.grid(row=3, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Max images (optional)").grid(
            row=4, column=0, padx=18, pady=6, sticky="w"
        )
        self.prepare_max_images = ctk.CTkEntry(frame, width=140)
        self.prepare_max_images.grid(row=4, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Split ratios (train/val/test)").grid(
            row=5, column=0, padx=18, pady=6, sticky="w"
        )
        ratios = ctk.CTkFrame(frame, fg_color="transparent")
        ratios.grid(row=5, column=1, padx=18, pady=6, sticky="w")
        self.prepare_train_ratio = ctk.CTkEntry(ratios, width=80)
        self.prepare_train_ratio.grid(row=0, column=0, padx=(0, 6))
        self.prepare_val_ratio = ctk.CTkEntry(ratios, width=80)
        self.prepare_val_ratio.grid(row=0, column=1, padx=(0, 6))
        self.prepare_test_ratio = ctk.CTkEntry(ratios, width=80)
        self.prepare_test_ratio.grid(row=0, column=2)

        ctk.CTkLabel(frame, text="Dataset dir").grid(
            row=6, column=0, padx=18, pady=6, sticky="w"
        )
        self.dataset_dir = ctk.CTkEntry(frame, placeholder_text="Detecting-the-PCB-object-3")
        self.dataset_dir.grid(row=6, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_dir(self.dataset_dir)
        ).grid(row=6, column=2, padx=8, pady=6, sticky="w")

        self.prepare_status = ctk.CTkLabel(frame, text="Status: Idle", text_color=TEXT_MUTED)
        self.prepare_status.grid(row=7, column=0, padx=18, pady=(6, 6), sticky="w")

        ctk.CTkButton(frame, text="Run Prepare", command=self.run_prepare).grid(
            row=7, column=1, padx=18, pady=12, sticky="w"
        )

        ctk.CTkButton(
            frame, text="Delete Dataset", fg_color=DANGER, hover_color="#8f2f2f", command=self.delete_dataset
        ).grid(row=8, column=1, padx=18, pady=(0, 12), sticky="w")

    def _build_train_tab(self):
        frame = self.tab_train
        frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Train Model", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=18, pady=(18, 4), sticky="w")
        ctk.CTkLabel(
            frame,
            text="Run training with a config file and optional deterministic mode.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, columnspan=2, padx=18, pady=(0, 12), sticky="w")

        ctk.CTkLabel(frame, text="Train config").grid(
            row=2, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_config = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/configs/train_config.yaml")
        self.train_config.grid(row=2, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_file(self.train_config)
        ).grid(row=2, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Seed").grid(
            row=3, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_seed = ctk.CTkEntry(frame, width=120)
        self.train_seed.grid(row=3, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Epochs").grid(
            row=4, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_epochs = ctk.CTkEntry(frame, width=120)
        self.train_epochs.grid(row=4, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Batch").grid(
            row=5, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_batch = ctk.CTkEntry(frame, width=120)
        self.train_batch.grid(row=5, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="LR0").grid(
            row=6, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_lr0 = ctk.CTkEntry(frame, width=120)
        self.train_lr0.grid(row=6, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Device").grid(
            row=7, column=0, padx=18, pady=6, sticky="w"
        )
        device_row = ctk.CTkFrame(frame, fg_color="transparent")
        device_row.grid(row=7, column=1, padx=18, pady=6, sticky="w")
        self.train_device = ctk.CTkComboBox(device_row, values=["cpu"])
        self.train_device.set("cpu")
        self.train_device.grid(row=0, column=0, padx=(0, 8))
        self.device_status = ctk.CTkLabel(
            device_row, text="GPU: unknown", text_color=TEXT_MUTED
        )
        self.device_status.grid(row=0, column=1, padx=(0, 8))
        ctk.CTkButton(
            device_row, text="Detect", width=80, command=self._refresh_device_options
        ).grid(row=0, column=2)

        ctk.CTkLabel(frame, text="Image size").grid(
            row=8, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_imgsz = ctk.CTkEntry(frame, width=120)
        self.train_imgsz.grid(row=8, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Data fraction").grid(
            row=9, column=0, padx=18, pady=6, sticky="w"
        )
        self.train_fraction = ctk.CTkEntry(frame, width=120, placeholder_text="0.1 - 1.0")
        self.train_fraction.grid(row=9, column=1, padx=18, pady=6, sticky="w")

        self.train_deterministic = ctk.CTkCheckBox(frame, text="Deterministic")
        self.train_deterministic.select()
        self.train_deterministic.grid(row=10, column=1, padx=18, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Expected model path").grid(
            row=11, column=0, padx=18, pady=6, sticky="w"
        )
        self.model_path = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/experiments/pcb_train/weights/best.pt")
        self.model_path.grid(row=11, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_file(self.model_path)
        ).grid(row=11, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Extra train args (YAML)").grid(
            row=12, column=0, padx=18, pady=6, sticky="nw"
        )
        self.train_extra = ctk.CTkTextbox(frame, height=90)
        self.train_extra.grid(row=12, column=1, padx=18, pady=6, sticky="ew")

        self.train_status = ctk.CTkLabel(frame, text="Status: Idle", text_color=TEXT_MUTED)
        self.train_status.grid(row=13, column=0, padx=18, pady=(6, 6), sticky="w")

        ctk.CTkButton(frame, text="Run Train", command=self.run_train).grid(
            row=13, column=1, padx=18, pady=12, sticky="w"
        )

    def _build_export_tab(self):
        frame = self.tab_export
        frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Export Model", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=18, pady=(18, 4), sticky="w")
        ctk.CTkLabel(
            frame,
            text="Convert the trained model for deployment formats.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, columnspan=2, padx=18, pady=(0, 12), sticky="w")

        ctk.CTkLabel(frame, text="Model path").grid(
            row=2, column=0, padx=18, pady=6, sticky="w"
        )
        self.export_model = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/experiments/pcb_train/weights/best.pt")
        self.export_model.grid(row=2, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_file(self.export_model)
        ).grid(row=2, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Format").grid(
            row=3, column=0, padx=18, pady=6, sticky="w"
        )
        self.export_format = ctk.CTkComboBox(frame, values=["onnx", "torchscript"])
        self.export_format.set("onnx")
        self.export_format.grid(row=3, column=1, padx=18, pady=6, sticky="w")

        self.export_status = ctk.CTkLabel(frame, text="Status: Idle", text_color=TEXT_MUTED)
        self.export_status.grid(row=4, column=0, padx=18, pady=(6, 6), sticky="w")

        ctk.CTkButton(frame, text="Run Export", command=self.run_export).grid(
            row=4, column=1, padx=18, pady=12, sticky="w"
        )

    def _build_deploy_tab(self):
        frame = self.tab_deploy
        frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Deploy / Inference", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=18, pady=(18, 4), sticky="w")
        ctk.CTkLabel(
            frame,
            text="Run predictions on images or folders and save outputs.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, columnspan=2, padx=18, pady=(0, 12), sticky="w")

        ctk.CTkLabel(frame, text="Model path").grid(
            row=2, column=0, padx=18, pady=6, sticky="w"
        )
        self.deploy_model = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/experiments/pcb_train/weights/best.pt")
        self.deploy_model.grid(row=2, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_file(self.deploy_model)
        ).grid(row=2, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Input").grid(
            row=3, column=0, padx=18, pady=6, sticky="w"
        )
        self.deploy_input = ctk.CTkEntry(frame, placeholder_text="data/mock/test/images")
        self.deploy_input.grid(row=3, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_input(self.deploy_input)
        ).grid(row=3, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Output dir").grid(
            row=4, column=0, padx=18, pady=6, sticky="w"
        )
        self.deploy_output = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/experiments/predictions")
        self.deploy_output.grid(row=4, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_dir(self.deploy_output)
        ).grid(row=4, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Deploy config").grid(
            row=5, column=0, padx=18, pady=6, sticky="w"
        )
        self.deploy_config = ctk.CTkEntry(frame, placeholder_text="pcb_yolo/configs/deploy_config.yaml")
        self.deploy_config.grid(row=5, column=1, padx=18, pady=6, sticky="ew")
        ctk.CTkButton(
            frame, text="Browse", command=lambda: self._browse_file(self.deploy_config)
        ).grid(row=5, column=2, padx=8, pady=6, sticky="w")

        ctk.CTkLabel(frame, text="Extra deploy args (YAML)").grid(
            row=6, column=0, padx=18, pady=6, sticky="nw"
        )
        self.deploy_extra = ctk.CTkTextbox(frame, height=90)
        self.deploy_extra.grid(row=6, column=1, padx=18, pady=6, sticky="ew")

        self.deploy_status = ctk.CTkLabel(frame, text="Status: Idle", text_color=TEXT_MUTED)
        self.deploy_status.grid(row=7, column=0, padx=18, pady=(6, 6), sticky="w")

        ctk.CTkButton(frame, text="Run Deploy", command=self.run_deploy).grid(
            row=7, column=1, padx=18, pady=12, sticky="w"
        )

    def _build_settings_tab(self):
        frame = self.tab_settings
        frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            frame, text="Settings", font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, padx=18, pady=(18, 4), sticky="w")

        note = (
            "This UI runs pipeline functions directly (no subprocess).\n"
            "Make sure dependencies are installed in the selected Python env.\n"
            "ONNX export requires: onnx, onnxslim, onnxruntime or onnxruntime-gpu."
        )
        ctk.CTkLabel(frame, text=note, justify="left").grid(
            row=1, column=0, padx=18, pady=8, sticky="w"
        )

        settings_card = ctk.CTkFrame(frame, corner_radius=12, fg_color=CARD_BG)
        settings_card.grid(row=2, column=0, padx=18, pady=(6, 12), sticky="ew")
        settings_card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            settings_card, text="Runtime Settings", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 8), sticky="w")

        ctk.CTkLabel(settings_card, text="Retry attempts", text_color=TEXT_MUTED).grid(
            row=1, column=0, padx=12, pady=6, sticky="w"
        )
        self.retry_attempts = ctk.CTkEntry(settings_card, width=120)
        self.retry_attempts.grid(row=1, column=1, padx=12, pady=6, sticky="w")

        ctk.CTkLabel(settings_card, text="Retry delay (sec)", text_color=TEXT_MUTED).grid(
            row=2, column=0, padx=12, pady=6, sticky="w"
        )
        self.retry_delay = ctk.CTkEntry(settings_card, width=120)
        self.retry_delay.grid(row=2, column=1, padx=12, pady=6, sticky="w")

        self.show_cli_hints = ctk.CTkCheckBox(
            settings_card, text="Show CLI command hints"
        )
        self.show_cli_hints.grid(row=3, column=0, columnspan=2, padx=12, pady=6, sticky="w")

        self.auto_refresh_artifacts = ctk.CTkCheckBox(
            settings_card, text="Auto refresh detected artifacts"
        )
        self.auto_refresh_artifacts.grid(row=4, column=0, columnspan=2, padx=12, pady=6, sticky="w")

        self.deploy_stream = ctk.CTkCheckBox(
            settings_card, text="Stream deploy inference (progress bar)"
        )
        self.deploy_stream.grid(row=5, column=0, columnspan=2, padx=12, pady=6, sticky="w")

    def _ensure_pcb_yolo_path(self):
        pcb_path = os.path.join(self.repo_root, "pcb_yolo")
        if pcb_path not in sys.path:
            sys.path.insert(0, pcb_path)
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [pcb_path, os.environ.get("PYTHONPATH", "")]
        ).strip(os.pathsep)

    def _ensure_log_handler(self):
        logger = logging.getLogger("pcb_yolo")
        for handler in logger.handlers:
            if isinstance(handler, QueueLogHandler):
                return
        handler = QueueLogHandler(self.log_q)
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

        ul_logger = logging.getLogger("ultralytics")
        if not any(isinstance(h, QueueLogHandler) for h in ul_logger.handlers):
            ul_handler = QueueLogHandler(self.log_q)
            ul_handler.setLevel(logging.INFO)
            ul_handler.setFormatter(formatter)
            ul_logger.addHandler(ul_handler)

    def _refresh_device_options(self, saved_device=None):
        options = ["cpu"]
        status_text = "GPU: unknown"
        try:
            import torch

            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                options.extend([str(i) for i in range(count)])
                status_text = f"GPU: {count} available"
            else:
                status_text = "GPU: not available"
        except Exception:
            status_text = "GPU: torch not available"

        if saved_device and saved_device not in options:
            options.append(saved_device)

        self.train_device.configure(values=options)
        selected = saved_device or self.train_device.get()
        if selected not in options:
            selected = "cpu"
        self.train_device.set(selected)
        self.device_status.configure(text=status_text)

    def _get_retry_config(self, label):
        attempts_raw = self.retry_attempts.get().strip() if hasattr(self, "retry_attempts") else ""
        delay_raw = self.retry_delay.get().strip() if hasattr(self, "retry_delay") else ""

        attempts = None
        if attempts_raw:
            try:
                attempts = int(attempts_raw)
            except ValueError:
                self._show_failure_dialog(label, "Retry attempts must be an integer.")
                return None, None
            if attempts <= 0:
                self._show_failure_dialog(label, "Retry attempts must be >= 1.")
                return None, None
        else:
            attempts = MAX_RETRIES

        delay = None
        if delay_raw:
            try:
                delay = float(delay_raw)
            except ValueError:
                self._show_failure_dialog(label, "Retry delay must be a number.")
                return None, None
            if delay < 0:
                self._show_failure_dialog(label, "Retry delay must be >= 0.")
                return None, None
        else:
            delay = RETRY_DELAY

        return attempts, delay

    def _format_bytes(self, size):
        if size is None:
            return "?"
        units = ["B", "KB", "MB", "GB", "TB"]
        value = float(size)
        idx = 0
        while value >= 1024 and idx < len(units) - 1:
            value /= 1024.0
            idx += 1
        return f"{value:.1f} {units[idx]}"

    def _format_mtime(self, path):
        try:
            ts = os.path.getmtime(path)
        except OSError:
            return "unknown time"
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))

    def _init_step_progress(self, total, label_prefix="Step progress"):
        self._step_progress_total = max(int(total), 1)
        self._step_progress_value = 0

        def update():
            self.run_progress.stop()
            self.run_progress.configure(mode="determinate")
            self.run_progress.set(0)
            self.run_progress_label.configure(
                text=f"{label_prefix}: 0/{self._step_progress_total}"
            )

        self.after(0, update)

    def _update_step_progress(self, value, label_prefix="Step progress"):
        self._step_progress_value = min(value, self._step_progress_total or value)
        total = self._step_progress_total or 1
        progress = min(1, self._step_progress_value / total)

        def update():
            self.run_progress.set(progress)
            self.run_progress_label.configure(
                text=f"{label_prefix}: {self._step_progress_value}/{total}"
            )

        self.after(0, update)

    def _reset_step_progress(self):
        self._step_progress_total = None
        self._step_progress_value = 0
        self._train_total_epochs = None
        self._train_progress_init = False

    def _maybe_update_train_progress(self, line):
        if self.active_step != "train":
            return
        if not self._train_total_epochs:
            return
        match = None
        for token in ["/", " / "]:
            if token in line:
                match = token
                break
        if not match:
            return
        parts = line.replace("Epoch", "").replace("epoch", "").strip().split()
        for part in parts:
            if "/" in part:
                try:
                    cur_str, total_str = part.split("/", 1)
                    cur = int(cur_str)
                    total = int(total_str)
                except ValueError:
                    continue
                if total == self._train_total_epochs:
                    if not self._train_progress_init:
                        self._init_step_progress(total, label_prefix="Epochs")
                        self._train_progress_init = True
                    self._update_step_progress(cur, label_prefix="Epochs")
                    return

    def _resolve_dataset_path(self):
        cfg_path = abs_path(self.prepare_config.get().strip(), self.repo_root)
        if cfg_path and os.path.exists(cfg_path):
            try:
                from src.utils.helpers import load_yaml
                self._ensure_pcb_yolo_path()
                cfg = load_yaml(cfg_path) or {}
                dataset_path = cfg.get("path")
                if dataset_path:
                    return abs_path(dataset_path, self.repo_root)
            except Exception:
                pass
        dataset_entry = self.dataset_dir.get().strip()
        return abs_path(dataset_entry, self.repo_root) if dataset_entry else ""

    def _resolve_export_path(self):
        model_path = abs_path(self.export_model.get().strip(), self.repo_root)
        if not model_path:
            return ""
        fmt = (self.export_format.get().strip() or "onnx").lower()
        root, ext = os.path.splitext(model_path)
        if fmt == "onnx":
            return f"{root}.onnx"
        if fmt == "torchscript":
            return f"{root}.torchscript"
        if ext:
            return f"{root}.{fmt}"
        return f"{model_path}.{fmt}"

    def _refresh_artifacts(self):
        if hasattr(self, "auto_refresh_artifacts") and not self.auto_refresh_artifacts.get():
            return
        dataset_path = self._resolve_dataset_path()
        model_path = abs_path(self.model_path.get().strip(), self.repo_root)
        export_path = self._resolve_export_path()

        self.dataset_status_label.configure(
            text=self._format_dataset_info(dataset_path)
        )
        self.model_status_label.configure(text=self._format_file_info(model_path))
        self.export_status_label.configure(text=self._format_file_info(export_path))

    def _count_images(self, root):
        if not root or not os.path.exists(root):
            return 0
        exts = {".jpg", ".jpeg", ".png"}
        count = 0
        for _, _, files in os.walk(root):
            for name in files:
                if os.path.splitext(name)[1].lower() in exts:
                    count += 1
        return count

    def _format_dataset_info(self, dataset_path):
        if not dataset_path or not os.path.exists(dataset_path):
            return "Missing"
        if os.path.isfile(dataset_path):
            size = self._format_bytes(os.path.getsize(dataset_path))
            mtime = self._format_mtime(dataset_path)
            return f"Found: {dataset_path} ({size}, {mtime})"

        train_dir = os.path.join(dataset_path, "train", "images")
        val_dir = os.path.join(dataset_path, "val", "images")
        valid_dir = os.path.join(dataset_path, "valid", "images")
        test_dir = os.path.join(dataset_path, "test", "images")

        train_count = self._count_images(train_dir)
        val_count = self._count_images(val_dir) if os.path.exists(val_dir) else self._count_images(valid_dir)
        test_count = self._count_images(test_dir)
        total = train_count + val_count + test_count
        mtime = self._format_mtime(dataset_path)
        return (
            f"Found: {dataset_path} "
            f"(train {train_count}, val {val_count}, test {test_count}, total {total}, {mtime})"
        )

    def _format_file_info(self, path):
        if not path or not os.path.exists(path):
            return "Missing"
        size = self._format_bytes(os.path.getsize(path))
        mtime = self._format_mtime(path)
        return f"Found: {path} ({size}, {mtime})"

    def _count_inference_images(self, input_path):
        if not input_path:
            return None
        exts = {".jpg", ".jpeg", ".png"}
        if os.path.isdir(input_path):
            count = 0
            for root, _, files in os.walk(input_path):
                for name in files:
                    if os.path.splitext(name)[1].lower() in exts:
                        count += 1
            return count
        if os.path.isfile(input_path):
            if os.path.splitext(input_path)[1].lower() in exts:
                return 1
        return None

    def _deploy_with_progress(self, model_path, input_path, output_dir, deploy_cfg):
        from src.inference.detector import PCBDetector
        from src.utils.helpers import save_json

        detector = PCBDetector(model_path, deploy_cfg)
        if output_dir and not os.path.isabs(output_dir):
            output_dir = os.path.abspath(output_dir)

        total = self._count_inference_images(input_path)
        if total == 0 and os.path.isdir(input_path):
            self.log_q.put("\n[deploy failed: no images found in input directory]\n")
            return False
        if total and total > 0:
            self._init_step_progress(total, label_prefix="Deploy")
        else:
            self.after(0, self.run_progress.configure, {"mode": "indeterminate"})
            self.run_progress.start()
            self.run_progress_label.configure(text="Deploy: running")

        results_iter = detector.model.predict(
            source=input_path,
            conf=deploy_cfg.get("conf_threshold", 0.25),
            iou=deploy_cfg.get("iou_threshold", 0.45),
            imgsz=deploy_cfg.get("imgsz", 640),
            device=deploy_cfg.get("device", "cpu"),
            save=True if output_dir else False,
            project=output_dir if output_dir else None,
            name="predictions",
            exist_ok=True,
            stream=True,
        )

        detection_metadata = []
        processed = 0
        for result in results_iter:
            path = result.path
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            names = result.names

            meta = {"image": os.path.basename(path), "detections": []}
            for i in range(len(boxes_xyxy)):
                x1, y1, x2, y2 = boxes_xyxy[i]
                w = x2 - x1
                h = y2 - y1
                meta["detections"].append(
                    {
                        "class": names[int(classes[i])],
                        "score": round(float(scores[i]), 4),
                        "bbox": [
                            round(float(x1), 2),
                            round(float(y1), 2),
                            round(float(w), 2),
                            round(float(h), 2),
                        ],
                    }
                )
            detection_metadata.append(meta)
            processed += 1
            if total and total > 0:
                self._update_step_progress(processed, label_prefix="Deploy")

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            save_json(detection_metadata, os.path.join(output_dir, "detections.json"))

        return True

    def _quote_cli_arg(self, value):
        if value is None:
            return ""
        if any(ch.isspace() for ch in value):
            return f"\"{value}\""
        return value

    def _format_cli(self, parts):
        return " ".join(self._quote_cli_arg(str(p)) for p in parts if p)

    def _show_dialog(self, title, message, kind="error"):
        dialog = ctk.CTkToplevel(self)
        dialog.title(title)
        dialog.geometry("560x260")
        dialog.resizable(False, False)
        dialog.grab_set()

        header_color = DANGER if kind == "error" else ACCENT
        header = ctk.CTkFrame(dialog, fg_color=header_color, corner_radius=8)
        header.pack(fill="x", padx=16, pady=(16, 8))
        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="white",
        ).pack(padx=12, pady=8, anchor="w")

        body = ctk.CTkTextbox(dialog, height=120)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        body.insert("end", message)
        body.configure(state="disabled")

        btn = ctk.CTkButton(dialog, text="OK", command=dialog.destroy)
        btn.pack(padx=16, pady=(0, 16), anchor="e")

    def _show_error_dialog(self, step_key, label, exc):
        tb = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
        last = tb[-1] if tb else None
        if last:
            file_path = last.filename
            try:
                file_path = os.path.relpath(file_path, self.repo_root)
            except ValueError:
                pass
            location = f"{file_path}:{last.lineno} ({last.name})"
        else:
            location = "Unknown location"

        msg = (
            f"Pipeline section: {label}\n"
            f"Location: {location}\n"
            f"Error: {type(exc).__name__}: {exc}"
        )

        self.log_q.put(f"\n[{label} ERROR] {location}\n{type(exc).__name__}: {exc}\n")
        self.after(0, self._show_dialog, "Pipeline Error", msg, "error")

    def _show_failure_dialog(self, label, details):
        msg = f"Pipeline section: {label}\n{details}"
        self.log_q.put(f"\n[{label} FAILED] {details}\n")
        self.after(0, self._show_dialog, "Pipeline Failed", msg, "warning")

    def _execute_step(self, step_key, label, func, cli_hint, on_done=None):
        self._ensure_pcb_yolo_path()
        self._ensure_log_handler()
        self.is_running = True
        self.last_exit_code = None
        self._reset_step_progress()
        if step_key == "train":
            self._train_total_epochs = getattr(self, "_current_train_epochs", None)

        self.active_step = step_key
        self.status_label.configure(text=f"Running: {label}")
        self._set_step_status(step_key, "Running")
        self.run_progress.configure(mode="indeterminate")
        self.run_progress.start()
        self.run_progress_label.configure(text=f"Step status: running {label}")

        attempts, delay = self._get_retry_config(label)
        if attempts is None:
            self.last_exit_code = 1
            self.is_running = False
            return False

        if cli_hint and (not hasattr(self, "show_cli_hints") or bool(self.show_cli_hints.get())):
            self.log_q.put(f"\n$ {cli_hint}\n")
            self.log_q.put("[ui] Running in-process function (not CLI)\n")

        success = False
        for attempt in range(1, attempts + 1):
            if self.stop_event.is_set():
                self.log_q.put("\n[step stopped by user]\n")
                break
            try:
                self.log_q.put(f"[{label}] attempt {attempt}/{attempts}\n")
                result = func()
                if result is False:
                    self.log_q.put(
                        f"[{label}] attempt {attempt} failed (no exception)\n"
                    )
                    if attempt < attempts:
                        time.sleep(delay)
                        continue
                    self._show_failure_dialog(
                        label, f"Failed after {attempts} attempts."
                    )
                    success = False
                else:
                    success = True
                break
            except Exception as exc:
                self._show_error_dialog(step_key, label, exc)
                success = False
                break

        self.last_exit_code = 0 if success else 1
        self.log_q.put(f"\n[exit code {self.last_exit_code}]\n")
        self.status_label.configure(text="Idle")
        self.run_progress.stop()
        self.run_progress.set(0)
        if success:
            self._set_step_status(step_key, "Success")
            self.completed_steps += 1
        elif self.stop_event.is_set():
            self._set_step_status(step_key, "Stopped")
        else:
            self._set_step_status(step_key, "Failed")
        self._update_pipeline_progress()
        self._refresh_artifacts()
        self.run_progress_label.configure(text="Step status: idle")
        self.is_running = False

        if on_done:
            try:
                on_done(success)
            except Exception as exc:
                self._show_error_dialog(step_key, f"{label} (post-step)", exc)

        return success

    def _run_step_async(self, step_key, label, func, cli_hint, on_done=None):
        if self.pipeline_running or self.is_running:
            self.log_q.put("\n[busy: another step is running]\n")
            return
        self.stop_event.clear()
        self.active_steps = [step_key]
        self.completed_steps = 0
        self._update_pipeline_progress()

        def worker():
            self._execute_step(step_key, label, func, cli_hint, on_done=on_done)

        threading.Thread(target=worker, daemon=True).start()

    def _browse_file(self, entry):
        path = filedialog.askopenfilename()
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)

    def _browse_dir(self, entry):
        path = filedialog.askdirectory()
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)

    def _browse_input(self, entry):
        path = filedialog.askopenfilename()
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)

    def _append_log(self, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _poll_logs(self):
        try:
            while True:
                line = self.log_q.get_nowait()
                self._append_log(line)
                self._maybe_update_train_progress(line)
        except queue.Empty:
            pass
        self.after(100, self._poll_logs)

    def _require_inputs(self, phase_name, required_pairs):
        missing = []
        for label, value in required_pairs:
            if not value:
                missing.append(label)

        if missing:
            self.log_q.put(
                f"\n[{phase_name} skipped: missing required input(s): {', '.join(missing)}]\n"
            )
            return False
        return True

    def stop_proc(self):
        if self.is_running or self.pipeline_running:
            self.stop_event.set()
            self._append_log(
                "\n[stop requested: will stop after current attempt]\n"
            )
            if self.active_step:
                self._set_step_status(self.active_step, "Stopping")
        else:
            self._append_log("\n[no active process]\n")

    def _stratified_split_with_progress(
        self,
        image_dir,
        label_dir,
        output_dir,
        train_ratio,
        val_ratio,
        test_ratio,
        seed,
        max_images=None,
    ):
        from glob import glob
        import random

        random.seed(seed)
        image_exts = ["*.jpg", "*.jpeg", "*.png"]
        images = []
        for ext in image_exts:
            images.extend(glob(os.path.join(image_dir, ext)))
        images = sorted(images)

        data = []
        for img_path in images:
            base = os.path.basename(img_path).rsplit(".", 1)[0]
            lbl_path = os.path.join(label_dir, base + ".txt")
            if os.path.exists(lbl_path):
                data.append((img_path, lbl_path))

        if not data:
            self.log_q.put(
                f"\n[prepare failed: no valid images/labels in {image_dir}]\n"
            )
            return False

        random.shuffle(data)
        if max_images is not None:
            data = data[:max_images]

        n = len(data)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            "train": data[:n_train],
            "val": data[n_train : n_train + n_val],
            "test": data[n_train + n_val :],
        }

        total_items = sum(len(items) for items in splits.values())
        self._init_step_progress(total_items, label_prefix="Prepare")
        copied = 0

        for split_name, split_data in splits.items():
            if self.stop_event.is_set():
                return False
            split_img_dir = os.path.join(output_dir, split_name, "images")
            split_lbl_dir = os.path.join(output_dir, split_name, "labels")
            os.makedirs(split_img_dir, exist_ok=True)
            os.makedirs(split_lbl_dir, exist_ok=True)

            for img_path, lbl_path in split_data:
                if self.stop_event.is_set():
                    return False
                shutil.copy(img_path, os.path.join(split_img_dir, os.path.basename(img_path)))
                shutil.copy(lbl_path, os.path.join(split_lbl_dir, os.path.basename(lbl_path)))
                copied += 1
                if copied % 10 == 0 or copied == total_items:
                    self._update_step_progress(copied, label_prefix="Prepare")

        return True

    def _prepare_step_spec(self):
        cfg = abs_path(self.prepare_config.get().strip(), self.repo_root)
        if not self._require_inputs("prepare", [("config", cfg)]):
            return None
        download = bool(self.prepare_download.get())
        max_images_raw = self.prepare_max_images.get().strip()
        try:
            max_images = int(max_images_raw) if max_images_raw else None
            if max_images is not None and max_images <= 0:
                raise ValueError
        except ValueError:
            self._show_failure_dialog("Prepare", "Max images must be a positive integer.")
            return None

        def _parse_ratio(entry, fallback, label):
            raw = entry.get().strip()
            if not raw:
                return fallback
            try:
                value = float(raw)
            except ValueError:
                self._show_failure_dialog("Prepare", f"{label} ratio must be a number.")
                return None
            if value <= 0:
                self._show_failure_dialog("Prepare", f"{label} ratio must be > 0.")
                return None
            return value

        train_ratio = _parse_ratio(self.prepare_train_ratio, 0.7, "Train")
        val_ratio = _parse_ratio(self.prepare_val_ratio, 0.2, "Val")
        test_ratio = _parse_ratio(self.prepare_test_ratio, 0.1, "Test")
        if None in (train_ratio, val_ratio, test_ratio):
            return None
        ratio_sum = train_ratio + val_ratio + test_ratio
        if abs(ratio_sum - 1.0) > 0.01:
            self._show_failure_dialog(
                "Prepare",
                "Train/Val/Test ratios must sum to 1.0.",
            )
            return None

        cli_hint = self._format_cli(
            [
                "python",
                "-m",
                "scripts.prepare_dataset",
                "--config",
                cfg,
                "--download" if download else "",
            ]
        )

        def task():
            from scripts import prepare_dataset as prep
            from src.utils.helpers import load_yaml
            self._ensure_log_handler()

            if cfg and not os.path.exists(cfg):
                self.log_q.put(f"\n[prepare failed: config not found: {cfg}]\n")
                return False
            config = load_yaml(cfg) if cfg else {}

            if download:
                api_key = os.getenv("ROBOFLOW_API_KEY")
                if not api_key:
                    api_key = "RQ8VEYbqIq2vDmkcfJ6t"
                    self.log_q.put(
                        "\n[prepare failed: ROBOFLOW_API_KEY not set in environment]\n"
                    )
                    return False
                workspace = config.get("roboflow", {}).get(
                    "workspace", "arshiasbn-4s0xh"
                )
                project_name = config.get("roboflow", {}).get(
                    "project", "detecting-the-pcb-object"
                )
                version = config.get("roboflow", {}).get("version", 2)
                location = prep.download_dataset(
                    api_key, workspace, project_name, version
                )
                return bool(location)

            raw_path = config.get("raw_data_path", "data/raw")
            output_path = config.get("path", "data")
            img_dir = os.path.join(raw_path, "images")
            lbl_dir = os.path.join(raw_path, "labels")
            if not (os.path.exists(img_dir) and os.path.exists(lbl_dir)):
                self.log_q.put(
                    f"\n[prepare failed: raw data not found at {img_dir} / {lbl_dir}]\n"
                )
                return False
            seed = config.get("seed", 42)
            ok = self._stratified_split_with_progress(
                img_dir,
                lbl_dir,
                output_path,
                train_ratio,
                val_ratio,
                test_ratio,
                seed,
                max_images=max_images,
            )
            return ok

        return ("prepare", "Prepare", task, cli_hint)

    def _train_step_spec(self):
        cfg = abs_path(self.train_config.get().strip(), self.repo_root)
        if not self._require_inputs("train", [("train config", cfg)]):
            return None
        try:
            seed = int(self.train_seed.get().strip() or "42")
        except ValueError:
            self._show_failure_dialog("Train", "Seed must be an integer.")
            return None

        def _parse_int(entry, label):
            raw = entry.get().strip()
            if not raw:
                return None
            try:
                return int(raw)
            except ValueError:
                self._show_failure_dialog("Train", f"{label} must be an integer.")
                return None

        def _parse_float(entry, label):
            raw = entry.get().strip()
            if not raw:
                return None
            try:
                return float(raw)
            except ValueError:
                self._show_failure_dialog("Train", f"{label} must be a number.")
                return None

        epochs = _parse_int(self.train_epochs, "Epochs")
        batch = _parse_int(self.train_batch, "Batch")
        imgsz = _parse_int(self.train_imgsz, "Image size")
        lr0 = _parse_float(self.train_lr0, "LR0")
        fraction = _parse_float(self.train_fraction, "Data fraction")

        if fraction is not None and not (0 < fraction <= 1):
            self._show_failure_dialog("Train", "Data fraction must be between 0 and 1.")
            return None

        device = self.train_device.get().strip()
        if device and device != "cpu":
            try:
                import torch

                if not torch.cuda.is_available():
                    self._show_failure_dialog(
                        "Train",
                        "GPU selected but CUDA is not available. Choose CPU or install CUDA-enabled PyTorch.",
                    )
                    return None
            except Exception:
                self._show_failure_dialog(
                    "Train",
                    "GPU selected but PyTorch CUDA is not available. Choose CPU or install CUDA-enabled PyTorch.",
                )
                return None

        extra_text = self.train_extra.get("1.0", "end").strip()
        extra_overrides = None
        if extra_text:
            try:
                extra_overrides = yaml.safe_load(extra_text)
            except Exception:
                self._show_failure_dialog("Train", "Extra train args must be valid YAML.")
                return None
            if extra_overrides is not None and not isinstance(extra_overrides, dict):
                self._show_failure_dialog("Train", "Extra train args must be a YAML dictionary.")
                return None

        deterministic = bool(self.train_deterministic.get())
        data_cfg = abs_path("pcb_yolo/configs/data_config.yaml", self.repo_root)
        model_cfg = abs_path("pcb_yolo/configs/model_config.yaml", self.repo_root)

        try:
            if os.path.exists(cfg):
                with open(cfg, "r", encoding="utf-8") as f:
                    train_cfg_file = yaml.safe_load(f) or {}
            else:
                train_cfg_file = {}
        except Exception:
            train_cfg_file = {}
        if epochs is None:
            epochs = train_cfg_file.get("epochs")
        self._current_train_epochs = epochs

        cli_hint = self._format_cli(
            [
                "python",
                "-m",
                "scripts.train",
                "--data",
                data_cfg,
                "--model",
                model_cfg,
                "--train",
                cfg,
            ]
        )

        def task():
            from src.pipeline.train_pipeline import TrainPipeline
            from src.train import set_global_seeds
            self._ensure_log_handler()

            if not os.path.exists(cfg):
                self.log_q.put(f"\n[train failed: config not found: {cfg}]\n")
                return False
            if not os.path.exists(data_cfg) or not os.path.exists(model_cfg):
                self.log_q.put(
                    "\n[train failed: data/model config not found]\n"
                )
                return False
            set_global_seeds(seed)
            pipeline = TrainPipeline(data_cfg, model_cfg, cfg)
            pipeline.train_cfg["seed"] = seed
            if deterministic:
                pipeline.train_cfg["deterministic"] = True
            if epochs is not None:
                pipeline.train_cfg["epochs"] = epochs
            if batch is not None:
                pipeline.train_cfg["batch"] = batch
            if lr0 is not None:
                pipeline.train_cfg["lr0"] = lr0
            if device:
                pipeline.train_cfg["device"] = device
            if imgsz is not None:
                pipeline.train_cfg["imgsz"] = imgsz
            if fraction is not None:
                pipeline.train_cfg["fraction"] = fraction
            if extra_overrides:
                pipeline.train_cfg.update(extra_overrides)
            pipeline.run()
            return True

        return ("train", "Train", task, cli_hint)

    def _export_step_spec(self):
        model = abs_path(self.export_model.get().strip(), self.repo_root)
        if not self._require_inputs("export", [("model path", model)]):
            return None
        fmt = self.export_format.get().strip() or "onnx"
        cli_hint = self._format_cli(
            ["python", "-m", "src.export", "--model", model, "--format", fmt]
        )

        def task():
            from src.export import export_model
            self._ensure_log_handler()

            self._init_step_progress(1, label_prefix="Export")
            exported = export_model(model, fmt)
            if exported is not None:
                self._update_step_progress(1, label_prefix="Export")
                return True
            return False

        return ("export", "Export", task, cli_hint)

    def _deploy_step_spec(self):
        model = abs_path(self.deploy_model.get().strip(), self.repo_root)
        input_path = abs_path(self.deploy_input.get().strip(), self.repo_root)
        output_dir = abs_path(self.deploy_output.get().strip(), self.repo_root)
        cfg = abs_path(self.deploy_config.get().strip(), self.repo_root)
        if not self._require_inputs(
            "deploy",
            [
                ("model path", model),
                ("input", input_path),
                ("output dir", output_dir),
                ("deploy config", cfg),
            ],
        ):
            return None

        cli_hint = self._format_cli(
            [
                "python",
                "-m",
                "scripts.deploy",
                "--input",
                input_path,
                "--output",
                output_dir,
                "--model",
                model,
                "--config",
                cfg,
            ]
        )

        def task():
            from src.pipeline.deploy_pipeline import DeployPipeline
            self._ensure_log_handler()

            extra_text = self.deploy_extra.get("1.0", "end").strip()
            extra_overrides = None
            if extra_text:
                try:
                    extra_overrides = yaml.safe_load(extra_text)
                except Exception:
                    self._show_failure_dialog(
                        "Deploy", "Extra deploy args must be valid YAML."
                    )
                    return False
                if extra_overrides is not None and not isinstance(extra_overrides, dict):
                    self._show_failure_dialog(
                        "Deploy", "Extra deploy args must be a YAML dictionary."
                    )
                    return False

            if not os.path.exists(cfg):
                self.log_q.put(f"\n[deploy failed: config not found: {cfg}]\n")
                return False
            pipeline = DeployPipeline(model, cfg)
            if extra_overrides:
                pipeline.deploy_cfg.update(extra_overrides)
            use_stream = not hasattr(self, "deploy_stream") or bool(self.deploy_stream.get())
            if use_stream:
                return self._deploy_with_progress(
                    model, input_path, output_dir, pipeline.deploy_cfg
                )
            pipeline.run_inference(input_path, output_dir)
            return True

        return ("deploy", "Deploy", task, cli_hint)

    def run_prepare(self):
        spec = self._prepare_step_spec()
        if not spec:
            return
        step_key, label, task, cli_hint = spec
        self._save_state()
        def after_done(_success):
            self._refresh_artifacts()

        self._run_step_async(step_key, label, task, cli_hint, on_done=after_done)

    def run_train(self):
        spec = self._train_step_spec()
        if not spec:
            return
        step_key, label, task, cli_hint = spec
        self._save_state()

        def after_train(success):
            if not success:
                return
            if not self.auto_delete_after_train.get():
                return
            model_path = abs_path(self.model_path.get().strip(), self.repo_root)
            if not os.path.exists(model_path):
                self.log_q.put("\n[auto-delete skipped: model path not found]\n")
                return
            self._delete_dataset_internal()

        def after_done(success):
            after_train(success)
            self._refresh_artifacts()

        self._run_step_async(step_key, label, task, cli_hint, on_done=after_done)

    def run_export(self):
        spec = self._export_step_spec()
        if not spec:
            return
        step_key, label, task, cli_hint = spec
        self._save_state()
        def after_done(_success):
            self._refresh_artifacts()

        self._run_step_async(step_key, label, task, cli_hint, on_done=after_done)

    def run_deploy(self):
        spec = self._deploy_step_spec()
        if not spec:
            return
        step_key, label, task, cli_hint = spec
        self._save_state()
        def after_done(_success):
            self._refresh_artifacts()

        self._run_step_async(step_key, label, task, cli_hint, on_done=after_done)

    def run_full_pipeline(self):
        if self.pipeline_running or self.is_running:
            self.log_q.put("\n[busy: another step is running]\n")
            return

        specs = []
        if self.chk_prepare.get():
            spec = self._prepare_step_spec()
            if not spec:
                self.log_q.put("\n[pipeline stopped: prepare step missing inputs]\n")
                return
            specs.append(spec)
        if self.chk_train.get():
            spec = self._train_step_spec()
            if not spec:
                self.log_q.put("\n[pipeline stopped: train step missing inputs]\n")
                return
            specs.append(spec)
        if self.chk_export.get():
            spec = self._export_step_spec()
            if not spec:
                self.log_q.put("\n[pipeline stopped: export step missing inputs]\n")
                return
            specs.append(spec)
        if self.chk_deploy.get():
            spec = self._deploy_step_spec()
            if not spec:
                self.log_q.put("\n[pipeline stopped: deploy step missing inputs]\n")
                return
            specs.append(spec)

        if not specs:
            self.log_q.put("\n[no steps selected]\n")
            return

        self.pipeline_running = True
        self.stop_event.clear()
        self.active_steps = [step_key for step_key, _, _, _ in specs]
        self.completed_steps = 0
        self._update_pipeline_progress()

        def sequence():
            for step_key, label, task, cli_hint in specs:
                if self.stop_event.is_set():
                    self.log_q.put("\n[pipeline stopped by user]\n")
                    break
                success = self._execute_step(step_key, label, task, cli_hint)
                if not success:
                    self.log_q.put("\n[pipeline stopped: step failed]\n")
                    break
            else:
                self.log_q.put("\n[Pipeline finished]\n")
            self.pipeline_running = False
            self._refresh_artifacts()

        threading.Thread(target=sequence, daemon=True).start()

    def delete_dataset(self):
        self._save_state()
        self._delete_dataset_internal()
        self._refresh_artifacts()

    def _delete_dataset_internal(self):
        dataset_dir = abs_path(self.dataset_dir.get().strip(), self.repo_root)
        if not dataset_dir or not os.path.exists(dataset_dir):
            self.log_q.put("\n[dataset delete skipped: path not found]\n")
            return
        try:
            shutil.rmtree(dataset_dir)
            self.log_q.put(f"\n[dataset deleted: {dataset_dir}]\n")
        except Exception as exc:
            self.log_q.put(f"\n[dataset delete failed: {exc}]\n")

    def _load_state(self):
        defaults = {
            "python": find_python_exe(self.repo_root),
            "prepare_config": "pcb_yolo/configs/data_config.yaml",
            "prepare_download": True,
            "prepare_max_images": "",
            "prepare_train_ratio": "0.7",
            "prepare_val_ratio": "0.2",
            "prepare_test_ratio": "0.1",
            "dataset_dir": "Detecting-the-PCB-object-3",
            "train_config": "pcb_yolo/configs/train_config.yaml",
            "train_seed": "42",
            "train_epochs": "100",
            "train_batch": "16",
            "train_lr0": "0.01",
            "train_device": "cpu",
            "train_imgsz": "640",
            "train_fraction": "",
            "train_extra": "",
            "train_deterministic": True,
            "model_path": "pcb_yolo/experiments/pcb_train/weights/best.pt",
            "export_model": "pcb_yolo/experiments/pcb_train/weights/best.pt",
            "export_format": "onnx",
            "deploy_model": "pcb_yolo/experiments/pcb_train/weights/best.pt",
            "deploy_input": "",
            "deploy_output": "pcb_yolo/experiments/predictions",
            "deploy_config": "pcb_yolo/configs/deploy_config.yaml",
            "deploy_extra": "",
            "retry_attempts": str(MAX_RETRIES),
            "retry_delay": str(RETRY_DELAY),
            "show_cli_hints": True,
            "auto_refresh_artifacts": True,
            "deploy_stream": True,
            "auto_delete_after_train": False,
        }
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    defaults.update(json.load(f))
            except Exception:
                pass

        self.python_entry.insert(0, defaults["python"])
        self.prepare_config.insert(0, defaults["prepare_config"])
        if defaults["prepare_download"]:
            self.prepare_download.select()
        self.prepare_max_images.insert(0, defaults["prepare_max_images"])
        self.prepare_train_ratio.insert(0, defaults["prepare_train_ratio"])
        self.prepare_val_ratio.insert(0, defaults["prepare_val_ratio"])
        self.prepare_test_ratio.insert(0, defaults["prepare_test_ratio"])
        self.dataset_dir.insert(0, defaults["dataset_dir"])
        self.train_config.insert(0, defaults["train_config"])
        self.train_seed.insert(0, defaults["train_seed"])
        self.train_epochs.insert(0, defaults["train_epochs"])
        self.train_batch.insert(0, defaults["train_batch"])
        self.train_lr0.insert(0, defaults["train_lr0"])
        self._refresh_device_options(defaults["train_device"])
        self.train_imgsz.insert(0, defaults["train_imgsz"])
        self.train_fraction.insert(0, defaults["train_fraction"])
        if defaults.get("train_extra"):
            self.train_extra.insert("end", defaults["train_extra"])
        if defaults["train_deterministic"]:
            self.train_deterministic.select()
        self.model_path.insert(0, defaults["model_path"])
        self.export_model.insert(0, defaults["export_model"])
        self.export_format.set(defaults["export_format"])
        self.deploy_model.insert(0, defaults["deploy_model"])
        self.deploy_input.insert(0, defaults["deploy_input"])
        self.deploy_output.insert(0, defaults["deploy_output"])
        self.deploy_config.insert(0, defaults["deploy_config"])
        if defaults.get("deploy_extra"):
            self.deploy_extra.insert("end", defaults["deploy_extra"])
        self.retry_attempts.insert(0, defaults["retry_attempts"])
        self.retry_delay.insert(0, defaults["retry_delay"])
        if defaults.get("show_cli_hints", True):
            self.show_cli_hints.select()
        if defaults.get("auto_refresh_artifacts", True):
            self.auto_refresh_artifacts.select()
        if defaults.get("deploy_stream", True):
            self.deploy_stream.select()
        if defaults["auto_delete_after_train"]:
            self.auto_delete_after_train.select()

        if ctk.get_appearance_mode().lower() == "light":
            self.theme_toggle.select()

        self._update_pipeline_progress()

    def _save_state(self):
        state = {
            "python": self.python_entry.get().strip(),
            "prepare_config": self.prepare_config.get().strip(),
            "prepare_download": bool(self.prepare_download.get()),
            "prepare_max_images": self.prepare_max_images.get().strip(),
            "prepare_train_ratio": self.prepare_train_ratio.get().strip(),
            "prepare_val_ratio": self.prepare_val_ratio.get().strip(),
            "prepare_test_ratio": self.prepare_test_ratio.get().strip(),
            "dataset_dir": self.dataset_dir.get().strip(),
            "train_config": self.train_config.get().strip(),
            "train_seed": self.train_seed.get().strip(),
            "train_epochs": self.train_epochs.get().strip(),
            "train_batch": self.train_batch.get().strip(),
            "train_lr0": self.train_lr0.get().strip(),
            "train_device": self.train_device.get().strip(),
            "train_imgsz": self.train_imgsz.get().strip(),
            "train_fraction": self.train_fraction.get().strip(),
            "train_extra": self.train_extra.get("1.0", "end").strip(),
            "train_deterministic": bool(self.train_deterministic.get()),
            "model_path": self.model_path.get().strip(),
            "export_model": self.export_model.get().strip(),
            "export_format": self.export_format.get().strip(),
            "deploy_model": self.deploy_model.get().strip(),
            "deploy_input": self.deploy_input.get().strip(),
            "deploy_output": self.deploy_output.get().strip(),
            "deploy_config": self.deploy_config.get().strip(),
            "deploy_extra": self.deploy_extra.get("1.0", "end").strip(),
            "retry_attempts": self.retry_attempts.get().strip(),
            "retry_delay": self.retry_delay.get().strip(),
            "show_cli_hints": bool(self.show_cli_hints.get()),
            "auto_refresh_artifacts": bool(self.auto_refresh_artifacts.get()),
            "deploy_stream": bool(self.deploy_stream.get()),
            "auto_delete_after_train": bool(self.auto_delete_after_train.get()),
        }
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception:
            pass

    def toggle_theme(self):
        is_light = bool(self.theme_toggle.get())
        ctk.set_appearance_mode("light" if is_light else "dark")

    def _set_step_status(self, step_key, status):
        if not step_key:
            return
        label = self.step_status_labels.get(step_key)
        if label:
            label.configure(text=status)
        if step_key == "prepare":
            self.prepare_status.configure(text=f"Status: {status}")
        elif step_key == "train":
            self.train_status.configure(text=f"Status: {status}")
        elif step_key == "export":
            self.export_status.configure(text=f"Status: {status}")
        elif step_key == "deploy":
            self.deploy_status.configure(text=f"Status: {status}")

    def _update_pipeline_progress(self):
        total = len(self.active_steps) if self.active_steps else 0
        self.pipeline_progress_label.configure(text=f"Pipeline progress: {self.completed_steps}/{total}")
        if total == 0:
            self.pipeline_progress.set(0)
        else:
            self.pipeline_progress.set(min(1, self.completed_steps / total))

    def open_setup_wizard(self):
        wizard = ctk.CTkToplevel(self)
        wizard.title("Guided Setup")
        wizard.geometry("700x520")
        wizard.grab_set()
        wizard.grid_columnconfigure(0, weight=1)
        wizard.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(wizard, fg_color=CARD_BG, corner_radius=12)
        header.grid(row=0, column=0, padx=16, pady=16, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text="Guided Setup", font=ctk.CTkFont(size=18, weight="bold")
        ).grid(row=0, column=0, padx=14, pady=(10, 2), sticky="w")
        ctk.CTkLabel(
            header,
            text="Follow the steps and click Finish to apply settings.",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, padx=14, pady=(0, 10), sticky="w")

        container = ctk.CTkFrame(wizard, corner_radius=12)
        container.grid(row=1, column=0, padx=16, pady=(0, 16), sticky="nsew")
        container.grid_columnconfigure(0, weight=1)
        container.grid_rowconfigure(0, weight=1)

        steps = []

        def add_step(title):
            step = ctk.CTkFrame(container, corner_radius=12)
            step.grid(row=0, column=0, sticky="nsew")
            step.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(step, text=title, font=ctk.CTkFont(size=16, weight="bold")).grid(
                row=0, column=0, columnspan=2, padx=16, pady=(16, 10), sticky="w"
            )
            steps.append(step)
            return step

        step1 = add_step("Step 1: Python Environment")
        ctk.CTkLabel(step1, text="Python path").grid(row=1, column=0, padx=16, pady=6, sticky="w")
        wizard_python = ctk.CTkEntry(step1)
        wizard_python.grid(row=1, column=1, padx=16, pady=6, sticky="ew")
        wizard_python.insert(0, self.python_entry.get().strip())
        ctk.CTkButton(step1, text="Auto-detect", command=lambda: wizard_python.delete(0, "end") or wizard_python.insert(0, find_python_exe(self.repo_root))).grid(
            row=2, column=1, padx=16, pady=6, sticky="w"
        )

        step2 = add_step("Step 2: Prepare Dataset")
        ctk.CTkLabel(step2, text="Config").grid(row=1, column=0, padx=16, pady=6, sticky="w")
        wizard_prepare_config = ctk.CTkEntry(step2)
        wizard_prepare_config.grid(row=1, column=1, padx=16, pady=6, sticky="ew")
        wizard_prepare_config.insert(0, self.prepare_config.get().strip())
        ctk.CTkButton(step2, text="Browse", command=lambda: self._browse_file(wizard_prepare_config)).grid(
            row=1, column=2, padx=8, pady=6, sticky="w"
        )
        wizard_prepare_download = ctk.CTkCheckBox(step2, text="Download from Roboflow")
        wizard_prepare_download.grid(row=2, column=1, padx=16, pady=6, sticky="w")
        if self.prepare_download.get():
            wizard_prepare_download.select()
        ctk.CTkLabel(step2, text="Dataset dir").grid(row=3, column=0, padx=16, pady=6, sticky="w")
        wizard_dataset_dir = ctk.CTkEntry(step2)
        wizard_dataset_dir.grid(row=3, column=1, padx=16, pady=6, sticky="ew")
        wizard_dataset_dir.insert(0, self.dataset_dir.get().strip())
        ctk.CTkButton(step2, text="Browse", command=lambda: self._browse_dir(wizard_dataset_dir)).grid(
            row=3, column=2, padx=8, pady=6, sticky="w"
        )

        step3 = add_step("Step 3: Train and Export")
        ctk.CTkLabel(step3, text="Train config").grid(row=1, column=0, padx=16, pady=6, sticky="w")
        wizard_train_config = ctk.CTkEntry(step3)
        wizard_train_config.grid(row=1, column=1, padx=16, pady=6, sticky="ew")
        wizard_train_config.insert(0, self.train_config.get().strip())
        ctk.CTkButton(step3, text="Browse", command=lambda: self._browse_file(wizard_train_config)).grid(
            row=1, column=2, padx=8, pady=6, sticky="w"
        )
        ctk.CTkLabel(step3, text="Seed").grid(row=2, column=0, padx=16, pady=6, sticky="w")
        wizard_train_seed = ctk.CTkEntry(step3)
        wizard_train_seed.grid(row=2, column=1, padx=16, pady=6, sticky="w")
        wizard_train_seed.insert(0, self.train_seed.get().strip())
        wizard_train_det = ctk.CTkCheckBox(step3, text="Deterministic")
        wizard_train_det.grid(row=3, column=1, padx=16, pady=6, sticky="w")
        if self.train_deterministic.get():
            wizard_train_det.select()
        ctk.CTkLabel(step3, text="Model path").grid(row=4, column=0, padx=16, pady=6, sticky="w")
        wizard_model_path = ctk.CTkEntry(step3)
        wizard_model_path.grid(row=4, column=1, padx=16, pady=6, sticky="ew")
        wizard_model_path.insert(0, self.model_path.get().strip())
        ctk.CTkButton(step3, text="Browse", command=lambda: self._browse_file(wizard_model_path)).grid(
            row=4, column=2, padx=8, pady=6, sticky="w"
        )

        step4 = add_step("Step 4: Deploy / Inference")
        ctk.CTkLabel(step4, text="Model path").grid(row=1, column=0, padx=16, pady=6, sticky="w")
        wizard_deploy_model = ctk.CTkEntry(step4)
        wizard_deploy_model.grid(row=1, column=1, padx=16, pady=6, sticky="ew")
        wizard_deploy_model.insert(0, self.deploy_model.get().strip())
        ctk.CTkButton(step4, text="Browse", command=lambda: self._browse_file(wizard_deploy_model)).grid(
            row=1, column=2, padx=8, pady=6, sticky="w"
        )
        ctk.CTkLabel(step4, text="Input").grid(row=2, column=0, padx=16, pady=6, sticky="w")
        wizard_deploy_input = ctk.CTkEntry(step4)
        wizard_deploy_input.grid(row=2, column=1, padx=16, pady=6, sticky="ew")
        wizard_deploy_input.insert(0, self.deploy_input.get().strip())
        ctk.CTkButton(step4, text="Browse", command=lambda: self._browse_input(wizard_deploy_input)).grid(
            row=2, column=2, padx=8, pady=6, sticky="w"
        )
        ctk.CTkLabel(step4, text="Output dir").grid(row=3, column=0, padx=16, pady=6, sticky="w")
        wizard_deploy_output = ctk.CTkEntry(step4)
        wizard_deploy_output.grid(row=3, column=1, padx=16, pady=6, sticky="ew")
        wizard_deploy_output.insert(0, self.deploy_output.get().strip())
        ctk.CTkButton(step4, text="Browse", command=lambda: self._browse_dir(wizard_deploy_output)).grid(
            row=3, column=2, padx=8, pady=6, sticky="w"
        )
        ctk.CTkLabel(step4, text="Deploy config").grid(row=4, column=0, padx=16, pady=6, sticky="w")
        wizard_deploy_config = ctk.CTkEntry(step4)
        wizard_deploy_config.grid(row=4, column=1, padx=16, pady=6, sticky="ew")
        wizard_deploy_config.insert(0, self.deploy_config.get().strip())
        ctk.CTkButton(step4, text="Browse", command=lambda: self._browse_file(wizard_deploy_config)).grid(
            row=4, column=2, padx=8, pady=6, sticky="w"
        )

        nav = ctk.CTkFrame(wizard)
        nav.grid(row=2, column=0, padx=16, pady=(0, 16), sticky="ew")
        nav.grid_columnconfigure(1, weight=1)
        step_index = {"value": 0}

        def show_step(index):
            step_index["value"] = index
            for i, s in enumerate(steps):
                s.grid_remove()
                if i == index:
                    s.grid()
            back_btn.configure(state="normal" if index > 0 else "disabled")
            next_btn.configure(state="normal" if index < len(steps) - 1 else "disabled")

        def apply_settings():
            self.python_entry.delete(0, "end")
            self.python_entry.insert(0, wizard_python.get().strip())
            self.prepare_config.delete(0, "end")
            self.prepare_config.insert(0, wizard_prepare_config.get().strip())
            self.prepare_download.deselect()
            if wizard_prepare_download.get():
                self.prepare_download.select()
            self.dataset_dir.delete(0, "end")
            self.dataset_dir.insert(0, wizard_dataset_dir.get().strip())
            self.train_config.delete(0, "end")
            self.train_config.insert(0, wizard_train_config.get().strip())
            self.train_seed.delete(0, "end")
            self.train_seed.insert(0, wizard_train_seed.get().strip())
            self.train_deterministic.deselect()
            if wizard_train_det.get():
                self.train_deterministic.select()
            self.model_path.delete(0, "end")
            self.model_path.insert(0, wizard_model_path.get().strip())
            self.deploy_model.delete(0, "end")
            self.deploy_model.insert(0, wizard_deploy_model.get().strip())
            self.deploy_input.delete(0, "end")
            self.deploy_input.insert(0, wizard_deploy_input.get().strip())
            self.deploy_output.delete(0, "end")
            self.deploy_output.insert(0, wizard_deploy_output.get().strip())
            self.deploy_config.delete(0, "end")
            self.deploy_config.insert(0, wizard_deploy_config.get().strip())
            self._save_state()
            wizard.destroy()

        back_btn = ctk.CTkButton(nav, text="Back", command=lambda: show_step(step_index["value"] - 1))
        back_btn.grid(row=0, column=0, padx=6, pady=6, sticky="w")
        next_btn = ctk.CTkButton(nav, text="Next", command=lambda: show_step(step_index["value"] + 1))
        next_btn.grid(row=0, column=1, padx=6, pady=6, sticky="e")
        finish_btn = ctk.CTkButton(nav, text="Finish", fg_color=ACCENT, hover_color=ACCENT_DARK, command=apply_settings)
        finish_btn.grid(row=0, column=2, padx=6, pady=6, sticky="e")

        show_step(0)

    def _on_close(self):
        self._save_state()
        self.destroy()


if __name__ == "__main__":
    app = PipelineUI()
    app.mainloop()
