"""
=============================================================================
Project: Object Counter Using OpenCV
File: app_gui.py
Description: Beginner-Friendly Tkinter Graphical User Interface (GUI).
             Allows users to select an image, adjust threshold and blur sliders
             in real time, view side-by-side previews, and save the result.
=============================================================================
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

# Import processing logic from object_counter.py
from object_counter import process_image, save_output_image


class ObjectCounterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("OpenCV Object Counter - Beginner GUI")
        self.root.geometry("1150x720")
        self.root.minsize(950, 600)
        self.root.configure(bg="#f4f6f9")

        # State variables
        self.current_image_path = None
        self.original_cv_img = None
        self.processed_cv_img = None
        self.object_count = 0

        # UI Color Palette
        self.PRIMARY_COLOR = "#2c3e50"
        self.ACCENT_COLOR = "#27ae60"
        self.CARD_BG = "#ffffff"

        self._build_ui()
        self._load_default_sample()

    def _build_ui(self):
        """Construct the GUI layout and widgets."""
        # 1. Header Banner
        header = tk.Frame(self.root, bg=self.PRIMARY_COLOR, height=60)
        header.pack(fill=tk.X, side=tk.TOP)

        header_label = tk.Label(
            header,
            text="🔍 Object Counter Using OpenCV",
            font=("Segoe UI", 18, "bold"),
            fg="#ffffff",
            bg=self.PRIMARY_COLOR,
            padx=20,
            pady=12
        )
        header_label.pack(side=tk.LEFT)

        # 2. Main Content Frame (Left Controls + Right Image Previews)
        main_container = tk.Frame(self.root, bg="#f4f6f9", padx=15, pady=15)
        main_container.pack(fill=tk.BOTH, expand=True)

        # Left Control Panel (Sidebar)
        sidebar = tk.Frame(main_container, bg=self.CARD_BG, bd=1, relief=tk.RIDGE, padx=15, pady=15, width=320)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 15))
        sidebar.pack_propagate(False)

        # Control Panel Title
        tk.Label(sidebar, text="Controls & Tuning", font=("Segoe UI", 14, "bold"), bg=self.CARD_BG, fg=self.PRIMARY_COLOR).pack(anchor="w", pady=(0, 15))

        # Select Image Button
        btn_select = tk.Button(
            sidebar,
            text="📁 Select Image...",
            font=("Segoe UI", 10, "bold"),
            bg="#3498db",
            fg="white",
            activebackground="#2980b9",
            activeforeground="white",
            relief=tk.FLAT,
            padx=10,
            pady=8,
            cursor="hand2",
            command=self.select_image
        )
        btn_select.pack(fill=tk.X, pady=(0, 15))

        # Divider
        ttk.Separator(sidebar, orient="horizontal").pack(fill=tk.X, pady=5)

        # Parameter 1: Threshold Value Slider
        tk.Label(sidebar, text="Threshold Value (0 - 255):", font=("Segoe UI", 10, "bold"), bg=self.CARD_BG).pack(anchor="w", pady=(10, 0))
        self.thresh_slider = tk.Scale(
            sidebar, from_=0, to=255, orient=tk.HORIZONTAL, bg=self.CARD_BG,
            highlightthickness=0, command=lambda v: self.update_processing()
        )
        self.thresh_slider.set(200)
        self.thresh_slider.pack(fill=tk.X, pady=(0, 10))

        # Parameter 2: Blur Kernel Size Slider
        tk.Label(sidebar, text="Gaussian Blur Size:", font=("Segoe UI", 10, "bold"), bg=self.CARD_BG).pack(anchor="w")
        self.blur_slider = tk.Scale(
            sidebar, from_=1, to=21, resolution=2, orient=tk.HORIZONTAL, bg=self.CARD_BG,
            highlightthickness=0, command=lambda v: self.update_processing()
        )
        self.blur_slider.set(5)
        self.blur_slider.pack(fill=tk.X, pady=(0, 10))

        # Parameter 3: Min Object Area Slider
        tk.Label(sidebar, text="Min Object Size (Area):", font=("Segoe UI", 10, "bold"), bg=self.CARD_BG).pack(anchor="w")
        self.area_slider = tk.Scale(
            sidebar, from_=10, to=2000, resolution=10, orient=tk.HORIZONTAL, bg=self.CARD_BG,
            highlightthickness=0, command=lambda v: self.update_processing()
        )
        self.area_slider.set(100)
        self.area_slider.pack(fill=tk.X, pady=(0, 10))

        # Parameter 4: Invert Threshold Toggle
        self.invert_var = tk.BooleanVar(value=True)
        chk_invert = tk.Checkbutton(
            sidebar, text="Invert Threshold\n(Dark objects on light bg)",
            font=("Segoe UI", 9), bg=self.CARD_BG, variable=self.invert_var,
            justify=tk.LEFT, command=self.update_processing
        )
        chk_invert.pack(anchor="w", pady=(5, 15))

        # Save Button
        btn_save = tk.Button(
            sidebar,
            text="💾 Save Output Image",
            font=("Segoe UI", 10, "bold"),
            bg=self.ACCENT_COLOR,
            fg="white",
            activebackground="#219150",
            activeforeground="white",
            relief=tk.FLAT,
            padx=10,
            pady=8,
            cursor="hand2",
            command=self.save_image
        )
        btn_save.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))

        # Right Preview Area
        preview_area = tk.Frame(main_container, bg="#f4f6f9")
        preview_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Status & Count Display Card
        self.status_card = tk.Label(
            preview_area,
            text="Select an image to start counting objects",
            font=("Segoe UI", 13, "bold"),
            bg="#ffffff",
            fg=self.PRIMARY_COLOR,
            bd=1,
            relief=tk.RIDGE,
            pady=10
        )
        self.status_card.pack(fill=tk.X, pady=(0, 15))

        # Image Comparison Grid Frame (Side by side)
        grid_frame = tk.Frame(preview_area, bg="#f4f6f9")
        grid_frame.pack(fill=tk.BOTH, expand=True)
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)
        grid_frame.rowconfigure(1, weight=1)

        # Labels above images
        tk.Label(grid_frame, text="Original Image", font=("Segoe UI", 11, "bold"), bg="#f4f6f9", fg="#555").grid(row=0, column=0, sticky="w", pb=5 if hasattr(tk, 'pb') else 5)
        tk.Label(grid_frame, text="Processed Image (Contours Detected)", font=("Segoe UI", 11, "bold"), bg="#f4f6f9", fg="#555").grid(row=0, column=1, sticky="w", pb=5 if hasattr(tk, 'pb') else 5)

        # Canvas / Image Display Labels
        self.lbl_orig_img = tk.Label(grid_frame, bg="#eef2f7", bd=1, relief=tk.SOLID)
        self.lbl_orig_img.grid(row=1, column=0, sticky="nsew", padx=(0, 8))

        self.lbl_proc_img = tk.Label(grid_frame, bg="#eef2f7", bd=1, relief=tk.SOLID)
        self.lbl_proc_img.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

    def _load_default_sample(self):
        """Loads default sample image if present."""
        sample_path = os.path.join(os.path.dirname(__file__), "samples", "coins.png")
        if os.path.exists(sample_path):
            self.load_image_file(sample_path)

    def select_image(self):
        """Open file dialog for user to select an image."""
        file_path = filedialog.askopenfilename(
            title="Select Input Image",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("All Files", "*.*")
            ]
        )
        if file_path:
            self.load_image_file(file_path)

    def load_image_file(self, file_path):
        """Load image from disk and process it."""
        try:
            self.current_image_path = file_path
            self.original_cv_img = cv2.imread(file_path)
            if self.original_cv_img is None:
                raise ValueError("Could not read image file.")
            self.update_processing()
        except Exception as e:
            messagebox.showerror("Error Loading Image", str(e))

    def update_processing(self, *args):
        """Re-process image with current slider values and update GUI display."""
        if self.original_cv_img is None:
            return

        blur_val = int(self.blur_slider.get())
        if blur_val % 2 == 0:
            blur_val += 1

        thresh_val = int(self.thresh_slider.get())
        area_val = int(self.area_slider.get())
        invert = self.invert_var.get()

        # Run process_image pipeline
        annotated, _, _, _, count = process_image(
            self.original_cv_img,
            blur_ksize=blur_val,
            threshold_val=thresh_val,
            invert_threshold=invert,
            min_area=area_val
        )

        self.processed_cv_img = annotated
        self.object_count = count

        # Update Status Card Text
        if count > 0:
            self.status_card.config(
                text=f"✅ Objects Found: {count}",
                bg="#e8f8f5",
                fg="#27ae60"
            )
        else:
            self.status_card.config(
                text="⚠️ No objects found with current settings.",
                bg="#fdedec",
                fg="#c0392b"
            )

        # Display images in UI
        self._display_images()

    def _display_images(self):
        """Resize OpenCV images to fit GUI panels and render them."""
        # Convert BGR to RGB for PIL
        orig_rgb = cv2.cvtColor(self.original_cv_img, cv2.COLOR_BGR2RGB)
        proc_rgb = cv2.cvtColor(self.processed_cv_img, cv2.COLOR_BGR2RGB)

        # Target dimensions for GUI preview panels
        panel_w, panel_h = 420, 420

        orig_pil = self._resize_aspect(Image.fromarray(orig_rgb), panel_w, panel_h)
        proc_pil = self._resize_aspect(Image.fromarray(proc_rgb), panel_w, panel_h)

        self.tk_orig = ImageTk.PhotoImage(orig_pil)
        self.tk_proc = ImageTk.PhotoImage(proc_pil)

        self.lbl_orig_img.config(image=self.tk_orig)
        self.lbl_proc_img.config(image=self.tk_proc)

    def _resize_aspect(self, pil_img, max_w, max_h):
        """Resize PIL image while maintaining aspect ratio."""
        w, h = pil_img.size
        ratio = min(max_w / w, max_h / h)
        new_size = (int(w * ratio), int(h * ratio))
        return pil_img.resize(new_size, Image.Resampling.LANCZOS)

    def save_image(self):
        """Save the processed image to a user-chosen file path."""
        if self.processed_cv_img is None:
            messagebox.showwarning("Warning", "No processed image to save.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Save Output Image",
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg"),
                ("BMP Image", "*.bmp")
            ]
        )
        if save_path:
            success = save_output_image(self.processed_cv_img, save_path)
            if success:
                messagebox.showinfo("Saved", f"Image saved successfully to:\n{save_path}")
            else:
                messagebox.showerror("Error", "Failed to save image.")


def main():
    root = tk.Tk()
    app = ObjectCounterGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
