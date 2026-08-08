# 🔍 Object Counter Using OpenCV (Beginner Friendly)

A simple, educational Python computer vision project designed for students and beginners learning **OpenCV**. This project detects, counts, outlines, and numbers visible objects in an image using classical image processing techniques — strictly **without deep learning**, YOLO, or complex AI models.

---

## 🎯 Features

- **Simple & Clean User Interfaces**: Choice of **Desktop GUI (Tkinter)**, **Web Interface (Flask)**, or **Command Line (CLI)**.
- **Image Selection**: Upload your own image (`.png`, `.jpg`, `.jpeg`, `.bmp`) or use the included sample test images.
- **Step-by-Step Computer Vision Pipeline**:
  - 🖼️ Read Image (`cv2.imread`)
  - 🎨 Grayscale Conversion (`cv2.cvtColor`)
  - 🌀 Gaussian Blur Noise Reduction (`cv2.GaussianBlur`)
  - 🔲 Thresholding / Binarization (`cv2.threshold`)
  - 📐 Contour Boundary Detection (`cv2.findContours`)
  - 🟩 Draw Green Bounding Rectangles (`cv2.rectangle`)
  - 🔢 Number Each Object (`cv2.putText`)
  - 📊 Display Total Count Banner (or *"No objects found."* if count is zero)
  - 💾 Save Output Image (`cv2.imwrite`)

---

## 📚 OpenCV Computer Vision Concepts Explained

| Step | Concept | Function | What It Does |
| :--- | :--- | :--- | :--- |
| **1** | **Image Loading** | `cv2.imread()` | Loads an image from disk as a 3D matrix of BGR (Blue, Green, Red) pixel intensities. |
| **2** | **Grayscale Conversion** | `cv2.cvtColor()` | Simplifies color images into a 1D single channel (0=Black, 255=White) intensity image, reducing computational complexity. |
| **3** | **Gaussian Blur** | `cv2.GaussianBlur()` | Smooths out pixel noise and sharp edges using a Gaussian kernel so small dots aren't mistaken for real objects. |
| **4** | **Thresholding** | `cv2.threshold()` | Converts grayscale values into binary black and white. Pixels brighter/darker than a cutoff value become pure foreground white or background black. |
| **5** | **Contour Detection** | `cv2.findContours()` | Finds continuous curves along object boundaries where white foreground shapes meet black background. |
| **6** | **Bounding Rectangles** | `cv2.boundingRect()` & `cv2.rectangle()` | Calculates the upright `(x, y, width, height)` box surrounding each contour and draws a green rectangle around it. |
| **7** | **Object Numbering & Text** | `cv2.putText()` | Renders text labels (e.g. `#1`, `#2`) and a total count banner at the top of the image. |

---

## 📁 Project Directory Structure

```text
object_counter_opencv/
│
├── object_counter.py    # Core OpenCV processing pipeline & CLI entry point
├── app_gui.py           # Desktop Graphical User Interface (Tkinter)
├── web_app.py           # Modern Web Application (Flask)
├── generate_samples.py  # Script to generate synthetic sample test images
├── requirements.txt     # Python dependencies
├── README.md            # Educational documentation & instructions
├── templates/
│   └── index.html       # Web UI template
└── samples/             # Generated test images
    ├── coins.png        # 6 circular coins on light background
    ├── buttons.png      # 4 colorful buttons on dark background
    ├── shapes.png       # Geometric shapes (triangles, squares, circles)
    └── empty.png        # Blank background (tests "No objects found.")
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies

Open your terminal/command prompt and run:

```bash
pip install -r requirements.txt
```

### 2. Generate Sample Test Images

Run the sample generator script to create test images inside the `samples/` directory:

```bash
python generate_samples.py
```

---

## 🖥️ How to Run the Project

### Option A: Desktop GUI (Tkinter)

Run the desktop GUI for real-time slider controls and side-by-side previews:

```bash
python app_gui.py
```

- Click **Select Image** to upload an image.
- Adjust sliders (**Threshold**, **Gaussian Blur**, **Min Object Size**) to fine-tune detection.
- Click **Save Output Image** to export your result.

---

### Option B: Modern Web UI (Flask)

Launch the web browser interface:

```bash
python web_app.py
```

Then open your browser and navigate to:
`http://127.0.0.1:5000`

- Drag & drop an image or select a pre-built sample.
- Use interactive sliders to adjust parameters.
- Download annotated images with one click.

---

### Option C: Command Line (CLI)

Run the Python script directly from your terminal:

```bash
# Count objects in sample coins image
python object_counter.py --image samples/coins.png --output output_coins.png

# Count objects on an empty background (demonstrates "No objects found.")
python object_counter.py --image samples/empty.png --output output_empty.png

# Customize blur, threshold, and minimum area parameters
python object_counter.py --image samples/shapes.png --threshold 180 --blur 7 --min-area 200
```

---

## 🛠️ Learning Exercises for Students

1. **Change Rectangle Color**: Open `object_counter.py` and modify `(0, 255, 0)` in `cv2.rectangle` to `(255, 0, 0)` for Blue or `(0, 0, 255)` for Red.
2. **Filter Out Tiny Dots**: Adjust the `--min-area` parameter to see how small noise dots can be ignored.
3. **Dark vs Light Objects**: Toggle `invert_threshold` when counting light objects on a dark background versus dark objects on a light background.

---

## 📄 License & Purpose

This project is created strictly for educational purposes to help students understand computer vision fundamentals with Python and OpenCV. Feel free to modify, expand, and use it in your learning journey!
