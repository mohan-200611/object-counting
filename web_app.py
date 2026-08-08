"""
=============================================================================
Project: Object Counter Using OpenCV
File: web_app.py
Description: Modern web interface using Flask. Users can upload images via browser,
             adjust threshold parameters with real-time sliders, view results,
             and download annotated output images.
=============================================================================
"""

import base64
import os
import cv2
from flask import Flask, render_template, request, jsonify, send_file
import numpy as np

from object_counter import process_image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Global cache for downloaded output image
LATEST_PROCESSED_IMG = None


def cv2_to_base64(cv_img):
    """Convert an OpenCV BGR image numpy array to a Base64 PNG string."""
    _, buffer = cv2.imencode('.png', cv_img)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{b64_str}"


@app.route('/')
def index():
    """Render the main Web UI page."""
    # List available sample images if present
    samples_dir = os.path.join(os.path.dirname(__file__), "samples")
    sample_files = []
    if os.path.exists(samples_dir):
        sample_files = [f for f in os.listdir(samples_dir) if f.endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('output')]
    return render_template('index.html', samples=sample_files)


@app.route('/api/process', methods=['POST'])
def process():
    """API endpoint to process an uploaded image or sample image."""
    global LATEST_PROCESSED_IMG
    try:
        threshold_val = int(request.form.get('threshold', 200))
        blur_val = int(request.form.get('blur', 5))
        min_area = int(request.form.get('min_area', 100))
        invert = request.form.get('invert', 'true') == 'true'

        image_bgr = None

        # Check if user uploaded a file
        if 'image_file' in request.files and request.files['image_file'].filename != '':
            file = request.files['image_file']
            file_bytes = np.frombuffer(file.read(), np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Check if user selected a sample image name
        elif 'sample_name' in request.form and request.form['sample_name'] != '':
            sample_path = os.path.join(os.path.dirname(__file__), "samples", request.form['sample_name'])
            if os.path.exists(sample_path):
                image_bgr = cv2.imread(sample_path)

        if image_bgr is None:
            return jsonify({'success': False, 'error': 'No valid image provided.'}), 400

        # Process image using core OpenCV function
        annotated, gray, blur_img, thresh_img, count = process_image(
            image_bgr,
            blur_ksize=blur_val,
            threshold_val=threshold_val,
            invert_threshold=invert,
            min_area=min_area
        )

        LATEST_PROCESSED_IMG = annotated

        return jsonify({
            'success': True,
            'count': count,
            'original_b64': cv2_to_base64(image_bgr),
            'processed_b64': cv2_to_base64(annotated),
            'threshold_b64': cv2_to_base64(thresh_img)
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/download')
def download():
    """Download the latest annotated processed image."""
    global LATEST_PROCESSED_IMG
    if LATEST_PROCESSED_IMG is None:
        return "No image processed yet", 400
    
    output_path = os.path.join(os.path.dirname(__file__), "output_web_result.png")
    cv2.imwrite(output_path, LATEST_PROCESSED_IMG)
    return send_file(output_path, as_attachment=True, download_name="object_counter_result.png")


if __name__ == '__main__':
    print("\nStarting OpenCV Object Counter Web Application...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(host='127.0.0.1', port=5000, debug=True)
