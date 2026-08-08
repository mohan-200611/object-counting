"""
=============================================================================
Project: Object Counter Using OpenCV
File: object_counter.py
Description: Core image processing pipeline that reads an image, converts it
             to grayscale, applies Gaussian Blur, performs thresholding,
             detects contours, draws bounding rectangles, numbers objects,
             and returns the total count and processed image.
=============================================================================
"""

import argparse
import os
import cv2
import numpy as np


def load_image(image_path):
    """
    Step 1: Read the image file using OpenCV.
    
    cv2.imread() loads an image from the specified path into a NumPy array
    representing pixel colors in BGR (Blue, Green, Red) format.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Error: Image file not found at '{image_path}'")
    
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Error: Could not read image from '{image_path}'. Ensure it is a valid image file.")
    
    return image


def process_image(image, blur_ksize=5, threshold_val=200, invert_threshold=True, min_area=100):
    """
    Step 2-7: Full Computer Vision Processing Pipeline:
      - Convert to Grayscale
      - Apply Gaussian Blur
      - Thresholding (Binarization)
      - Contour Detection
      - Draw Bounding Rectangles & Object Labels
      - Banner with Total Object Count
    
    Parameters:
      image (numpy.ndarray): Original BGR image.
      blur_ksize (int): Gaussian blur kernel size (must be an odd integer e.g., 3, 5, 7).
      threshold_val (int): Pixel intensity threshold value (0 - 255).
      invert_threshold (bool): If True, dark objects on light background (cv2.THRESH_BINARY_INV).
                               If False, light objects on dark background (cv2.THRESH_BINARY).
      min_area (int): Minimum contour area in pixels to filter out small noise dots.

    Returns:
      tuple: (processed_image, gray_image, blurred_image, threshold_image, object_count)
    """
    # Make a copy of original image so we draw annotations on the output image
    annotated_image = image.copy()
    
    # STEP 2: Convert BGR image to Grayscale
    # Grayscale reduces 3 color channels (Red, Green, Blue) to 1 single intensity channel (0=Black, 255=White).
    # This simplifies calculations for shape detection.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # STEP 3: Apply Gaussian Blur to reduce noise
    # Gaussian Blur smooths out tiny details and pixel fluctuations so noise is not detected as objects.
    # Kernel size must be odd (e.g. 3x3, 5x5, 7x7).
    if blur_ksize % 2 == 0:
        blur_ksize += 1  # Ensure kernel size is odd
    blur_ksize = max(1, blur_ksize)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # STEP 4: Thresholding to separate objects from the background
    # Thresholding converts a grayscale image into a binary black & white image.
    # Pixels brighter than threshold_val become white (255), darker ones become black (0).
    thresh_type = cv2.THRESH_BINARY_INV if invert_threshold else cv2.THRESH_BINARY
    _, thresholded = cv2.threshold(blurred, threshold_val, 255, thresh_type)

    # STEP 5: Detect object boundaries using Contours
    # Contours are continuous curves outlining boundaries of white shapes on black backgrounds.
    # RETR_EXTERNAL retrieves only the outermost contours (ignores inner holes).
    # CHAIN_APPROX_SIMPLE compresses horizontal, vertical, and diagonal segments to save memory.
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_objects = []
    
    # Filter contours based on minimum area threshold to remove tiny noise particles
    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_area:
            detected_objects.append(c)

    object_count = len(detected_objects)

    # STEP 6 & 7: Draw green rectangle around each object and number it
    for idx, contour in enumerate(detected_objects, start=1):
        # cv2.boundingRect calculates the minimal upright bounding rectangle (x, y, width, height)
        x, y, w, h = cv2.boundingRect(contour)

        # Draw a bright green rectangle around the object
        # (0, 255, 0) is BGR color for Green, 2 is thickness in pixels
        cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw object number label above or inside the rectangle
        label = f"#{idx}"
        # Set text position slightly above top-left corner of box
        text_y = y - 8 if y - 8 > 15 else y + 20
        
        # White background text box for readability
        cv2.putText(annotated_image, label, (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

    # STEP 8: Display the banner showing total count or "No objects found."
    height, width = annotated_image.shape[:2]
    banner_height = 50

    # Draw semi-transparent header bar at the top of the output image
    overlay = annotated_image.copy()
    if object_count > 0:
        banner_color = (20, 100, 20)  # Dark green banner for success
        status_text = f"Total Objects Detected: {object_count}"
        text_color = (255, 255, 255)
    else:
        banner_color = (30, 30, 140)  # Dark red banner for zero objects
        status_text = "No objects found."
        text_color = (255, 255, 255)

    cv2.rectangle(overlay, (0, 0), (width, banner_height), banner_color, -1)
    # Blend overlay with image for semi-transparent effect
    cv2.addWeighted(overlay, 0.85, annotated_image, 0.15, 0, annotated_image)

    # Put total count banner text on top left of image
    cv2.putText(annotated_image, status_text, (15, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2, cv2.LINE_AA)

    return annotated_image, gray, blurred, thresholded, object_count


def save_output_image(image, output_path):
    """
    Step 9: Save the annotated output image to disk.
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    success = cv2.imwrite(output_path, image)
    if success:
        print(f"Successfully saved output image to: {output_path}")
    else:
        print(f"Error: Failed to save image to '{output_path}'")
    return success


def main():
    parser = argparse.ArgumentParser(description="OpenCV Object Counter for Beginners")
    parser.add_argument("--image", type=str, default="samples/coins.png", help="Path to input image")
    parser.add_argument("--output", type=str, default="output_result.png", help="Path to save output image")
    parser.add_argument("--blur", type=int, default=5, help="Gaussian blur kernel size (odd int)")
    parser.add_argument("--threshold", type=int, default=200, help="Threshold value (0-255)")
    parser.add_argument("--min-area", type=int, default=100, help="Minimum object area in pixels")
    parser.add_argument("--no-invert", action="store_true", help="Disable threshold inversion (use for light objects on dark bg)")
    args = parser.parse_args()

    print("\n--- OpenCV Object Counter ---")
    print(f"Loading image: {args.image}")
    
    # Load input image
    input_image = load_image(args.image)
    
    # Process image
    invert = not args.no_invert
    processed_img, gray, blur, thresh, count = process_image(
        input_image,
        blur_ksize=args.blur,
        threshold_val=args.threshold,
        invert_threshold=invert,
        min_area=args.min_area
    )

    print(f"Processing Complete! Result: {count} object(s) detected.")

    # Save output image
    save_output_image(processed_img, args.output)

    # Optional GUI display using standard OpenCV cv2.imshow
    # (Uncomment if running in a windowed desktop environment)
    # cv2.imshow("Original Image", input_image)
    # cv2.imshow("Thresholded Image", thresh)
    # cv2.imshow("Object Counter Result", processed_img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
