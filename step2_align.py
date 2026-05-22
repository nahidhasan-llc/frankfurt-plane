#!/usr/bin/env python3
"""
step2_align.py
────────────────────────────────────────────────────────────────
Detect face landmarks on the rendered frontal image (from step1),
back-project to 3D using the PLY point cloud, compute the Modified
Frankfurt Plane transform, and save the aligned PLY.

Usage
-----
    python step2_align.py <front_image> <input_ply> <output_ply>

Example
-------
    python step2_align.py front_view.png pat1day0C.ply pat1day0C_aligned.ply
    python step2_align.py front_view.png pat1day0C.ply pat1day0C_aligned.ply --save_transform pat1day0C_transform.npy

Install
-------
    python -m pip install numpy open3d mediapipe opencv-python
"""

import sys
import os
import argparse
import urllib.request
import numpy as np
import cv2
import open3d as o3d
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe landmark indices
LM_SELLION   = 168
LM_L_TRAGION = 234
LM_R_TRAGION = 454
LM_PRONASALE = 4
LM_MENTON    = 152

# Camera params — must match step1 exactly
YAW_DEG = 15.0
ZOOM    = 0.55
IMG_W   = 800
IMG_H   = 1000

MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_FILE = "face_landmarker.task"


# ── Model download ────────────────────────────────────────────────────────────

def ensure_model(script_dir):
    model_path = os.path.join(script_dir, MODEL_FILE)
    if not os.path.exists(model_path):
        print(f"  Downloading MediaPipe model (~30MB)...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print(f"  Saved: {model_path}")
    else:
        print(f"  Model: {model_path}")
    return model_path


# ── Detect 2D landmarks ───────────────────────────────────────────────────────

def detect_landmarks_2d(image_path, model_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W    = img_bgr.shape[:2]

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.1,
        min_face_presence_confidence=0.1,
        min_tracking_confidence=0.1,
    )

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None, None, img_bgr, H, W

    lms = result.face_landmarks[0]
    landmarks_px = {}
    for name, idx in [
        ("sellion",   LM_SELLION),
        ("l_tragion", LM_L_TRAGION),
        ("r_tragion", LM_R_TRAGION),
        ("pronasale", LM_PRONASALE),
        ("menton",    LM_MENTON),
    ]:
        lm = lms[idx]
        landmarks_px[name] = (int(lm.x * W), int(lm.y * H))  # (px, py)

    return landmarks_px, lms, img_bgr, H, W


# ── Project 3D points to 2D (same camera as step1) ───────────────────────────

def project_points(pts, centroid):
    """
    Orthographic projection matching step1 camera:
      front = [-cos(-yaw), -sin(-yaw), 0]  with yaw=15°
      up    = [0, 0, 1]

    screen_x = component along right axis
    screen_y = component along down axis (flipped Z)
    """
    yaw_rad  = np.radians(-YAW_DEG)
    # Camera axes:
    front    = np.array([-np.cos(yaw_rad), -np.sin(yaw_rad), 0.0])
    world_up = np.array([0.0, 0.0, 1.0])
    right    = np.cross(front, world_up)
    right   /= np.linalg.norm(right)
    up       = np.cross(right, front)
    up      /= np.linalg.norm(up)

    centered  = pts - centroid
    screen_x  =  centered @ right   # positive = right in image
    screen_y  = -centered @ up      # negative = up in image (flip for pixel coords)

    scale    = ZOOM * min(IMG_W, IMG_H)
    pixel_x  = (screen_x / scale * IMG_W + IMG_W / 2).astype(int)
    pixel_y  = (screen_y / scale * IMG_H + IMG_H / 2).astype(int)

    return np.stack([pixel_x, pixel_y], axis=1)


# ── Back-project 2D pixel → nearest 3D point ─────────────────────────────────

def backproject_to_3d(landmarks_px, pts, centroid):
    proj         = project_points(pts, centroid)
    landmarks_3d = {}

    for name, (px, py) in landmarks_px.items():
        dists       = (proj[:, 0] - px) ** 2 + (proj[:, 1] - py) ** 2
        nearest_idx = np.argmin(dists)
        dist_px     = np.sqrt(dists[nearest_idx])

        if dist_px > 30:
            print(f"  WARNING: {name} nearest point is {dist_px:.1f}px away")

        landmarks_3d[name] = pts[nearest_idx].copy()

    return landmarks_3d


# ── Save debug image ──────────────────────────────────────────────────────────

def save_debug_image(img_bgr, lms, H, W, output_path):
    debug = img_bgr.copy()
    for name, idx, color in [
        ("Sellion",   LM_SELLION,   (0, 255, 0)),
        ("L_Tragion", LM_L_TRAGION, (255, 100, 0)),
        ("R_Tragion", LM_R_TRAGION, (0, 100, 255)),
        ("Pronasale", LM_PRONASALE, (0, 255, 255)),
        ("Menton",    LM_MENTON,    (255, 0, 255)),
    ]:
        lm = lms[idx]
        px = int(lm.x * W)
        py = int(lm.y * H)
        cv2.circle(debug, (px, py), 10, color, -1)
        cv2.putText(debug, name, (px + 8, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.imwrite(output_path, debug)
    print(f"  Debug image: {output_path}")


# ── Compute Frankfurt transform ───────────────────────────────────────────────

def compute_frankfurt_transform(landmarks_3d):
    for req in ["l_tragion", "r_tragion", "sellion"]:
        if req not in landmarks_3d:
            raise RuntimeError(f"Missing required landmark: {req}")

    l_t = landmarks_3d["l_tragion"]
    r_t = landmarks_3d["r_tragion"]
    sel = landmarks_3d["sellion"]

    origin  = (l_t + r_t) / 2.0
    x_axis  = l_t - r_t;                x_axis /= np.linalg.norm(x_axis)
    temp_up = sel - origin;              temp_up /= np.linalg.norm(temp_up)
    y_axis  = np.cross(temp_up, x_axis); y_axis  /= np.linalg.norm(y_axis)
    z_axis  = np.cross(x_axis, y_axis);  z_axis  /= np.linalg.norm(z_axis)

    if np.dot(z_axis, temp_up) < 0:
        z_axis = -z_axis
        y_axis = np.cross(x_axis, z_axis)
        y_axis /= np.linalg.norm(y_axis)

    R         = np.stack([x_axis, y_axis, z_axis], axis=0)
    T         = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = -R @ origin

    return T, origin, x_axis, y_axis, z_axis


# ── Validate ──────────────────────────────────────────────────────────────────

def validate(T, landmarks_3d):
    def tp(pt):
        return (T @ np.array([*pt, 1.0]))[:3]

    mid = tp((landmarks_3d["l_tragion"] + landmarks_3d["r_tragion"]) / 2)
    l_t = tp(landmarks_3d["l_tragion"])
    r_t = tp(landmarks_3d["r_tragion"])
    sel = tp(landmarks_3d["sellion"])

    print("\n  Validation (after alignment):")
    print(f"    Origin (tragion mid) : {mid.round(3)}   (expect ~[0,0,0])")
    print(f"    L_Tragion            : {l_t.round(3)}")
    print(f"    R_Tragion            : {r_t.round(3)}")
    print(f"    Sellion              : {sel.round(3)}   (expect Z > 0)")
    print(f"    Z diff L/R tragion   : {abs(l_t[2]-r_t[2]):.3f} mm  (expect ~0)")
    sep = np.linalg.norm(landmarks_3d['l_tragion'] - landmarks_3d['r_tragion'])
    print(f"    Tragion separation   : {sep:.1f} mm")
    ok  = np.linalg.norm(mid) < 2.0 and abs(l_t[2]-r_t[2]) < 5.0 and sel[2] > 0
    print(f"    Status               : {'✓ PASSED' if ok else '⚠  CHECK MANUALLY'}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("front_image",      help="Frontal face image from step1")
    parser.add_argument("input_ply",        help="Input PLY point cloud")
    parser.add_argument("output_ply",       help="Output aligned PLY")
    parser.add_argument("--save_transform", default=None,
                        help="Save 4×4 transform matrix to .npy file")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))

    print(f"\n{'═'*55}")
    print(f"  Step 2 — Frankfurt Plane Alignment")
    print(f"{'═'*55}")

    # ── Load PLY ──────────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading PLY: {args.input_ply}")
    pcd      = o3d.io.read_point_cloud(args.input_ply)
    pts      = np.asarray(pcd.points)
    centroid = pts.mean(axis=0)
    print(f"  Points   : {len(pts):,}")
    print(f"  Centroid : {centroid.round(2)}")

    # ── MediaPipe model ───────────────────────────────────────────────────────
    print(f"\n[2/5] MediaPipe model")
    model_path = ensure_model(script_dir)

    # ── Detect landmarks ──────────────────────────────────────────────────────
    print(f"\n[3/5] Detecting landmarks: {args.front_image}")
    landmarks_px, lms_raw, img_bgr, img_H, img_W = \
        detect_landmarks_2d(args.front_image, model_path)

    if landmarks_px is None:
        print("\n  ✗ MediaPipe could not detect a face.")
        print("  Try: front_view_enhanced.png")
        sys.exit(1)

    print(f"  Detected landmarks (pixel):")
    for name, (px, py) in landmarks_px.items():
        print(f"    {name:15s}: ({px}, {py})")

    debug_path = os.path.splitext(args.output_ply)[0] + "_debug.png"
    save_debug_image(img_bgr, lms_raw, img_H, img_W, debug_path)

    # ── Back-project to 3D ────────────────────────────────────────────────────
    print(f"\n[4/5] Back-projecting to 3D")
    landmarks_3d = backproject_to_3d(landmarks_px, pts, centroid)
    print(f"  3D landmarks (mm):")
    for name, pt in landmarks_3d.items():
        print(f"    {name:15s}: [{pt[0]:8.2f}, {pt[1]:8.2f}, {pt[2]:8.2f}]")

    # ── Frankfurt transform ───────────────────────────────────────────────────
    print(f"\n[5/5] Computing Frankfurt transform and aligning PLY")
    T, origin, x_axis, y_axis, z_axis = compute_frankfurt_transform(landmarks_3d)
    print(f"  Origin : {origin.round(2)}")
    print(f"  X axis : {x_axis.round(4)}")
    print(f"  Y axis : {y_axis.round(4)}")
    print(f"  Z axis : {z_axis.round(4)}")
    validate(T, landmarks_3d)

    pcd.transform(T)
    o3d.io.write_point_cloud(args.output_ply, pcd)
    print(f"\n  ✓ Aligned PLY : {args.output_ply}")

    if args.save_transform:
        np.save(args.save_transform, T)
        print(f"  ✓ Transform   : {args.save_transform}")

    print(f"\n{'═'*55}")
    print(f"  Done.")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\nERROR: {e}")
        traceback.print_exc()
        sys.exit(1)