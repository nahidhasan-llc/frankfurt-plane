#!/usr/bin/env python3
"""
step1_render_front.py
────────────────────────────────────────────────────────────────
Render the frontal face view from a PLY point cloud.

Usage
-----
    python step1_render_front.py <input_ply> [output_image]

Example
-------
    python step1_render_front.py pat1day0C.ply front_view.png

Install
-------
    python -m pip install numpy open3d opencv-python
"""

import sys
import os
import argparse
import numpy as np
import cv2
import open3d as o3d


def render_view(pcd, centroid, front, up, zoom, W, H):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=True, width=W, height=H)
    vis.add_geometry(pcd)
    opt = vis.get_render_option()
    opt.point_size       = 2.0
    opt.background_color = np.array([0.0, 0.0, 0.0])
    ctr = vis.get_view_control()
    ctr.set_lookat(centroid.tolist())
    ctr.set_up(up)
    ctr.set_front(front)
    ctr.set_zoom(zoom)
    vis.poll_events()
    vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    vis.destroy_window()
    return (img * 255).astype(np.uint8)


def detect_front_yaw(pts, cols):
    """Auto-detect yaw from skin color centroid."""
    r, g, b   = cols[:,0], cols[:,1], cols[:,2]
    skin_mask = (r > 0.3) & (r > g) & (g > b) & (r - b > 0.1)
    if skin_mask.sum() < 100:
        print(f"  WARNING: few skin points — using default yaw=0")
        return 0.0
    skin_pts   = pts[skin_mask]
    mean_xy    = skin_pts[:,:2].mean(axis=0)
    face_angle = np.degrees(np.arctan2(mean_xy[1], mean_xy[0]))
    cam_yaw    = face_angle + 180
    if cam_yaw >  180: cam_yaw -= 360
    if cam_yaw < -180: cam_yaw += 360
    print(f"  Auto-detected yaw: {cam_yaw:.1f}°")
    return cam_yaw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_ply")
    parser.add_argument("output_image", nargs="?", default="front_view.png")
    parser.add_argument("--yaw", type=float, default=15.0,
                        help="Override auto-detected yaw in degrees.")
    args = parser.parse_args()

    base = args.output_image.replace(".png","").replace(".jpg","")

    print(f"\n{'─'*50}")
    print(f"  Step 1 — Render Frontal View from PLY")
    print(f"{'─'*50}\n")

    print(f"  Loading: {args.input_ply}")
    pcd  = o3d.io.read_point_cloud(args.input_ply)
    pts  = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)
    print(f"  Points : {len(pts):,}")
    centroid = pts.mean(axis=0)
    print(f"  Centroid: {centroid.round(2)}")

    W, H = 800, 1000
    zoom = 0.55
    up   = [0, 0, 1]

    # Auto-detect yaw only if explicitly set to None via code, else use default
    yaw = args.yaw
    print(f"  Yaw: {yaw:.1f}°")

    yaw_rad = np.radians(-yaw)
    front   = [-np.cos(yaw_rad), -np.sin(yaw_rad), 0.0]

    print(f"  Rendering {W}×{H}...")
    img_rgb = render_view(pcd, centroid, front, up, zoom, W, H)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Fill point cloud gaps with inpainting (makes face solid for MediaPipe)
    gray     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gap_mask = (gray < 8).astype(np.uint8) * 255
    img_bgr  = cv2.inpaint(img_bgr, gap_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)

    # Brighten slightly
    img_bgr = cv2.convertScaleAbs(img_bgr, alpha=1.4, beta=20)

    cv2.imwrite(f"{base}.png", img_bgr)
    print(f"\n  ✓ Saved: {base}.png")
    print(f"\n  Next: python step2_align.py {base}.png {args.input_ply} output_aligned.ply")
    print(f"{'─'*50}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\nERROR: {e}")
        traceback.print_exc()
        sys.exit(1)