"""Solve the sample maze photo without a robot, a camera or an API key.

Runs steps 2-5 of the real pipeline (warp -> grid -> BFS -> unwarp) on
captures/camera_capture.png and writes every intermediate image to captures/.

    python demo_offline.py
    python demo_offline.py --start green --end red
    python demo_offline.py --gif media/pipeline.gif     # also needs: pip install imageio
"""
import argparse
import json

import cv2
import numpy as np

from part_2_maze_solution.maze_warp_from_json_02 import warp_maze_image_from_json
from part_2_maze_solution.maze_circles_and_grid_03 import analyze_maze_circles_and_grid
from part_2_maze_solution.solve_maze_04 import solve_maze_from_json
from part_2_maze_solution.unwrap_and_overlay_path_05 import unwarp_and_overlay_path


def render_gif(out_path):
    import imageio

    def slide(img, label, size=480):
        canvas = np.full((size + 44, size, 3), 24, np.uint8)
        k = min(size / img.shape[1], size / img.shape[0])
        im = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)))
        y, x = 44 + (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.putText(canvas, label, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    frames, times = [], []

    def add(img, label, ms):
        frames.append(slide(img, label))
        times.append(ms)

    photo = cv2.imread("captures/camera_capture.png")
    with open("captures/camera_capture_corners.json", encoding="utf-8") as f:
        corners = json.load(f)["corners"]
    outlined = photo.copy()
    pts = np.array([corners[k] for k in ("TL", "TR", "BR", "BL")], np.int32)
    cv2.polylines(outlined, [pts], True, (255, 120, 0), 3, cv2.LINE_AA)

    add(photo, "1. Camera photo", 1200)
    add(outlined, "2. Find the board", 1200)
    add(cv2.imread("captures/maze_warp.png"), "3. Straighten it", 1200)
    add(cv2.imread("captures/circles_overlay.png"), "4. Find start and goal", 1200)
    add(cv2.imread("captures/grid_overlay_annot.png"), "5. Grid: 1 = free, 0 = wall", 1500)

    with open("captures/solution_path_points_unwarped.json", encoding="utf-8") as f:
        path = [tuple(p) for p in json.load(f)["unwarped_path_pixels"]]
    traced = photo.copy()
    for a, b in zip(path, path[1:]):
        cv2.line(traced, a, b, (0, 0, 255), 5, cv2.LINE_AA)
        frame = traced.copy()
        cv2.circle(frame, b, 9, (0, 220, 255), -1, cv2.LINE_AA)
        add(frame, "6. Shortest path (BFS)", 110)
    add(traced, "6. Shortest path (BFS)", 2200)
    imageio.mimsave(out_path, frames, duration=times, loop=0)
    print(f"GIF saved to: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="red", help="'red', 'green' or 'row,col'")
    ap.add_argument("--end", default="green", help="'red', 'green' or 'row,col'")
    ap.add_argument("--gif", help="Also render the pipeline to this GIF")
    args = ap.parse_args()

    warp_maze_image_from_json()
    analyze_maze_circles_and_grid()
    solve_maze_from_json(start=args.start, end=args.end)
    unwarp_and_overlay_path()
    if args.gif:
        render_gif(args.gif)
    print("\nSolved. Open captures/original_with_path.png to see the route.")


if __name__ == "__main__":
    main()
