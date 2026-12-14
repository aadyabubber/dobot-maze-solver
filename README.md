<div align="center">

# 🧩 Dobot Maze Solver

### Show it a maze. It finds the way out, then traces it with a robot arm.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-path_check-8E75B2?logo=googlegemini&logoColor=white)
![Robot](https://img.shields.io/badge/Robot-Dobot-00A86B)

<img src="media/pipeline.gif" alt="Maze photo being straightened, turned into a grid and solved" width="400">

*Real output of this code on a real camera photo.*

**[▶ Watch the robot do it on YouTube](https://youtube.com/shorts/20Cs_zr68RE)** · [Try it in one minute](#-try-it-in-one-minute) · [Run it on a Dobot](#-run-it-on-a-dobot)

<a href="https://youtube.com/shorts/20Cs_zr68RE"><img src="https://i.ytimg.com/vi/20Cs_zr68RE/hq2.jpg" alt="Video: Dobot arm tracing a path through a printed maze" width="400"></a>

</div>

---

## 👀 Solve it yourself first

Get from the red dot to the green dot without crossing a black wall.

<div align="center"><img src="media/maze_warp.png" alt="Unsolved maze with a red start and a green goal" width="330"></div>

<details>
<summary><b>Reveal the robot's answer</b></summary>
<br>
<div align="center"><img src="media/solved.png" alt="The same maze with the shortest path drawn in red" width="440"></div>

Breadth-first search returns the shortest route on the grid.
</details>

## 🧠 How it works

```mermaid
flowchart LR
    A[📷 Photo] --> B[Find corners<br/>and straighten]
    B --> C[Find red and<br/>green dots]
    C --> D[Grid of free<br/>and wall cells]
    D --> E[BFS<br/>shortest path]
    E --> F{Gemini:<br/>is it valid?}
    F -- no --> X[🛑 Stop]
    F -- yes --> G[Pixels to<br/>robot mm]
    G --> H[🦾 Trace it]
```

The route always comes from BFS. Gemini only checks it and can stop the robot, so it never invents a path.

<details>
<summary><b>Step by step, with pictures</b></summary>

| Step | File | Result |
|---|---|---|
| 1. Capture and find corners | `capture_image_01.py` | Board outline, even when tilted |
| 2. Straighten | `maze_warp_from_json_02.py` | <img src="media/maze_warp.png" width="200"> |
| 3. Find start and goal, build grid | `maze_circles_and_grid_03.py` | <img src="media/grid_overlay_annot.png" width="200"> |
| 4. Solve with BFS | `solve_maze_04.py` | Shortest path, moving up, down, left or right |
| 5. Map back to the photo | `unwrap_and_overlay_path_05.py` | <img src="media/solved.png" width="200"> |

`driver.py` then converts each pixel to robot millimetres with an affine matrix and moves the arm.
</details>

<details>
<summary><b>What a Gemini check looks like</b></summary>

From an earlier lab run on a different maze. Full file: [`docs/sample_llm_report.json`](docs/sample_llm_report.json).

```json
{
  "moves": ["R", "R", "R", "U", "U", "..."],
  "valid": true,
  "start_cell": {"row": 6, "col": 1},
  "end_cell": {"row": 4, "col": 9},
  "path_length_cells": 25
}
```
</details>

## ⚡ Try it in one minute

No robot, camera or API key needed. It solves the sample photo in `captures/`.

```bash
git clone https://github.com/aadyabubber/dobot-maze-solver.git
cd dobot-maze-solver
pip install -r requirements.txt
python demo_offline.py
```

Open `captures/original_with_path.png` to see the route. Add `--start green --end red` to go the other way.

## 🦾 Run it on a Dobot

**You need:** a Dobot arm, a USB camera above the workspace, a white printed maze on a dark background with one red and one green dot, and a [Gemini API key](https://aistudio.google.com/apikey).

1. Copy `.env.example` to `.env` and paste in your key. Git ignores `.env`, so the key stays on your computer.
2. Set your serial port in `driver.py` (it is `COM17`). The camera number is `cam_index` in `capture_image_01.py` (it is `1`).
3. Calibrate, using the steps below.
4. Run `python driver.py`, then press `SPACE` to take the photo.

> [!WARNING]
> The arm moves at `z = -45`, a height measured on one lab setup. Calibrate and check the height on yours before you run it, and keep a hand near the emergency stop.

<details>
<summary><b>🎯 Calibrate camera to robot</b></summary>

Repeat this whenever the camera or the robot moves.

1. Run `python camera_calibration/get_pixel_cordinates.py` and click at least four spread-out points to get their pixel positions.
2. Move the arm to each of those points and read its X/Y with `get_current_pose()` in `robot_motion_2.py`.
3. Put both lists in `camera_calibration/Affine_transform.py` and run it.
4. Copy the printed matrix `M` into `driver.py`.
</details>

<details>
<summary><b>🩺 Troubleshooting</b></summary>

| Problem | Try |
|---|---|
| "No feasible path found" | Walls are filling the corridors. Change `grid` or `threshold` in `analyze_maze_circles_and_grid()`. The sample works at 25 px and 10 % |
| "JSON must include green and red circles" | Add light, and check that both dots are fully visible |
| Wrong board outline | Use a darker, plain background |
| `GEMINI_API_KEY not found` | Create `.env` from `.env.example` |
| Arm is offset from the maze | Calibrate again |
</details>

<details>
<summary><b>📁 Project structure</b></summary>

```
driver.py                  full run: photo, solve, check, move
demo_offline.py            solve the sample photo, no hardware
part_2_maze_solution/      the five vision and solving steps
camera_calibration/        calibration and robot movement helpers
captures/                  sample photo, plus output from each run
docs/report.pdf            project report
```
</details>

---

<div align="center">

Built by **Aadya Bubber** for RAS 545, Robotics and Autonomous Systems, Arizona State University.

**Also see:** [a Dobot that plays tic-tac-toe →](https://github.com/aadyabubber/dobot-tic-tac-toe)

</div>
