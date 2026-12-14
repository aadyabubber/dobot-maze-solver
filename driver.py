import numpy as np
#from pydobot.dobot import MODE_PTP
import os
import time
import argparse
import json
import pydobot
from dotenv import load_dotenv
from google import genai
from camera_calibration.camera_utilities import apply_affine
from camera_calibration.robot_utilities_2 import move_to_home, move_to_specific_position
from part_2_maze_solution.capture_image_01 import capture_maze_corners_from_camera
from part_2_maze_solution.maze_warp_from_json_02 import warp_maze_image_from_json
from part_2_maze_solution.maze_circles_and_grid_03 import analyze_maze_circles_and_grid
from part_2_maze_solution.solve_maze_04 import solve_maze_from_json
from part_2_maze_solution.unwrap_and_overlay_path_05 import unwarp_and_overlay_path

M = np.array([
      [ 3.01998979e-02, -5.10669426e-01,  4.03588515e+02],
 [-4.61375311e-01, -9.61788211e-03,  1.43789293e+02]
], dtype=np.float64)

# H = np.array([
#     [-2.44594058e-02, -4.75669460e-01,  3.67247188e+02],
#     [-4.34041615e-01,  5.08065338e-03,  1.20901686e+02],
#     [-5.98330506e-05 ,-7.62411614e-05 , 1.00000000e+00]]
#     , dtype=np.float64)

def move_robot_point(device,M,u,v):
    Xa, Ya = apply_affine(M, u, v) # Using Affine
    # Xa, Ya = apply_homography(H, u, v) # Using Homography
    print(f"Affine:  pixel({u:.3f}, {v:.3f}) -> robot({Xa:.6f}, {Ya:.6f})")
    move_to_specific_position(device, x=Xa, y=Ya, z=-45)
    time.sleep(1)

def read_json_for_path_points(json_path: str="captures/solution_path_points_unwarped.json"):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        print(type(data))
    return data["unwarped_path_pixels"]

def explain_and_verify_maze_solution_with_llm(
    maze_json_path: str = "captures/result.json",
    solution_json_path: str = "captures/solution_path_points.json",
    out_json_path: str = "captures/solution_llm_report.json",
):
    # 1) Load maze + solution JSON
    with open(maze_json_path, "r", encoding="utf-8") as f:
        maze = json.load(f)

    with open(solution_json_path, "r", encoding="utf-8") as f:
        sol = json.load(f)

    prompt = f"""You are a maze-solution explanation agent.

Maze:
- rows: {maze['grid_rows']}
- cols: {maze['grid_cols']}
- Cell values: 1 = free, 0 = wall.
Start cell: {sol['start_cell']}
End cell:   {sol['end_cell']}

Here is the path as cells (in order):
{sol['path_cells']}

Task:
1. Verify that each step in the path moves only up/down/left/right.
2. Verify that all intermediate cells have value=1 (start/end may be 0).
3. Output a JSON object with:
   - "moves": an array of "U","D","L","R" for each step between consecutive cells
   - "summary": 2-3 sentences describing the path in natural language
   - "valid": true/false depending on whether the path obeys the rules.

Respond with ONLY the JSON.
"""

    # 2) Load API key from .env and create Gemini client
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Please create a .env file with GEMINI_API_KEY=your_key"
        )

    client = genai.Client(api_key=api_key)

    # 3) Call Gemini with our prompt
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    raw_text = (response.text or "").strip()

    if raw_text.startswith("```"):
        parts = raw_text.split("```")
        if len(parts) >= 2:
            raw_text = parts[1].strip()
        if raw_text.lower().startswith("json"):
            raw_text = raw_text[4:].strip()

    # 5) Parse JSON safely
    try:
        llm_result = json.loads(raw_text)
    except json.JSONDecodeError as e:
        # Fallback: wrap raw text + error so you can debug without crashing
        llm_result = {
            "summary": "LLM response could not be parsed as JSON.",
            "moves": [],
            "valid": False,
            "raw_response": raw_text,
            "parse_error": str(e),
        }

    # 6) Add some extra metadata (helpful for debugging/report)
    llm_result.setdefault("summary", "")
    llm_result.setdefault("moves", [])
    llm_result.setdefault("valid", None)

    llm_result["maze_rows"] = maze["grid_rows"]
    llm_result["maze_cols"] = maze["grid_cols"]
    llm_result["start_cell"] = sol["start_cell"]
    llm_result["end_cell"] = sol["end_cell"]
    llm_result["path_length_cells"] = len(sol.get("path_cells", []))

    # 7) Save report JSON
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(llm_result, f, indent=2)

    # Optional: also print a short summary to console
    print("LLM summary:", llm_result.get("summary", ""))
    print("LLM says path valid?:", llm_result.get("valid"))

    return llm_result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", help="Start: 'red' (default), 'red', or 'row,col'", default='red')
    ap.add_argument("--end", help="End: 'green' (default), 'green', or 'row,col'", default='green')
    args = ap.parse_args()
    start = args.start
    end = args.end

    device = pydobot.Dobot(port="COM17")
    device.speed(50, 50)
    move_to_home(device)
    time.sleep(2)
    capture_maze_corners_from_camera() #1
    warp_maze_image_from_json() #2
    analyze_maze_circles_and_grid() #3
    solve_maze_from_json(start=start, end=end) #4
    report = explain_and_verify_maze_solution_with_llm()
    if not report.get("valid", True):
        print("LLM flagged path as invalid. Aborting robot execution.")
        device.close()
        return
    unwarp_and_overlay_path() #5

    # Example pixel coordinates from clicks
    pixel_coords = read_json_for_path_points()

    for (u, v) in pixel_coords:
        move_robot_point(device ,M, u, v) 

    device.close()
    
if __name__ == "__main__":
    main()
