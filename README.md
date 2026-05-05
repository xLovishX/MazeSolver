# Maze Solver — Advanced AI Mini Project
## GUI Desktop App · Python · Tkinter

A pop-out desktop application that lets you draw mazes, choose any of
five AI search algorithms, watch the solver animate step by step, and
read the full results — all inside a clean GUI window.

---

## Project Structure

```
maze_gui/
├── app.py          ← Main GUI application  (run this)
├── maze.py         ← Maze grid & state-space definition
├── algorithms.py   ← BFS, DFS, A*, AO*, MinMax
└── README.md
```

---

## How to Run

```bash
# 1. Make sure Python 3.8+ is installed
python --version

# 2. No extra libraries needed — only tkinter (built into Python)
#    On Ubuntu/Debian if tkinter is missing:
#    sudo apt-get install python3-tk

# 3. Run the app
python app.py
```

---

## Features

| Feature | Details |
|---|---|
| Draw walls | Click or drag on the maze to place/erase walls |
| Set start/goal | Switch edit mode and click any cell |
| Resize maze | Slider from 6×6 up to 20×20 |
| 5 algorithms | BFS · DFS · A* · AO* · MinMax |
| Animation | Step-by-step with speed control |
| Results panel | Steps · Nodes explored · Time · Frontier peak · Full path |
| Algorithm info | Description · Complexity · Data structure |
| Comparison table | All 5 algorithms side by side |

---

## State Space Definition

| Component | Definition |
|---|---|
| State | (row, col) grid position |
| Initial state | (0, 0) — top-left [S] |
| Goal state | (N-1, N-1) — bottom-right [G] |
| Operators | UP / DOWN / LEFT / RIGHT |
| Transition | Move to adjacent non-wall cell |
| Path cost | 1 per step (uniform) |
| Heuristic | Manhattan distance \|Δrow\| + \|Δcol\| |

---

## Algorithm Summary

| Algorithm | Complete | Optimal | Time | Space |
|---|---|---|---|---|
| BFS | Yes | Yes | O(b^d) | O(b^d) |
| DFS | Yes* | No | O(b^m) | O(b·m) |
| A* | Yes | Yes | O(b^d) | O(b^d) |
| AO* | Yes | Yes | O(b^d) | O(b^d) |
| MinMax | Yes | Game | O(b^d) | O(b·d) |

`b` = branching factor · `d` = solution depth · `m` = max depth  
`*` DFS is complete on finite graphs with visited tracking
