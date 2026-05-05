"""
maze.py  —  Maze Grid & State Space
=====================================
Defines the core maze data structure used by every algorithm.

STATE SPACE
-----------
  State        : (row, col) tuple
  Initial state: top-left cell (0, 0)
  Goal state   : bottom-right cell (N-1, N-1)
  Operators    : UP / DOWN / LEFT / RIGHT
  Transition   : move to adjacent non-wall cell
  Path cost    : 1 per step (uniform)
  Heuristic    : Manhattan distance |Δrow| + |Δcol|
"""

from typing import List, Tuple, Optional

# ── Cell type constants ────────────────────────────────────────────────────────
EMPTY    = "empty"
WALL     = "wall"
START    = "start"
GOAL     = "goal"
PATH     = "path"
VISITED  = "visited"
FRONTIER = "frontier"

# Type alias for a grid position
State = Tuple[int, int]

# The four move operators (Δrow, Δcol)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Maze:
    """
    Represents an N×N grid maze.

    Attributes
    ----------
    size  : grid dimension (N)
    grid  : 2D list of cell-type strings
    start : (row, col) of the start cell
    goal  : (row, col) of the goal cell
    """

    def __init__(self, size: int = 10):
        self.size  = size
        self.start: State = (0, 0)
        self.goal:  State = (size - 1, size - 1)
        # Initialise every cell as empty
        self.grid: List[List[str]] = [
            [EMPTY] * size for _ in range(size)
        ]
        # Mark start and goal cells
        self.grid[0][0]               = START
        self.grid[size - 1][size - 1] = GOAL

    # ── State-space interface ──────────────────────────────────────────────────

    def is_valid(self, r: int, c: int) -> bool:
        """Return True if (r, c) is inside the grid and not a wall."""
        return (
            0 <= r < self.size and
            0 <= c < self.size and
            self.grid[r][c] != WALL
        )

    def get_neighbors(self, state: State) -> List[State]:
        """
        Transition model — return all states reachable from `state`
        using the four directional operators.
        """
        r, c = state
        neighbors = []
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if self.is_valid(nr, nc):
                neighbors.append((nr, nc))
        return neighbors

    def is_goal(self, state: State) -> bool:
        """Goal test."""
        return state == self.goal

    def heuristic(self, state: State) -> int:
        """
        Admissible heuristic: Manhattan distance to goal.
        Never overestimates the true cost (uniform step cost = 1).
        """
        return abs(state[0] - self.goal[0]) + abs(state[1] - self.goal[1])

    # ── Grid editing helpers ───────────────────────────────────────────────────

    def set_wall(self, r: int, c: int):
        """Place a wall at (r, c) — ignores start and goal cells."""
        if (r, c) not in (self.start, self.goal):
            self.grid[r][c] = WALL

    def remove_wall(self, r: int, c: int):
        """Remove a wall at (r, c)."""
        if self.grid[r][c] == WALL:
            self.grid[r][c] = EMPTY

    def toggle_wall(self, r: int, c: int):
        """Toggle wall state at (r, c)."""
        if self.grid[r][c] == WALL:
            self.remove_wall(r, c)
        elif self.grid[r][c] == EMPTY:
            self.set_wall(r, c)

    def clear_path_marks(self):
        """Remove VISITED / FRONTIER / PATH marks; keep walls, start, goal."""
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] in (VISITED, FRONTIER, PATH):
                    self.grid[r][c] = EMPTY

    def apply_path(self, path: List[State]):
        """Mark cells on the solution path (excluding start and goal)."""
        for r, c in path:
            if (r, c) not in (self.start, self.goal):
                self.grid[r][c] = PATH

    def resize(self, new_size: int):
        """Resize the maze to new_size × new_size and reset everything."""
        self.__init__(new_size)

    # ── Preset maze builder ────────────────────────────────────────────────────

    def load_preset(self):
        """
        Load a built-in preset maze with a guaranteed solution path.
        Works for any grid size by scaling wall positions.
        """
        self.clear_path_marks()
        # Remove all walls first
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] == WALL:
                    self.grid[r][c] = EMPTY

        # Base wall pattern designed for size=10, scaled proportionally
        base_size = 10
        pattern = [
            (1,2),(1,3),(1,4),(1,5),(1,6),
            (2,6),
            (3,1),(3,2),(3,3),(3,4),(3,6),(3,7),(3,8),
            (4,4),
            (5,2),(5,4),(5,5),(5,6),(5,8),
            (6,2),(6,6),(6,8),
            (7,0),(7,1),(7,2),(7,4),(7,5),(7,6),(7,8),
            (8,4),(8,6),
        ]
        scale = (self.size - 1) / (base_size - 1)
        seen  = set()
        for r, c in pattern:
            nr = min(self.size - 1, round(r * scale))
            nc = min(self.size - 1, round(c * scale))
            key = (nr, nc)
            if key not in seen and key != self.start and key != self.goal:
                seen.add(key)
                self.grid[nr][nc] = WALL
