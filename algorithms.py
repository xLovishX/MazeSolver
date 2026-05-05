"""
algorithms.py  —  AI Search Algorithms
========================================
Implements BFS, DFS, A*, AO*, and MinMax on the Maze state space.

Each function returns:
    path          : List[State] from start → goal, or None
    visited_order : List[State] in the order cells were expanded
    frontier_order: List[State] cells added to the frontier
    nodes_explored: int   — total states popped and expanded
    frontier_peak : int   — maximum frontier size seen during search
    elapsed_ms    : float — wall-clock time in milliseconds
"""

import time
import heapq
from collections import deque
from typing import List, Optional, Tuple, Dict

from maze import Maze, State


# ── Shared result type ────────────────────────────────────────────────────────
class SearchResult:
    """Holds everything produced by a single algorithm run."""

    def __init__(
        self,
        path:           Optional[List[State]],
        visited_order:  List[State],
        frontier_order: List[State],
        nodes_explored: int,
        frontier_peak:  int,
        elapsed_ms:     float,
    ):
        self.path           = path
        self.visited_order  = visited_order
        self.frontier_order = frontier_order
        self.nodes_explored = nodes_explored
        self.frontier_peak  = frontier_peak
        self.elapsed_ms     = round(elapsed_ms, 3)
        self.steps          = len(path) - 1 if path else 0

    @property
    def found(self) -> bool:
        return self.path is not None


# ── Helper: reconstruct path from parent map ──────────────────────────────────
def _reconstruct(parent: Dict[State, Optional[State]],
                 start: State, goal: State) -> Optional[List[State]]:
    """
    Walk parent pointers backward from goal to start.
    Returns the path as a list [start, ..., goal], or None if goal unreachable.
    """
    if goal not in parent:
        return None
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = parent.get(node)
    path.reverse()
    return path if path[0] == start else None


# ── 1. Breadth-First Search ───────────────────────────────────────────────────
def bfs(maze: Maze) -> SearchResult:
    """
    BFS — explores the maze level by level using a FIFO queue.

    Properties
    ----------
    Complete : Yes    Optimal : Yes (uniform cost)
    Time     : O(b^d)  Space : O(b^d)
    """
    t0 = time.perf_counter()

    start, goal = maze.start, maze.goal

    # Frontier: FIFO queue — shallowest nodes expanded first
    queue   = deque([start])
    visited = {start}                   # states already seen
    parent: Dict[State, Optional[State]] = {start: None}

    visited_order:  List[State] = []
    frontier_order: List[State] = []
    frontier_peak = 1

    while queue:
        frontier_peak = max(frontier_peak, len(queue))
        state = queue.popleft()         # expand the shallowest node
        visited_order.append(state)

        # Goal test
        if maze.is_goal(state):
            return SearchResult(
                path           = _reconstruct(parent, start, goal),
                visited_order  = visited_order,
                frontier_order = frontier_order,
                nodes_explored = len(visited_order),
                frontier_peak  = frontier_peak,
                elapsed_ms     = (time.perf_counter() - t0) * 1000,
            )

        # Expand: add unseen neighbors to the frontier
        for nb in maze.get_neighbors(state):
            if nb not in visited:
                visited.add(nb)
                parent[nb] = state
                queue.append(nb)
                frontier_order.append(nb)

    return SearchResult(None, visited_order, frontier_order,
                        len(visited_order), frontier_peak,
                        (time.perf_counter() - t0) * 1000)


# ── 2. Depth-First Search ─────────────────────────────────────────────────────
def dfs(maze: Maze) -> SearchResult:
    """
    DFS — dives deep before backtracking using a LIFO stack.

    Properties
    ----------
    Complete : Yes* (finite + visited set)   Optimal : No
    Time     : O(b^m)   Space : O(b*m)
    """
    t0 = time.perf_counter()

    start, goal = maze.start, maze.goal

    # Frontier: LIFO stack — deepest nodes expanded first
    stack   = [start]
    visited = set()
    parent: Dict[State, Optional[State]] = {start: None}

    visited_order:  List[State] = []
    frontier_order: List[State] = []
    frontier_peak = 1

    while stack:
        frontier_peak = max(frontier_peak, len(stack))
        state = stack.pop()             # expand the deepest available node

        if state in visited:
            continue
        visited.add(state)
        visited_order.append(state)

        # Goal test
        if maze.is_goal(state):
            return SearchResult(
                path           = _reconstruct(parent, start, goal),
                visited_order  = visited_order,
                frontier_order = frontier_order,
                nodes_explored = len(visited_order),
                frontier_peak  = frontier_peak,
                elapsed_ms     = (time.perf_counter() - t0) * 1000,
            )

        # Expand in reverse so natural (UP/DOWN/LEFT/RIGHT) order is tried first
        for nb in reversed(maze.get_neighbors(state)):
            if nb not in visited:
                if nb not in parent:
                    parent[nb] = state
                stack.append(nb)
                frontier_order.append(nb)

    return SearchResult(None, visited_order, frontier_order,
                        len(visited_order), frontier_peak,
                        (time.perf_counter() - t0) * 1000)


# ── 3. A* Search ─────────────────────────────────────────────────────────────
def astar(maze: Maze) -> SearchResult:
    """
    A* — combines actual cost g(n) and heuristic h(n).

    f(n) = g(n) + h(n)
    g(n) = steps from start to n  (exact)
    h(n) = Manhattan distance to goal  (admissible, never overestimates)

    Properties
    ----------
    Complete : Yes   Optimal : Yes (admissible heuristic)
    Time     : O(b^d)   Space : O(b^d)
    """
    t0 = time.perf_counter()

    start, goal = maze.start, maze.goal

    # Min-heap entries: (f_score, tie_breaker, state)
    counter = 0
    heap = [(maze.heuristic(start), counter, start)]

    g_score: Dict[State, int] = {start: 0}
    parent:  Dict[State, Optional[State]] = {start: None}
    closed   = set()                    # states fully expanded

    visited_order:  List[State] = []
    frontier_order: List[State] = []
    frontier_peak = 1

    while heap:
        frontier_peak = max(frontier_peak, len(heap))
        f, _, state = heapq.heappop(heap)

        if state in closed:
            continue
        closed.add(state)
        visited_order.append(state)

        # Goal test
        if maze.is_goal(state):
            return SearchResult(
                path           = _reconstruct(parent, start, goal),
                visited_order  = visited_order,
                frontier_order = frontier_order,
                nodes_explored = len(visited_order),
                frontier_peak  = frontier_peak,
                elapsed_ms     = (time.perf_counter() - t0) * 1000,
            )

        # Expand neighbors
        for nb in maze.get_neighbors(state):
            if nb in closed:
                continue
            tentative_g = g_score[state] + 1   # uniform step cost = 1
            if tentative_g < g_score.get(nb, float("inf")):
                g_score[nb] = tentative_g
                parent[nb]  = state
                f_new = tentative_g + maze.heuristic(nb)
                counter += 1
                heapq.heappush(heap, (f_new, counter, nb))
                frontier_order.append(nb)

    return SearchResult(None, visited_order, frontier_order,
                        len(visited_order), frontier_peak,
                        (time.perf_counter() - t0) * 1000)


# ── 4. AO* Search ─────────────────────────────────────────────────────────────
def aostar(maze: Maze) -> SearchResult:
    """
    AO* — designed for AND-OR graphs.

    In a pure maze (all-OR graph) we introduce AND semantics by
    decomposing each node into two sub-problems:
        AND-1 : align on the goal row    (vertical distance)
        AND-2 : align on the goal column (horizontal distance)
    Both must be resolved → combined heuristic = Manhattan distance.

    After expanding each node the cost is back-propagated up
    the partial solution graph (parent chain).

    Properties
    ----------
    Complete : Yes   Optimal : Yes
    Time     : O(b^d)   Space : O(b^d)
    """
    t0 = time.perf_counter()

    start, goal = maze.start, maze.goal

    # cost[s] = best estimated total cost through s
    cost: Dict[State, float] = {start: maze.heuristic(start)}
    parent: Dict[State, Optional[State]] = {start: None}
    children: Dict[State, List[State]]   = {}   # AND children per node

    counter = 0
    heap = [(cost[start], counter, start)]
    closed = set()

    visited_order:  List[State] = []
    frontier_order: List[State] = []
    frontier_peak = 1

    while heap:
        frontier_peak = max(frontier_peak, len(heap))
        _, _, state = heapq.heappop(heap)

        if state in closed:
            continue
        closed.add(state)
        visited_order.append(state)

        # Goal test
        if maze.is_goal(state):
            return SearchResult(
                path           = _reconstruct(parent, start, goal),
                visited_order  = visited_order,
                frontier_order = frontier_order,
                nodes_explored = len(visited_order),
                frontier_peak  = frontier_peak,
                elapsed_ms     = (time.perf_counter() - t0) * 1000,
            )

        children[state] = []

        # Expand OR successors with AND-cost (Manhattan = row_dist + col_dist)
        for nb in maze.get_neighbors(state):
            if nb in closed:
                continue
            # New cost = steps so far + AND heuristic for the child
            nb_cost = (cost[state] - maze.heuristic(state)) + 1 + maze.heuristic(nb)
            if nb_cost < cost.get(nb, float("inf")):
                cost[nb]   = nb_cost
                parent[nb] = state
                children[state].append(nb)
                counter += 1
                heapq.heappush(heap, (nb_cost, counter, nb))
                frontier_order.append(nb)

        # Back-propagate revised costs up the parent chain
        ancestor = parent.get(state)
        while ancestor is not None:
            kids = children.get(ancestor, [])
            if kids:
                cost[ancestor] = min(cost.get(k, float("inf")) for k in kids)
            ancestor = parent.get(ancestor)

    return SearchResult(None, visited_order, frontier_order,
                        len(visited_order), frontier_peak,
                        (time.perf_counter() - t0) * 1000)


# ── 5. MinMax with Alpha-Beta Pruning ─────────────────────────────────────────
def minmax(maze: Maze) -> SearchResult:
    """
    MinMax — adversarial two-player search.

    MAX (Navigator) : moves toward the goal, minimises distance.
    MIN (Blocker)   : applies evaluation pressure, maximises distance.

    Alpha-Beta pruning cuts branches where the outcome is already decided,
    reducing the effective tree to O(b^(d/2)) in the best case.

    Implementation: guided BFS where each node expansion uses a
    depth-3 minimax lookahead to score and rank successors.

    Properties
    ----------
    Complete : Yes   Optimal : Game-optimal
    Time     : O(b^d) → O(b^(d/2)) with α-β   Space : O(b*d)
    """
    t0 = time.perf_counter()

    start, goal = maze.start, maze.goal
    DEPTH = 3   # minimax lookahead depth per step

    def mm_score(state: State, vis: frozenset, depth: int,
                 is_max: bool, alpha: float, beta: float) -> float:
        """
        Recursive minimax with alpha-beta pruning.
        Returns the heuristic value of `state` assuming optimal play.
        """
        h = maze.heuristic(state)
        if depth == 0 or h == 0:
            return float(h)

        successors = [nb for nb in maze.get_neighbors(state) if nb not in vis]
        if not successors:
            return float(h + 5)     # dead-end penalty

        if is_max:                  # MAX: pick move closest to goal
            val = float("inf")
            for nb in successors:
                val = min(val, mm_score(nb, vis | {nb}, depth - 1,
                                        False, alpha, beta))
                beta = min(beta, val)
                if beta <= alpha:
                    break           # α cut-off
            return val
        else:                       # MIN: pick move farthest from goal
            val = float("-inf")
            for nb in successors:
                val = max(val, mm_score(nb, vis | {nb}, depth - 1,
                                        True, alpha, beta) + 1)
                alpha = max(alpha, val)
                if beta <= alpha:
                    break           # β cut-off
            return val

    # Guided BFS: at each frontier node, rank successors via minimax
    queue   = deque([start])
    visited = {start}
    parent: Dict[State, Optional[State]] = {start: None}

    visited_order:  List[State] = []
    frontier_order: List[State] = []
    frontier_peak = 1

    while queue:
        frontier_peak = max(frontier_peak, len(queue))
        state = queue.popleft()
        visited_order.append(state)

        if maze.is_goal(state):
            return SearchResult(
                path           = _reconstruct(parent, start, goal),
                visited_order  = visited_order,
                frontier_order = frontier_order,
                nodes_explored = len(visited_order),
                frontier_peak  = frontier_peak,
                elapsed_ms     = (time.perf_counter() - t0) * 1000,
            )

        # Score each unvisited successor with minimax lookahead
        successors = [nb for nb in maze.get_neighbors(state) if nb not in visited]
        scored = []
        for nb in successors:
            score = mm_score(nb, frozenset(visited | {nb}),
                             DEPTH - 1, False, float("-inf"), float("inf"))
            scored.append((score, nb))

        # MAX picks the best-scored successor first
        scored.sort(key=lambda x: x[0])
        for _, nb in scored:
            if nb not in visited:
                visited.add(nb)
                parent[nb] = state
                queue.append(nb)
                frontier_order.append(nb)

    return SearchResult(None, visited_order, frontier_order,
                        len(visited_order), frontier_peak,
                        (time.perf_counter() - t0) * 1000)


# ── Algorithm registry ────────────────────────────────────────────────────────
ALGO_REGISTRY = {
    "BFS":    bfs,
    "DFS":    dfs,
    "A*":     astar,
    "AO*":    aostar,
    "MinMax": minmax,
}
