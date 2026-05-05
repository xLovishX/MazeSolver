"""
app.py  —  Maze Solver GUI  (Tkinter)
======================================
Pop-out window.  No terminal output — everything shown in the GUI.

Layout
------
  Left  : Clickable maze canvas + legend
  Right : Algorithm picker · Edit controls · Size/Speed sliders
          Results panel (Steps / Nodes / Time / Frontier peak / Full path)
          Algorithm info card · Comparison table · Run-All summary

Run:  python app.py
"""

import tkinter as tk
from tkinter import ttk
import copy, time

from maze       import Maze, EMPTY, WALL, START, GOAL, PATH, VISITED, FRONTIER
from algorithms import ALGO_REGISTRY, SearchResult

# ── Colour palette ─────────────────────────────────────────────────────────────
CELL_COLOR = {
    EMPTY:    "#F5F4EF",
    WALL:     "#2C2C2A",
    START:    "#1D9E75",
    GOAL:     "#7F77DD",
    PATH:     "#FAC775",
    VISITED:  "#DAEEF9",
    FRONTIER: "#B5D4F4",
}
ALGO_CLR = {
    "BFS":    "#378ADD",
    "DFS":    "#D85A30",
    "A*":     "#1D9E75",
    "AO*":    "#7F77DD",
    "MinMax": "#BA7517",
}
ALGO_INFO = {
    "BFS": dict(
        full="Breadth-First Search",
        complete="Yes", optimal="Yes",
        time="O(b^d)", space="O(b^d)", struct="FIFO Queue",
        desc=(
            "Explores every cell at depth d before depth d+1.\n"
            "Guarantees the shortest path on uniform-cost grids.\n"
            "Memory grows with frontier size (can be large)."
        ),
        when="Best when: shortest path needed and memory is available.",
    ),
    "DFS": dict(
        full="Depth-First Search",
        complete="Yes*", optimal="No",
        time="O(b^m)", space="O(b·m)", struct="LIFO Stack",
        desc=(
            "Dives as deep as possible before backtracking.\n"
            "Uses far less memory than BFS (linear in depth).\n"
            "Does NOT guarantee the shortest path.\n"
            "*Complete on finite graphs with visited-set tracking."
        ),
        when="Best when: memory is limited; any valid path is fine.",
    ),
    "A*": dict(
        full="A* Search",
        complete="Yes", optimal="Yes",
        time="O(b^d)", space="O(b^d)", struct="Min-Heap  f = g + h",
        desc=(
            "Combines actual cost g(n) and Manhattan heuristic h(n).\n"
            "Focuses search toward the goal — expands fewer nodes.\n"
            "Optimal when heuristic is admissible (never overestimates)."
        ),
        when="Best when: heuristic available. Most efficient grid solver.",
    ),
    "AO*": dict(
        full="AO* Search (AND-OR Graph)",
        complete="Yes", optimal="Yes",
        time="O(b^d)", space="O(b^d)", struct="Min-Heap + Back-propagation",
        desc=(
            "Designed for AND-OR graphs (sub-goal decomposition).\n"
            "Each node decomposes into row-goal AND column-goal.\n"
            "Costs back-propagate up the solution graph after expansion."
        ),
        when="Best when: hierarchical planning or sub-goal decomposition.",
    ),
    "MinMax": dict(
        full="MinMax + α-β Pruning",
        complete="Yes", optimal="Game-optimal",
        time="O(b^d/2) w/α-β", space="O(b·d)", struct="Recursive tree + α-β",
        desc=(
            "Two-player adversarial search.\n"
            "MAX (Navigator) minimises distance to goal.\n"
            "MIN (Blocker) maximises it. α-β pruning cuts branches\n"
            "that cannot affect the outcome — halves effective depth."
        ),
        when="Best when: adversarial setting or worst-case planning.",
    ),
}

BG     = "#EEECE5"
PANEL  = "#FFFFFF"
BORDER = "#D3D1C7"
TEXT   = "#2C2C2A"
MUTED  = "#6B6860"
SUC    = "#166F50"
FAIL   = "#991F1F"
ACC    = "#0C447C"


# ═══════════════════════════════════════════════════════════════════════════════
class MazeSolverApp(tk.Tk):
    """Main pop-out window — inherits tk.Tk so it opens automatically."""

    def __init__(self):
        super().__init__()
        self.title("Maze Solver — AI Search Algorithms")
        self.configure(bg=BG)
        self.minsize(960, 660)

        # Centre on screen
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"1140x740+{(sw-1140)//2}+{(sh-740)//2}")

        # ── State variables ────────────────────────────────────────────────
        self.maze_size  = tk.IntVar(value=10)
        self.sel_algo   = tk.StringVar(value="BFS")
        self.edit_mode  = tk.StringVar(value="wall")
        self.anim_speed = tk.IntVar(value=25)   # ms per animation frame

        self.maze       = Maze(10)
        self.maze.load_preset()
        self.cell_px    = 44
        self.is_running = False
        self.after_id   = None

        # ── Build layout ───────────────────────────────────────────────────
        self._build_ui()
        self._draw_maze()
        self._select_algo("BFS")

        self.bind("<Configure>", lambda e: self._on_window_resize())

    # ══════════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)
        self._build_left()
        self._build_right()

    # ── Left: maze canvas ────────────────────────────────────────────────

    def _build_left(self):
        f = tk.Frame(self, bg=BG, padx=14, pady=12)
        f.grid(row=0, column=0, sticky="nsew")
        f.rowconfigure(1, weight=1)
        f.columnconfigure(0, weight=1)

        # Header
        hdr = tk.Frame(f, bg=BG)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        tk.Label(hdr, text="Maze Solver",
                 font=("Helvetica", 17, "bold"), bg=BG, fg=TEXT).pack(side="left")
        tk.Label(hdr, text="AI Search Algorithms",
                 font=("Helvetica", 11), bg=BG, fg=MUTED).pack(side="right")

        # Canvas
        cf = tk.Frame(f, bg=BORDER)
        cf.grid(row=1, column=0, sticky="nsew")
        self.canvas = tk.Canvas(cf, bg=CELL_COLOR[EMPTY],
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=1, pady=1)
        self.canvas.bind("<ButtonPress-1>", self._on_click)
        self.canvas.bind("<B1-Motion>",     self._on_drag)

        # Legend
        leg = tk.Frame(f, bg=BG)
        leg.grid(row=2, column=0, sticky="w", pady=(7, 0))
        for label, ctype in [("Start", START), ("Goal", GOAL), ("Wall", WALL),
                              ("Path", PATH), ("Visited", VISITED), ("Frontier", FRONTIER)]:
            sq = tk.Canvas(leg, width=12, height=12, bg=BG, highlightthickness=0)
            sq.pack(side="left", padx=(0, 2))
            sq.create_rectangle(1, 1, 11, 11,
                                 fill=CELL_COLOR[ctype], outline=BORDER, width=.6)
            tk.Label(leg, text=label, font=("Helvetica", 9),
                     bg=BG, fg=MUTED).pack(side="left", padx=(0, 10))

    # ── Right: scrollable control panel ─────────────────────────────────

    def _build_right(self):
        outer = tk.Frame(self, bg=BG)
        outer.grid(row=0, column=1, sticky="nsew")
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)

        rc = tk.Canvas(outer, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=rc.yview)
        rc.configure(yscrollcommand=sb.set)
        sb.grid(row=0, column=1, sticky="ns")
        rc.grid(row=0, column=0, sticky="nsew")

        self.rp = tk.Frame(rc, bg=BG, padx=12, pady=10)
        wid = rc.create_window((0, 0), window=self.rp, anchor="nw")

        self.rp.bind("<Configure>",
                     lambda e: rc.configure(scrollregion=rc.bbox("all")))
        rc.bind("<Configure>",
                lambda e: rc.itemconfig(wid, width=e.width))
        rc.bind_all("<MouseWheel>",
                    lambda e: rc.yview_scroll(-1*(e.delta//120), "units"))

        self._build_algo_section()
        self._build_controls()
        self._build_results_section()
        self._build_info_section()
        self._build_cmp_table()

    # ── Algorithm buttons ────────────────────────────────────────────────

    def _build_algo_section(self):
        self._slbl(self.rp, "Choose Algorithm")
        g = tk.Frame(self.rp, bg=BG)
        g.pack(fill="x", pady=(0, 10))
        g.columnconfigure((0, 1), weight=1)

        self._abtns = {}
        for i, name in enumerate(ALGO_REGISTRY):
            dot_color = ALGO_CLR[name]
            b = tk.Button(
                g, text=f"  {name}",
                font=("Helvetica", 11, "bold"),
                bg=PANEL, fg=TEXT, relief="flat", bd=0,
                padx=8, pady=7, cursor="hand2",
                highlightbackground=BORDER, highlightthickness=1,
                anchor="w",
                command=lambda n=name: self._select_algo(n),
            )
            b.grid(row=i // 2, column=i % 2, padx=3, pady=3, sticky="ew")
            self._abtns[name] = b

        # Run All button (full width)
        self._run_all_btn = tk.Button(
            g, text="⬤  Run All Algorithms",
            font=("Helvetica", 10, "bold"),
            bg="#2C2C2A", fg="white", relief="flat", bd=0,
            padx=8, pady=7, cursor="hand2",
            highlightbackground=BORDER, highlightthickness=1,
            command=self._run_all,
        )
        self._run_all_btn.grid(row=3, column=0, columnspan=2,
                               padx=3, pady=3, sticky="ew")

    # ── Edit mode + size + speed + action buttons ────────────────────────

    def _build_controls(self):
        self._slbl(self.rp, "Edit Mode")
        mf = tk.Frame(self.rp, bg=BG)
        mf.pack(fill="x", pady=(0, 8))
        self._mbtns = {}
        for m in ("wall", "start", "goal", "erase"):
            b = tk.Button(
                mf, text=m.capitalize(),
                font=("Helvetica", 10), bg=PANEL, fg=MUTED,
                relief="flat", bd=0, padx=10, pady=5,
                cursor="hand2",
                highlightbackground=BORDER, highlightthickness=1,
                command=lambda mm=m: self._set_mode(mm),
            )
            b.pack(side="left", padx=(0, 5))
            self._mbtns[m] = b
        self._set_mode("wall")

        self._slbl(self.rp, "Maze Size")
        szr = tk.Frame(self.rp, bg=BG)
        szr.pack(fill="x", pady=(0, 8))
        tk.Label(szr, text="6",  font=("Helvetica", 10), bg=BG, fg=MUTED).pack(side="left")
        ttk.Scale(szr, from_=6, to=20, orient="horizontal",
                  variable=self.maze_size,
                  command=self._on_size_change).pack(side="left", fill="x",
                                                     expand=True, padx=5)
        tk.Label(szr, text="20", font=("Helvetica", 10), bg=BG, fg=MUTED).pack(side="left")
        self._sz_lbl = tk.Label(szr, text="10×10",
                                font=("Helvetica", 10, "bold"),
                                bg=BG, fg=TEXT, width=5)
        self._sz_lbl.pack(side="left", padx=(6, 0))

        self._slbl(self.rp, "Animation Speed")
        spr = tk.Frame(self.rp, bg=BG)
        spr.pack(fill="x", pady=(0, 10))
        tk.Label(spr, text="Fast", font=("Helvetica", 10),
                 bg=BG, fg=MUTED).pack(side="left")
        ttk.Scale(spr, from_=5, to=400, orient="horizontal",
                  variable=self.anim_speed).pack(side="left", fill="x",
                                                 expand=True, padx=5)
        tk.Label(spr, text="Slow", font=("Helvetica", 10),
                 bg=BG, fg=MUTED).pack(side="left")

        bf = tk.Frame(self.rp, bg=BG)
        bf.pack(fill="x", pady=(0, 12))
        self._run_btn = self._mkbtn(bf, "▶  Run", TEXT, PANEL, self._run_algo,
                                    bold=True)
        self._run_btn.pack(side="left", padx=(0, 5))
        self._mkbtn(bf, "Clear",   TEXT, PANEL, self._clear_path).pack(side="left", padx=(0,5))
        self._mkbtn(bf, "Preset",  TEXT, PANEL, self._load_preset).pack(side="left", padx=(0,5))
        self._mkbtn(bf, "Reset",   TEXT, PANEL, self._reset).pack(side="left")

    def _mkbtn(self, parent, text, fg, bg, cmd, bold=False):
        return tk.Button(
            parent, text=text,
            font=("Helvetica", 10, "bold" if bold else "normal"),
            bg=bg, fg=fg, relief="flat", bd=0,
            padx=11, pady=6, cursor="hand2",
            highlightbackground=BORDER, highlightthickness=1,
            command=cmd,
        )

    # ── Results panel ────────────────────────────────────────────────────

    def _build_results_section(self):
        self._slbl(self.rp, "Results")

        card = tk.Frame(self.rp, bg=PANEL,
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(0, 10))

        # Header row
        hdr = tk.Frame(card, bg=PANEL)
        hdr.pack(fill="x", padx=12, pady=(10, 6))
        self._r_dot = tk.Canvas(hdr, width=10, height=10,
                                bg=PANEL, highlightthickness=0)
        self._r_dot.pack(side="left", padx=(0, 6))
        self._r_dot.create_oval(1, 1, 9, 9,
                                fill=ALGO_CLR["BFS"], outline="")
        self._r_algoname = tk.Label(hdr, text="BFS — Breadth-First Search",
                                    font=("Helvetica", 12, "bold"),
                                    bg=PANEL, fg=TEXT)
        self._r_algoname.pack(side="left")
        self._r_badge = tk.Label(hdr, text="waiting",
                                 font=("Helvetica", 9),
                                 bg="#E6F1FB", fg="#0C447C",
                                 padx=8, pady=2)
        self._r_badge.pack(side="right")

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        # Metric rows — match terminal format exactly
        self._rlbls = {}
        for key, label in [("steps", "Steps"),
                            ("nodes", "Nodes explored"),
                            ("time",  "Time"),
                            ("peak",  "Frontier peak"),
                            ("pnodes","Path nodes")]:
            row = tk.Frame(card, bg=PANEL)
            row.pack(fill="x", padx=12, pady=2)
            tk.Label(row, text=f"{label} :",
                     font=("Helvetica", 10), bg=PANEL, fg=MUTED,
                     width=17, anchor="w").pack(side="left")
            v = tk.Label(row, text="—",
                         font=("Courier", 11, "bold"),
                         bg=PANEL, fg=MUTED)
            v.pack(side="left")
            self._rlbls[key] = v

        # Path display block
        tk.Frame(card, bg=BORDER, height=1).pack(fill="x", pady=(6, 0))
        ph = tk.Frame(card, bg="#F1EFE8")
        ph.pack(fill="x")
        tk.Label(ph, text="PATH",
                 font=("Helvetica", 9, "bold"),
                 bg="#F1EFE8", fg=MUTED,
                 padx=12, pady=4).pack(side="left")

        pb = tk.Frame(card, bg="#F1EFE8")
        pb.pack(fill="x", padx=12, pady=(0, 10))
        self._path_txt = tk.Text(
            pb, height=4, font=("Courier", 9),
            bg="#F1EFE8", fg=TEXT, relief="flat",
            wrap="word", state="disabled",
            highlightthickness=0,
        )
        self._path_txt.pack(fill="x")

    # ── Algorithm info card ──────────────────────────────────────────────

    def _build_info_section(self):
        self._slbl(self.rp, "Algorithm Info")

        card = tk.Frame(self.rp, bg=PANEL,
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(0, 10))

        self._i_title = tk.Label(card, text="",
                                 font=("Helvetica", 12, "bold"),
                                 bg=PANEL, fg=TEXT,
                                 padx=12, pady=8, anchor="w")
        self._i_title.pack(fill="x")
        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        pg = tk.Frame(card, bg=PANEL, padx=12, pady=8)
        pg.pack(fill="x")
        pg.columnconfigure((1, 3), weight=1)
        self._iprops = {}
        defs = [("Complete", "complete", 0, 0),
                ("Optimal",  "optimal",  0, 2),
                ("Time",     "time",     1, 0),
                ("Space",    "space",    1, 2),
                ("Structure","struct",   2, 0),
                ("Use when", "when",     3, 0)]
        for lbl, key, r, c in defs:
            tk.Label(pg, text=lbl+":", font=("Helvetica", 9),
                     bg=PANEL, fg=MUTED).grid(row=r, column=c,
                                              sticky="w", padx=(0,4), pady=2)
            span = 3 if key == "when" else 1
            v = tk.Label(pg, text="",
                         font=("Courier", 9, "bold" if key not in ("struct","when") else "normal"),
                         bg=PANEL, fg=ACC, anchor="w", wraplength=240,
                         justify="left")
            v.grid(row=r, column=c+1, columnspan=span, sticky="w", pady=2)
            self._iprops[key] = v

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")
        self._i_desc = tk.Label(card, text="",
                                font=("Helvetica", 10),
                                bg=PANEL, fg=MUTED,
                                padx=12, pady=8,
                                justify="left", anchor="w",
                                wraplength=290)
        self._i_desc.pack(fill="x")

    # ── Comparison table ─────────────────────────────────────────────────

    def _build_cmp_table(self):
        self._slbl(self.rp, "Algorithm Comparison")

        card = tk.Frame(self.rp, bg=PANEL,
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(0, 14))

        headers = ["Algo", "Complete", "Optimal", "Time", "Space"]
        widths  = [8, 9, 9, 10, 10]

        hf = tk.Frame(card, bg="#F1EFE8")
        hf.pack(fill="x")
        for h, w in zip(headers, widths):
            tk.Label(hf, text=h,
                     font=("Helvetica", 9, "bold"),
                     bg="#F1EFE8", fg=MUTED,
                     width=w, anchor="w",
                     padx=6, pady=4).pack(side="left")
        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        data = [
            ("BFS",    "Yes",  "Yes",  "O(b^d)", "O(b^d)"),
            ("DFS",    "Yes*", "No",   "O(b^m)", "O(b·m)"),
            ("A*",     "Yes",  "Yes",  "O(b^d)", "O(b^d)"),
            ("AO*",    "Yes",  "Yes",  "O(b^d)", "O(b^d)"),
            ("MinMax", "Yes",  "Game", "O(b^d)", "O(b·d)"),
        ]
        self._cmp_rows = {}
        for rd in data:
            name = rd[0]
            rf   = tk.Frame(card, bg=PANEL)
            rf.pack(fill="x")
            cells = []
            for i, (val, w) in enumerate(zip(rd, widths)):
                fg = TEXT
                if i == 1: fg = SUC if val.startswith("Y") else FAIL
                if i == 2: fg = SUC if val=="Yes" else (MUTED if val=="Game" else FAIL)
                lbl = tk.Label(rf, text=val,
                               font=("Courier", 9, "bold" if i==0 else "normal"),
                               bg=PANEL, fg=fg, width=w,
                               anchor="w", padx=6, pady=3)
                lbl.pack(side="left")
                cells.append(lbl)
            self._cmp_rows[name] = (rf, cells)
            tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        tk.Label(card,
                 text="b=branching factor  d=solution depth  m=max depth",
                 font=("Helvetica", 8), bg=PANEL, fg=MUTED,
                 padx=6, pady=4, anchor="w").pack(fill="x")

    # ── Helper: section label ────────────────────────────────────────────

    def _slbl(self, parent, text):
        tk.Label(parent, text=text.upper(),
                 font=("Helvetica", 9, "bold"),
                 bg=BG, fg=MUTED, anchor="w").pack(fill="x", pady=(8, 3))

    # ══════════════════════════════════════════════════════════════════════
    # MAZE CANVAS
    # ══════════════════════════════════════════════════════════════════════

    def _calc_cell_px(self):
        self.canvas.update_idletasks()
        w = max(1, self.canvas.winfo_width())
        h = max(1, self.canvas.winfo_height())
        self.cell_px = max(10, min(w, h) // self.maze.size - 1)

    def _draw_maze(self):
        """Full redraw of the maze canvas."""
        self._calc_cell_px()
        px = self.cell_px
        self.canvas.delete("all")
        for r in range(self.maze.size):
            for c in range(self.maze.size):
                self._draw_cell(r, c, px)

    def _draw_cell(self, r, c, px=None):
        """Draw a single cell (create or update)."""
        if px is None:
            px = self.cell_px
        x0 = c * (px + 1) + 1
        y0 = r * (px + 1) + 1
        x1 = x0 + px
        y1 = y0 + px
        tag = f"c{r}_{c}"
        self.canvas.delete(tag)

        ct   = self.maze.grid[r][c]
        fill = CELL_COLOR.get(ct, CELL_COLOR[EMPTY])
        self.canvas.create_rectangle(x0, y0, x1, y1,
                                     fill=fill, outline=BORDER,
                                     width=.5, tags=tag)
        if ct == START:
            self.canvas.create_text(
                (x0+x1)//2, (y0+y1)//2, text="S",
                font=("Helvetica", max(8, px//3), "bold"),
                fill="white", tags=tag)
        elif ct == GOAL:
            self.canvas.create_text(
                (x0+x1)//2, (y0+y1)//2, text="G",
                font=("Helvetica", max(8, px//3), "bold"),
                fill="white", tags=tag)

    def _xy_to_rc(self, x, y):
        px = self.cell_px
        c  = x // (px + 1)
        r  = y // (px + 1)
        if 0 <= r < self.maze.size and 0 <= c < self.maze.size:
            return r, c
        return None, None

    # ══════════════════════════════════════════════════════════════════════
    # INTERACTION
    # ══════════════════════════════════════════════════════════════════════

    def _on_click(self, e):
        if self.is_running: return
        r, c = self._xy_to_rc(e.x, e.y)
        if r is not None: self._edit(r, c)

    def _on_drag(self, e):
        if self.is_running: return
        r, c = self._xy_to_rc(e.x, e.y)
        if r is not None: self._edit(r, c)

    def _edit(self, r, c):
        m = self.edit_mode.get()
        g = self.maze.grid
        sr, sc = self.maze.start
        gr, gc = self.maze.goal
        if m == "wall" and g[r][c] == EMPTY:
            self.maze.set_wall(r, c);   self._draw_cell(r, c)
        elif m == "erase" and g[r][c] == WALL:
            self.maze.remove_wall(r, c); self._draw_cell(r, c)
        elif m == "start" and (r,c) != self.maze.goal:
            g[sr][sc] = EMPTY; self._draw_cell(sr, sc)
            self.maze.start = (r,c); g[r][c] = START; self._draw_cell(r,c)
        elif m == "goal" and (r,c) != self.maze.start:
            g[gr][gc] = EMPTY; self._draw_cell(gr, gc)
            self.maze.goal  = (r,c); g[r][c] = GOAL;  self._draw_cell(r,c)

    def _on_window_resize(self):
        if hasattr(self, "_rid"): self.after_cancel(self._rid)
        self._rid = self.after(110, self._draw_maze)

    def _on_size_change(self, val):
        n = int(float(val))
        self._sz_lbl.config(text=f"{n}×{n}")
        self._stop()
        self.maze = Maze(n)
        self._reset_res()
        self._draw_maze()

    def _load_preset(self):
        self._stop(); self.maze.load_preset()
        self._reset_res(); self._draw_maze()

    def _reset(self):
        self._stop()
        self.maze = Maze(int(self.maze_size.get()))
        self._reset_res(); self._draw_maze()

    def _clear_path(self):
        self._stop()
        self.maze.clear_path_marks()
        self._reset_res(); self._draw_maze()

    # ══════════════════════════════════════════════════════════════════════
    # ALGORITHM SELECTION
    # ══════════════════════════════════════════════════════════════════════

    def _select_algo(self, name):
        self.sel_algo.set(name)
        for n, b in self._abtns.items():
            if n == name:
                b.configure(bg=ALGO_CLR[n], fg="white")
            else:
                b.configure(bg=PANEL, fg=TEXT)
        # Update results header
        self._r_dot.delete("all")
        self._r_dot.create_oval(1, 1, 9, 9, fill=ALGO_CLR[name], outline="")
        info = ALGO_INFO[name]
        self._r_algoname.config(text=f"{name} — {info['full']}")
        # Highlight comparison row
        for n, (rf, cells) in self._cmp_rows.items():
            bg = "#F0EEE8" if n == name else PANEL
            rf.config(bg=bg)
            for cell in cells: cell.config(bg=bg)
        self._show_info(name)
        self._reset_res()

    def _show_info(self, name):
        info  = ALGO_INFO[name]
        color = ALGO_CLR[name]
        self._i_title.config(text=info["full"], fg=color)
        self._iprops["complete"].config(
            text=info["complete"],
            fg=SUC if info["complete"].startswith("Y") else FAIL)
        self._iprops["optimal"].config(
            text=info["optimal"],
            fg=SUC if info["optimal"]=="Yes" else (MUTED if "Game" in info["optimal"] else FAIL))
        self._iprops["time"].config(text=info["time"],    fg=ACC)
        self._iprops["space"].config(text=info["space"],  fg=ACC)
        self._iprops["struct"].config(text=info["struct"], fg=MUTED)
        self._iprops["when"].config(text=info["when"],    fg=MUTED)
        self._i_desc.config(text=info["desc"])

    def _set_mode(self, m):
        self.edit_mode.set(m)
        for mm, b in self._mbtns.items():
            b.configure(bg=TEXT if mm==m else PANEL,
                        fg=PANEL if mm==m else MUTED)

    # ══════════════════════════════════════════════════════════════════════
    # RUN SINGLE ALGORITHM
    # ══════════════════════════════════════════════════════════════════════

    def _run_algo(self):
        if self.is_running: return
        self._clear_path()
        name = self.sel_algo.get()
        fn   = ALGO_REGISTRY[name]
        self._badge("running…", "#E6F1FB", "#0C447C")
        result = fn(self.maze)          # run synchronously (fast)
        self.is_running = True
        self._run_btn.configure(state="disabled")
        self._run_all_btn.configure(state="disabled")
        self._animate(result, name)

    def _animate(self, result: SearchResult, name: str):
        """
        Animate visited + frontier cells frame by frame,
        then draw the solution path on completion.
        """
        # Build animation sequence: (row, col, cell_type)
        # Interleave visited and frontier in order they were discovered
        seq = []
        fset = set(result.frontier_order)
        vset = set(result.visited_order)

        # Mark frontier cells first pass (light blue)
        for state in result.frontier_order:
            seq.append((state[0], state[1], FRONTIER))
        # Then overwrite visited cells (darker blue) as they are expanded
        for state in result.visited_order:
            seq.append((state[0], state[1], VISITED))

        delay = max(5, self.anim_speed.get())
        idx   = [0]

        def step():
            # Process multiple frames per tick for speed > Fast
            batch = max(1, delay // 10)
            for _ in range(batch):
                if idx[0] >= len(seq):
                    break
                r, c, ct = seq[idx[0]]
                idx[0] += 1
                if self.maze.grid[r][c] == EMPTY:
                    self.maze.grid[r][c] = ct
                    self._draw_cell(r, c)

            if idx[0] < len(seq):
                self.after_id = self.after(max(1, delay), step)
            else:
                self._finish(result, name)

        step()

    def _finish(self, result: SearchResult, name: str):
        """Draw path + show results after animation."""
        if result.found:
            for r, c in result.path:
                if self.maze.grid[r][c] not in (START, GOAL):
                    self.maze.grid[r][c] = PATH
                    self._draw_cell(r, c)
            self._draw_step_numbers(result.path)
            self._badge("path found", "#EAF3DE", "#1A6B35")
        else:
            self._badge("no path found", "#FCEBEB", "#791F1F")

        self._show_results(result)
        self.is_running = False
        self._run_btn.configure(state="normal")
        self._run_all_btn.configure(state="normal")

    def _draw_step_numbers(self, path):
        """Show step index on each path cell (skip start/goal)."""
        px = self.cell_px
        fs = max(6, min(11, px // 4))
        for step, (r, c) in enumerate(path):
            if self.maze.grid[r][c] in (START, GOAL):
                continue
            x0 = c * (px+1) + 1
            y0 = r * (px+1) + 1
            cx = x0 + px // 2
            cy = y0 + px // 2
            tag = f"sn_{r}_{c}"
            self.canvas.create_text(cx, cy, text=str(step),
                                    font=("Helvetica", fs, "bold"),
                                    fill="#6B3A00", tags=tag)

    def _stop(self):
        if self.after_id:
            self.after_cancel(self.after_id)
            self.after_id = None
        self.is_running = False
        if hasattr(self, "_run_btn"):
            self._run_btn.configure(state="normal")
        if hasattr(self, "_run_all_btn"):
            self._run_all_btn.configure(state="normal")

    # ══════════════════════════════════════════════════════════════════════
    # RUN ALL ALGORITHMS
    # ══════════════════════════════════════════════════════════════════════

    def _run_all(self):
        """Run every algorithm on the same maze and show a summary popup."""
        if self.is_running: return
        self._clear_path()
        self._badge("running all…", "#E6F1FB", "#0C447C")
        self.update()

        results = {}
        maze_snapshot = copy.deepcopy(self.maze)
        for name, fn in ALGO_REGISTRY.items():
            mc = copy.deepcopy(maze_snapshot)
            results[name] = fn(mc)

        self._badge("done", "#EAF3DE", "#1A6B35")
        self._show_run_all_popup(results)

    def _show_run_all_popup(self, results: dict):
        """Pop-out window with a formatted comparison of all 5 results."""
        win = tk.Toplevel(self)
        win.title("Run All — Algorithm Comparison")
        win.configure(bg=BG)
        win.resizable(True, True)
        win.minsize(680, 520)

        # Centre popup over main window
        self.update_idletasks()
        x = self.winfo_x() + (self.winfo_width()  - 700) // 2
        y = self.winfo_y() + (self.winfo_height() - 540) // 2
        win.geometry(f"700x560+{x}+{y}")
        win.grab_set()   # modal

        # Title
        tk.Label(win, text="All Algorithms — Results Comparison",
                 font=("Helvetica", 14, "bold"),
                 bg=BG, fg=TEXT, padx=16, pady=12).pack(fill="x")

        # Table card
        card = tk.Frame(win, bg=PANEL,
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", padx=16, pady=(0, 10))

        cols   = ["Algorithm", "Status", "Steps", "Nodes", "Time (ms)", "Peak", "Path nodes"]
        widths = [12, 12, 7, 8, 12, 7, 10]

        hdr = tk.Frame(card, bg="#F1EFE8")
        hdr.pack(fill="x")
        for h, w in zip(cols, widths):
            tk.Label(hdr, text=h, font=("Helvetica", 9, "bold"),
                     bg="#F1EFE8", fg=MUTED,
                     width=w, anchor="w", padx=6, pady=5).pack(side="left")
        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        for name, res in results.items():
            color = ALGO_CLR[name]
            rf    = tk.Frame(card, bg=PANEL)
            rf.pack(fill="x")
            vals = [
                name,
                "✓ Found" if res.found else "✗ No path",
                str(res.steps)          if res.found else "—",
                str(res.nodes_explored),
                f"{res.elapsed_ms:.3f}",
                str(res.frontier_peak),
                str(len(res.path))      if res.found else "—",
            ]
            for i, (val, w) in enumerate(zip(vals, widths)):
                fg = color  if i == 0 else \
                     SUC    if (i==1 and res.found) else \
                     FAIL   if (i==1 and not res.found) else TEXT
                font = ("Helvetica", 10, "bold") if i <= 1 else ("Courier", 10)
                tk.Label(rf, text=val, font=font, bg=PANEL, fg=fg,
                         width=w, anchor="w", padx=6, pady=4).pack(side="left")
            tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        # Per-algorithm detailed path display
        tk.Label(win, text="Full Paths",
                 font=("Helvetica", 11, "bold"),
                 bg=BG, fg=TEXT, padx=16, pady=(8,2)).pack(fill="x")

        pf = tk.Frame(win, bg=PANEL,
                      highlightbackground=BORDER, highlightthickness=1)
        pf.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        txt = tk.Text(pf, font=("Courier", 9), bg="#F8F7F2",
                      fg=TEXT, relief="flat", wrap="word",
                      highlightthickness=0, padx=10, pady=8)
        sb  = ttk.Scrollbar(pf, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)

        txt.tag_configure("algo",  font=("Helvetica", 10, "bold"),    foreground=TEXT)
        txt.tag_configure("green", font=("Courier",   9),             foreground=SUC)
        txt.tag_configure("red",   font=("Courier",   9),             foreground=FAIL)
        txt.tag_configure("dim",   font=("Courier",   9),             foreground=MUTED)
        txt.tag_configure("sep",   font=("Courier",   9),             foreground=BORDER)

        for name, res in results.items():
            clr = ALGO_CLR[name]
            txt.tag_configure(f"clr_{name}",
                              font=("Helvetica",10,"bold"),
                              foreground=clr)
            txt.insert("end", f"[{name}] {ALGO_INFO[name]['full']}\n", f"clr_{name}")
            txt.insert("end",
                       f"  Steps          : {res.steps if res.found else 'N/A'}\n"
                       f"  Nodes explored : {res.nodes_explored}\n"
                       f"  Time           : {res.elapsed_ms:.3f} ms\n"
                       f"  Frontier peak  : {res.frontier_peak}\n",
                       "dim")
            if res.found:
                path_str = self._format_path(res.path)
                txt.insert("end", f"  Path           : {path_str}\n", "green")
            else:
                txt.insert("end", "  Path           : No path found.\n", "red")
            txt.insert("end", "─"*60+"\n", "sep")

        txt.configure(state="disabled")

        tk.Button(win, text="Close",
                  font=("Helvetica", 10), bg=TEXT, fg=PANEL,
                  relief="flat", bd=0, padx=16, pady=6,
                  cursor="hand2",
                  command=win.destroy).pack(pady=(0, 12))

    # ══════════════════════════════════════════════════════════════════════
    # RESULTS HELPERS
    # ══════════════════════════════════════════════════════════════════════

    def _reset_res(self):
        for v in self._rlbls.values():
            v.configure(text="—", fg=MUTED)
        self._set_path_txt("")
        self._badge("waiting", "#E6F1FB", "#0C447C")

    def _show_results(self, result: SearchResult):
        """Populate results panel — matches terminal format."""
        if result.found:
            self._rlbls["steps"].configure(
                text=str(result.steps), fg=SUC)
            self._rlbls["nodes"].configure(
                text=str(result.nodes_explored), fg=TEXT)
            self._rlbls["time"].configure(
                text=f"{result.elapsed_ms:.3f} ms", fg=TEXT)
            self._rlbls["peak"].configure(
                text=str(result.frontier_peak), fg=TEXT)
            self._rlbls["pnodes"].configure(
                text=f"({len(result.path)} nodes)", fg=TEXT)
            self._set_path_txt(self._format_path(result.path))
        else:
            self._rlbls["steps"].configure(text="N/A",  fg=FAIL)
            self._rlbls["nodes"].configure(
                text=str(result.nodes_explored), fg=TEXT)
            self._rlbls["time"].configure(
                text=f"{result.elapsed_ms:.3f} ms", fg=TEXT)
            self._rlbls["peak"].configure(
                text=str(result.frontier_peak), fg=TEXT)
            self._rlbls["pnodes"].configure(text="—", fg=MUTED)
            self._set_path_txt("No path found.")

    def _format_path(self, path) -> str:
        """Format path exactly like the terminal output."""
        nodes = [f"({r}, {c})" for r, c in path]
        SHOW  = 4
        if len(nodes) <= SHOW * 2:
            return " → ".join(nodes)
        head  = " → ".join(nodes[:SHOW])
        tail  = " → ".join(nodes[-3:])
        return f"{head} → ... → {tail}  ({len(nodes)} nodes)"

    def _set_path_txt(self, text):
        self._path_txt.configure(state="normal")
        self._path_txt.delete("1.0", "end")
        self._path_txt.insert("1.0", text)
        self._path_txt.configure(state="disabled")

    def _badge(self, text, bg, fg):
        self._r_badge.configure(text=text, bg=bg, fg=fg)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = MazeSolverApp()
    app.mainloop()
