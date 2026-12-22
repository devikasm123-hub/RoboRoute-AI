from collections import deque
import heapq
import random
import time
import tkinter as tk
from tkinter import ttk, messagebox

# Matplotlib is used for the comparison graph.
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ==========================================================
#                    ROBO ROUTE
#        WAREHOUSE PATHFINDING GAME / APP
# ==========================================================

ROWS = 10
COLS = 14
CELL = 48

# 0 = open, 1 = obstacle
DEFAULT_GRID = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    [0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0],
    [0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
]

START = (0, 0)
GOAL = (9, 13)

DIRECTIONS = [
    (-1, 0),  # up
    (1, 0),   # down
    (0, -1), # left
    (0, 1),  # right
]


# ==========================================================
#                    SEARCH ALGORITHMS
# ==========================================================

def is_valid(grid, pos):
    r, c = pos
    return (
        0 <= r < ROWS
        and 0 <= c < COLS
        and grid[r][c] == 0
    )


def neighbors(grid, pos):
    r, c = pos
    for dr, dc in DIRECTIONS:
        nxt = (r + dr, c + dc)
        if is_valid(grid, nxt):
            yield nxt


def build_path(parent, start, goal):
    if goal not in parent:
        return []

    path = []
    current = goal

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()
    return path


def bfs(grid, start, goal):
    queue = deque([start])
    visited = {start}
    parent = {start: None}
    explored = 0

    while queue:
        current = queue.popleft()
        explored += 1

        if current == goal:
            break

        for nxt in neighbors(grid, current):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = current
                queue.append(nxt)

    return build_path(parent, start, goal), explored


def dfs(grid, start, goal):
    stack = [start]
    visited = {start}
    parent = {start: None}
    explored = 0

    while stack:
        current = stack.pop()
        explored += 1

        if current == goal:
            break

        # Reverse order makes the visual route more consistent.
        next_cells = list(neighbors(grid, current))
        for nxt in reversed(next_cells):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = current
                stack.append(nxt)

    return build_path(parent, start, goal), explored


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def best_first_search(grid, start, goal):
    heap = [(heuristic(start, goal), start)]
    visited = {start}
    parent = {start: None}
    explored = 0

    while heap:
        _, current = heapq.heappop(heap)
        explored += 1

        if current == goal:
            break

        for nxt in neighbors(grid, current):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = current
                heapq.heappush(heap, (heuristic(nxt, goal), nxt))

    return build_path(parent, start, goal), explored


def a_star(grid, start, goal):
    # heap item = (f = g+h, g, position)
    heap = [(heuristic(start, goal), 0, start)]
    parent = {start: None}
    g_score = {start: 0}
    closed = set()
    explored = 0

    while heap:
        _, current_g, current = heapq.heappop(heap)

        if current in closed:
            continue

        closed.add(current)
        explored += 1

        if current == goal:
            break

        for nxt in neighbors(grid, current):
            new_g = current_g + 1

            if new_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = new_g
                parent[nxt] = current
                f = new_g + heuristic(nxt, goal)
                heapq.heappush(heap, (f, new_g, nxt))

    return build_path(parent, start, goal), explored


# ==========================================================
#                    Q-LEARNING
# ==========================================================

def q_learning(grid, start, goal, episodes=600):
    q = {}

    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c] == 0:
                q[(r, c)] = [0.0, 0.0, 0.0, 0.0]

    alpha = 0.8
    gamma = 0.9
    epsilon = 0.25
    rewards_history = []

    for _ in range(episodes):
        current = start
        total_reward = 0

        for _ in range(200):
            if random.random() < epsilon:
                action = random.randrange(4)
            else:
                values = q[current]
                best = max(values)
                candidates = [i for i, v in enumerate(values) if v == best]
                action = random.choice(candidates)

            dr, dc = DIRECTIONS[action]
            nxt = (current[0] + dr, current[1] + dc)

            if not is_valid(grid, nxt):
                reward = -10
                nxt = current
            elif nxt == goal:
                reward = 100
            else:
                reward = -1

            total_reward += reward

            old = q[current][action]
            future = max(q[nxt])
            q[current][action] = old + alpha * (
                reward + gamma * future - old
            )

            current = nxt

            if current == goal:
                break

        rewards_history.append(total_reward)

    # Follow learned policy.
    current = start
    path = [current]
    visited = {current}
    explored = 0

    for _ in range(200):
        explored += 1

        if current == goal:
            break

        values = q[current]
        best = max(values)
        candidates = [i for i, v in enumerate(values) if v == best]

        # Prefer actions that move closer when Q values tie.
        candidates.sort(
            key=lambda i: heuristic(
                (current[0] + DIRECTIONS[i][0],
                 current[1] + DIRECTIONS[i][1]),
                goal
            )
        )

        moved = False
        for action in candidates:
            dr, dc = DIRECTIONS[action]
            nxt = (current[0] + dr, current[1] + dc)

            if is_valid(grid, nxt) and nxt not in visited:
                path.append(nxt)
                visited.add(nxt)
                current = nxt
                moved = True
                break

        if not moved:
            break

    return path, explored, rewards_history


# ==========================================================
#                    APP
# ==========================================================

class RoboRouteApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RoboRoute - AI Warehouse Pathfinding")
        self.root.geometry("1250x800")
        self.root.minsize(1050, 700)

        self.grid = [row[:] for row in DEFAULT_GRID]
        self.algorithm = tk.StringVar(value="A* Search")
        self.status = tk.StringVar(value="Ready. Choose an algorithm and press RUN.")
        self.path_var = tk.StringVar(value="-")
        self.nodes_var = tk.StringVar(value="-")
        self.time_var = tk.StringVar(value="-")
        self.score_var = tk.StringVar(value="-")

        self.current_path = []
        self.animation_index = 0
        self.animation_job = None
        self.last_results = []

        self.build_ui()
        self.draw_grid()

    # ------------------------------------------------------
    # UI
    # ------------------------------------------------------

    def build_ui(self):
        self.root.configure(bg="#101827")

        title = tk.Label(
            self.root,
            text="🤖  ROBO ROUTE",
            font=("Helvetica", 25, "bold"),
            bg="#101827",
            fg="#ffffff"
        )
        title.pack(pady=(18, 2))

        subtitle = tk.Label(
            self.root,
            text="AI WAREHOUSE PATHFINDING GAME",
            font=("Helvetica", 11, "bold"),
            bg="#101827",
            fg="#8ecae6"
        )
        subtitle.pack(pady=(0, 12))

        main = tk.Frame(self.root, bg="#101827")
        main.pack(fill="both", expand=True, padx=18, pady=5)

        left = tk.Frame(main, bg="#172235", bd=0)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        right = tk.Frame(main, bg="#172235", width=300)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self.canvas = tk.Canvas(
            left,
            width=COLS * CELL,
            height=ROWS * CELL,
            bg="#0b1220",
            highlightthickness=0
        )
        self.canvas.pack(expand=True, pady=15)
        self.canvas.bind("<Button-1>", self.on_grid_click)

        info = tk.Frame(left, bg="#172235")
        info.pack(fill="x", padx=15, pady=(0, 12))

        for text, variable in [
            ("PATH", self.path_var),
            ("NODES", self.nodes_var),
            ("TIME", self.time_var),
            ("SCORE", self.score_var),
        ]:
            box = tk.Frame(info, bg="#22314a", padx=10, pady=8)
            box.pack(side="left", fill="x", expand=True, padx=4)

            tk.Label(
                box,
                text=text,
                font=("Helvetica", 9, "bold"),
                bg="#22314a",
                fg="#8ecae6"
            ).pack()

            tk.Label(
                box,
                textvariable=variable,
                font=("Helvetica", 13, "bold"),
                bg="#22314a",
                fg="white"
            ).pack()

        # Right panel
        tk.Label(
            right,
            text="GAME CONTROLS",
            font=("Helvetica", 14, "bold"),
            bg="#172235",
            fg="white"
        ).pack(pady=(20, 12))

        tk.Label(
            right,
            text="Select AI Algorithm",
            font=("Helvetica", 10, "bold"),
            bg="#172235",
            fg="#b9c7d8"
        ).pack(anchor="w", padx=20)

        self.combo = ttk.Combobox(
            right,
            textvariable=self.algorithm,
            values=[
                "BFS",
                "DFS",
                "Best-First Search",
                "A* Search",
                "Q-Learning"
            ],
            state="readonly",
            font=("Helvetica", 11)
        )
        self.combo.pack(fill="x", padx=20, pady=(5, 12))

        self.make_button(
            right,
            "▶  RUN ROBOT",
            self.run_selected,
            "#1f8f5f"
        )

        self.make_button(
            right,
            "📊  COMPARE ALL",
            self.compare_all,
            "#2867b2"
        )

        self.make_button(
            right,
            "🔄  RESET",
            self.reset,
            "#8a4b2a"
        )

        self.make_button(
            right,
            "🎲  RANDOM WAREHOUSE",
            self.randomize,
            "#5d4c9b"
        )

        tk.Label(
            right,
            text="HOW TO PLAY",
            font=("Helvetica", 12, "bold"),
            bg="#172235",
            fg="white"
        ).pack(anchor="w", padx=20, pady=(22, 8))

        instructions = (
            "• 🟢 Start = robot position\n"
            "• 🔴 Goal = delivery point\n"
            "• ⬛ Click empty cells to add/remove walls\n"
            "• Choose an AI algorithm\n"
            "• Press RUN ROBOT\n"
            "• Watch the robot find the route!"
        )

        tk.Label(
            right,
            text=instructions,
            justify="left",
            font=("Helvetica", 9),
            bg="#172235",
            fg="#cbd5e1"
        ).pack(anchor="w", padx=20)

        self.status_label = tk.Label(
            right,
            textvariable=self.status,
            wraplength=250,
            justify="left",
            font=("Helvetica", 10, "bold"),
            bg="#172235",
            fg="#8ecae6"
        )
        self.status_label.pack(anchor="w", padx=20, pady=(25, 10))

        legend = tk.Frame(right, bg="#172235")
        legend.pack(anchor="w", padx=20, pady=10)

        for symbol, text in [
            ("🟢", "Start"),
            ("🔴", "Goal"),
            ("⬛", "Obstacle"),
            ("🟦", "AI Path"),
        ]:
            tk.Label(
                legend,
                text=f"{symbol}  {text}",
                bg="#172235",
                fg="white",
                font=("Helvetica", 9)
            ).pack(anchor="w")

    def make_button(self, parent, text, command, bg):
        button = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Helvetica", 10, "bold"),
            bg=bg,
            fg="white",
            activebackground=bg,
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            pady=9
        )
        button.pack(fill="x", padx=20, pady=5)

    # ------------------------------------------------------
    # GRID
    # ------------------------------------------------------

    def draw_grid(self, robot=None, path=None, explored=None):
        self.canvas.delete("all")

        path_set = set(path or [])
        explored_set = set(explored or [])

        for r in range(ROWS):
            for c in range(COLS):
                x1 = c * CELL
                y1 = r * CELL
                x2 = x1 + CELL
                y2 = y1 + CELL
                pos = (r, c)

                if self.grid[r][c] == 1:
                    fill = "#263244"
                else:
                    fill = "#e8eef7"

                if pos in explored_set and pos not in path_set:
                    fill = "#d7e9ff"

                if pos in path_set:
                    fill = "#4da3d9"

                self.canvas.create_rectangle(
                    x1 + 2,
                    y1 + 2,
                    x2 - 2,
                    y2 - 2,
                    fill=fill,
                    outline="#9aa8b8",
                    width=1
                )

                if pos == START:
                    self.canvas.create_text(
                        x1 + CELL / 2,
                        y1 + CELL / 2,
                        text="🤖",
                        font=("Helvetica", 22)
                    )

                elif pos == GOAL:
                    self.canvas.create_text(
                        x1 + CELL / 2,
                        y1 + CELL / 2,
                        text="🎯",
                        font=("Helvetica", 21)
                    )

        if robot is not None:
            r, c = robot
            x = c * CELL + CELL / 2
            y = r * CELL + CELL / 2
            self.canvas.create_text(
                x,
                y,
                text="🤖",
                font=("Helvetica", 23)
            )

    def on_grid_click(self, event):
        # Don't allow changing start/goal.
        r = event.y // CELL
        c = event.x // CELL

        if not (0 <= r < ROWS and 0 <= c < COLS):
            return

        if (r, c) in (START, GOAL):
            return

        self.grid[r][c] = 0 if self.grid[r][c] == 1 else 1
        self.current_path = []
        self.draw_grid()
        self.status.set("Warehouse edited. Ready to run an algorithm.")

    # ------------------------------------------------------
    # RUN
    # ------------------------------------------------------

    def run_selected(self):
        self.stop_animation()

        name = self.algorithm.get()
        self.status.set(f"Running {name}...")
        self.root.update_idletasks()

        start_time = time.perf_counter()

        if name == "BFS":
            path, nodes = bfs(self.grid, START, GOAL)
            rewards = None
        elif name == "DFS":
            path, nodes = dfs(self.grid, START, GOAL)
            rewards = None
        elif name == "Best-First Search":
            path, nodes = best_first_search(self.grid, START, GOAL)
            rewards = None
        elif name == "A* Search":
            path, nodes = a_star(self.grid, START, GOAL)
            rewards = None
        else:
            path, nodes, rewards = q_learning(
                self.grid, START, GOAL
            )

        elapsed = time.perf_counter() - start_time

        if not path or path[-1] != GOAL:
            self.path_var.set("No path")
            self.nodes_var.set(str(nodes))
            self.time_var.set(f"{elapsed:.6f}s")
            self.score_var.set("0")
            self.status.set(
                f"{name}: No path found. Try removing some walls."
            )
            self.draw_grid()
            return

        path_length = len(path) - 1
        score = max(
            0,
            int(1000 / (path_length + 1))
            + max(0, 100 - nodes)
        )

        self.path_var.set(str(path_length))
        self.nodes_var.set(str(nodes))
        self.time_var.set(f"{elapsed:.6f}s")
        self.score_var.set(str(score))

        self.current_path = path

        if name == "Q-Learning":
            self.status.set(
                "Q-Learning trained the robot. Watch the learned path!"
            )
        else:
            self.status.set(
                f"{name} found a path. Robot is moving..."
            )

        self.animate_path(path)

    def animate_path(self, path):
        self.animation_index = 0

        def step():
            if self.animation_index >= len(path):
                self.status.set(
                    f"🎉 Goal reached using {self.algorithm.get()}!"
                )
                self.draw_grid(path=path)
                return

            robot = path[self.animation_index]
            self.draw_grid(
                robot=robot,
                path=path[:self.animation_index + 1]
            )

            self.animation_index += 1
            self.animation_job = self.root.after(100, step)

        step()

    def stop_animation(self):
        if self.animation_job is not None:
            try:
                self.root.after_cancel(self.animation_job)
            except Exception:
                pass
            self.animation_job = None

    # ------------------------------------------------------
    # RANDOM WAREHOUSE
    # ------------------------------------------------------

    def randomize(self):
        self.stop_animation()

        # Keep generating until a simple BFS route exists.
        for _ in range(100):
            new_grid = [
                [
                    1 if random.random() < 0.22 else 0
                    for _ in range(COLS)
                ]
                for _ in range(ROWS)
            ]

            new_grid[START[0]][START[1]] = 0
            new_grid[GOAL[0]][GOAL[1]] = 0

            path, _ = bfs(new_grid, START, GOAL)

            if path:
                self.grid = new_grid
                break

        self.current_path = []
        self.path_var.set("-")
        self.nodes_var.set("-")
        self.time_var.set("-")
        self.score_var.set("-")
        self.status.set(
            "New warehouse generated. Choose an algorithm!"
        )
        self.draw_grid()

    # ------------------------------------------------------
    # RESET
    # ------------------------------------------------------

    def reset(self):
        self.stop_animation()
        self.grid = [row[:] for row in DEFAULT_GRID]
        self.current_path = []

        self.path_var.set("-")
        self.nodes_var.set("-")
        self.time_var.set("-")
        self.score_var.set("-")
        self.status.set(
            "Warehouse reset. Ready to run."
        )

        self.draw_grid()

    # ------------------------------------------------------
    # COMPARE
    # ------------------------------------------------------

    def compare_all(self):
        self.stop_animation()
        self.status.set("Running all five AI algorithms...")
        self.root.update_idletasks()

        results = []

        for name in [
            "BFS",
            "DFS",
            "Best-First Search",
            "A* Search",
            "Q-Learning"
        ]:
            start_time = time.perf_counter()

            if name == "BFS":
                path, nodes = bfs(self.grid, START, GOAL)
                rewards = None
            elif name == "DFS":
                path, nodes = dfs(self.grid, START, GOAL)
                rewards = None
            elif name == "Best-First Search":
                path, nodes = best_first_search(
                    self.grid, START, GOAL
                )
                rewards = None
            elif name == "A* Search":
                path, nodes = a_star(
                    self.grid, START, GOAL
                )
                rewards = None
            else:
                path, nodes, rewards = q_learning(
                    self.grid, START, GOAL
                )

            elapsed = time.perf_counter() - start_time

            if path and path[-1] == GOAL:
                results.append({
                    "algorithm": name,
                    "path": path,
                    "path_length": len(path) - 1,
                    "nodes": nodes,
                    "time": elapsed,
                    "rewards": rewards
                })

        self.last_results = results

        if not results:
            self.status.set(
                "No algorithm found a path. Change the obstacles."
            )
            messagebox.showwarning(
                "No Path",
                "No algorithm could reach the goal."
            )
            return

        self.show_comparison_window(results)

    def show_comparison_window(self, results):
        window = tk.Toplevel(self.root)
        window.title("RoboRoute - AI Comparison")
        window.geometry("1050x700")
        window.configure(bg="#101827")

        tk.Label(
            window,
            text="📊 AI ALGORITHM COMPARISON",
            font=("Helvetica", 20, "bold"),
            bg="#101827",
            fg="white"
        ).pack(pady=15)

        table = tk.Frame(window, bg="#172235")
        table.pack(fill="x", padx=20, pady=5)

        headers = [
            "Algorithm",
            "Path Length",
            "Nodes Explored",
            "Time (sec)"
        ]

        for col, header in enumerate(headers):
            tk.Label(
                table,
                text=header,
                font=("Helvetica", 10, "bold"),
                bg="#22314a",
                fg="#8ecae6",
                padx=12,
                pady=10
            ).grid(row=0, column=col, sticky="nsew")

        for row, result in enumerate(results, start=1):
            values = [
                result["algorithm"],
                result["path_length"],
                result["nodes"],
                f"{result['time']:.6f}"
            ]

            for col, value in enumerate(values):
                tk.Label(
                    table,
                    text=value,
                    font=("Helvetica", 10),
                    bg="#172235",
                    fg="white",
                    padx=12,
                    pady=8
                ).grid(row=row, column=col, sticky="nsew")

        for col in range(4):
            table.grid_columnconfigure(col, weight=1)

        # Graph
        figure = Figure(figsize=(9, 4.2), dpi=100)
        ax = figure.add_subplot(111)

        names = [r["algorithm"] for r in results]
        path_lengths = [r["path_length"] for r in results]

        ax.bar(names, path_lengths)
        ax.set_title("Path Length Comparison")
        ax.set_ylabel("Path Length")
        ax.tick_params(axis="x", rotation=20)
        figure.tight_layout()

        canvas = FigureCanvasTkAgg(
            figure,
            master=window
        )
        canvas.draw()
        canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        tk.Button(
            window,
            text="Close",
            command=window.destroy,
            bg="#8a4b2a",
            fg="white",
            relief="flat",
            font=("Helvetica", 10, "bold"),
            padx=20,
            pady=8
        ).pack(pady=(0, 15))


# ==========================================================
# START APP
# ==========================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = RoboRouteApp(root)
    root.mainloop()
