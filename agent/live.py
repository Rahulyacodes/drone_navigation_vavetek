"""Optional in-place terminal playback of the planner's 3D waypoints."""

import math
import os
import shutil
import sys
import time
from itertools import pairwise

from navigation.models import Point

from .state import AgentState, MAX_ATTEMPTS


# Letters and numbers retain their meaning on terminals without colour.
COLORS = {".": 90, "#": 37, "1": 92, "2": 96, "3": 95, "x": 91, "S": 93, "G": 93}
# A Braille glyph packs two columns of four dots into a single terminal cell.
DOTS = ((1, 2, 4, 64), (8, 16, 32, 128))
FPS = 24
PLAYBACK_SECONDS = 2.6


def travelled_path(points: tuple[Point, ...], distance: float) -> tuple[Point, ...]:
    """Keep completed bends and interpolate only along the current segment."""
    if distance <= 0:
        return points[:1]
    for i, (a, b) in enumerate(pairwise(points), 1):
        length = math.dist(a, b)
        if distance == length:
            return points[:i + 1]
        if distance < length:
            tip = tuple(x + (y - x) * distance / length for x, y in zip(a, b))
            return (*points[:i], tip)
        distance -= length
    return points


def render_search(state: AgentState, width: int, height: int, *, color: bool = False,
                  distance: float | None = None) -> str:
    """Project normalized X, Y and Z onto a fixed oblique view of the scene."""
    scene = state.scene
    low, high = scene.bounds.min, scene.bounds.max
    grid = [[" "] * width for _ in range(height)]
    dots = [[0] * width for _ in range(height)]
    dx, dy = (2, 4) if color else (1, 1)

    def project(point: Point) -> tuple[int, int]:
        x, y, z = (min(1., max(0., (v - a) / (b - a))) if b > a else 0.
                   for v, a, b in zip(point, low, high))
        return (round((width * dx - 1) * (.35 + .65 * x - .35 * y)),
                round((height * dy - 1) * (.50 + .20 * x + .30 * y - .50 * z)))

    def cell(point: Point) -> tuple[int, int]:
        x, y = project(point)
        return y // dy, x // dx

    def mark(point: Point, char: str) -> None:
        row, col = cell(point)
        grid[row][col] = char
        dots[row][col] = 0

    def line(start: Point, end: Point, char: str) -> None:
        x, y = project(start)
        u, v = project(end)
        steps = max(abs(u - x), abs(v - y), 1)
        for i in range(steps + 1):
            px, py = round(x + (u - x) * i / steps), round(y + (v - y) * i / steps)
            row, col = py // dy, px // dx
            if grid[row][col] != char:
                grid[row][col], dots[row][col] = char, 0
            if color:
                dots[row][col] |= DOTS[px % dx][py % dy]

    def edges(a: Point, b: Point, char: str, dimensions: int) -> None:
        # Each corner connects to the next corner along each increasing axis.
        for mask in range(1 << dimensions):
            corner = tuple(b[i] if mask & (1 << i) else a[i] for i in range(3))
            for axis in range(dimensions):
                if not mask & (1 << axis):
                    end = list(corner)
                    end[axis] = b[axis]
                    line(corner, tuple(end), char)

    edges(low, high, ".", 2)
    line(low, (low[0], low[1], high[2]), ".")
    for axis, label in enumerate("XYZ"):
        point = tuple(high[i] if axis == i else low[i] for i in range(3))
        mark(point, label)
    for box in scene.obstacles:
        if all(a <= d and c <= b for a, b, c, d in zip(low, high, box.min, box.max)):
            edges(box.min, box.max, "#", 3)

    def paint(char: str, bits: int = 0) -> str:
        if color and char in COLORS:
            glyph = chr(0x2800 + bits) if bits else char
            return f"\033[{COLORS[char]}m{glyph}\033[0m"
        return char

    heading = "Planning  |  " + scene.preference
    if state.feasibility_checked:
        heading += "  |  Feasibility checked"
    tips = []
    playback = ""
    legend = [paint("S") + " start", paint("G") + " goal"]
    if scene.obstacles:
        legend.append(paint("#") + " obstacle")
    if state.proof:
        heading = "Infeasible  |  " + state.proof.code
    elif state.history:
        batch = state.history[-1]
        info = batch.summary()
        heading = (f"Attempt {state.attempts}/{MAX_ATTEMPTS}  |  {batch.strategy}"
                   f"  |  {info['valid']}/{info['candidates']} valid")
        if batch.reports and not info["valid"]:
            for a, b in pairwise(batch.reports[0].waypoints):
                line(a, b, "x")
            legend.append(paint("x") + " rejected example")
        if state.selected:
            legend.append("R" + paint("1") + " best so far")
            for rank in range(2, len(state.selected) + 1):
                legend.append("R" + paint(str(rank)))
            for rank in range(len(state.selected), 0, -1):
                route = state.selected[rank - 1]
                waypoints = route.waypoints
                if distance is not None and distance < route.length_m:
                    waypoints = travelled_path(waypoints, distance)
                    tips.append((waypoints[-1], str(rank)))
                for a, b in pairwise(waypoints):
                    line(a, b, str(rank))
                for point in waypoints[1:-1]:
                    mark(point, str(rank))
                if distance is not None and rank == 1:
                    x, y, z = waypoints[-1]
                    progress = min(distance, route.length_m)
                    playback = (f"Playback  R1  {progress:.2f}/{route.length_m:.2f} m"
                                f"   X {x:.2f}   Y {y:.2f}   Z {z:.2f}")
    mark(scene.start, "S")
    mark(scene.goal, "G")
    if cell(scene.start) == cell(scene.goal):
        mark(scene.start, "@")
        legend[:2] = ["@ start and goal overlap"]
    for point, rank in tips:
        if cell(point) not in (cell(scene.start), cell(scene.goal)):
            marker = f"\033[1;{COLORS[rank]}m●\033[0m" if color else "@"
            mark(point, marker)

    rows = ["".join(map(paint, row, bits)).rstrip() for row, bits in zip(grid, dots)]
    return "\n".join([heading, *rows, "  ".join(legend), playback[:width]]).rstrip()


class LiveSearch:
    """One request owns one drawing area below the normal console messages."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.size: os.terminal_size | None = None
        self.previous = ()

    def clear(self) -> None:
        """Make room for a console message without erasing earlier output."""
        try:
            if self.lines and self.size == shutil.get_terminal_size():
                sys.stderr.write(f"\033[{len(self.lines)}A\r\033[J")
                sys.stderr.flush()
        except (ValueError, OSError):
            pass
        self.lines = []

    def _draw(self, frame: str) -> None:
        # Always leave the cursor immediately below the drawing. Each update
        # is a single write to avoid flashing a blank diagram between frames.
        lines = frame.splitlines()
        count = len(self.lines)
        rewind = f"\033[{count}A\r" if count else ""
        body = "".join(
            "\r\n" if i < count and row == self.lines[i] else "\033[2K" + row + "\r\n"
            for i, row in enumerate(lines)
        )
        sys.stderr.write(rewind + body + ("\033[J" if count > len(lines) else ""))
        sys.stderr.flush()
        self.lines = lines

    def __call__(self, state: AgentState) -> None:
        try:
            if not sys.stderr.isatty():
                return
            size = shutil.get_terminal_size()
            if self.size != size:
                self.size, self.lines = size, []
            if size.columns < 72 or size.lines < 20:
                return
            width, height = min(size.columns - 2, 88), min(size.lines - 5, 24)
            if os.getenv("TERM") == "dumb":
                if state.done:
                    print(render_search(state, width, height), file=sys.stderr, flush=True)
                return
            color = "NO_COLOR" not in os.environ and (sys.stderr.encoding or "").lower() == "utf-8"
            if state.selected and state.selected != self.previous:
                self.previous = state.selected
                longest = max(route.length_m for route in state.selected)
                if longest > 0:
                    self._play(state, width, height, color, longest)
            if self.size == shutil.get_terminal_size():
                self._draw(render_search(state, width, height, color=color))
        except (ArithmeticError, ValueError, OSError):
            # Rendering must never turn an otherwise valid result into a failed plan.
            self.lines = []

    def _play(self, state: AgentState, width: int, height: int, color: bool, longest: float) -> None:
        duration = PLAYBACK_SECONDS if state.done else 0.8
        start = time.monotonic()
        try:
            sys.stderr.write("\033[?25l")
            for tick in range(math.ceil(FPS * duration)):
                if self.size != shutil.get_terminal_size():
                    return
                elapsed = time.monotonic() - start
                if elapsed >= duration:
                    break
                self._draw(render_search(state, width, height, color=color,
                                         distance=longest * elapsed / duration))
                delay = min((tick + 1) / FPS, duration) - (time.monotonic() - start)
                if delay > 0:
                    time.sleep(delay)
        finally:
            sys.stderr.write("\033[?25h")
            sys.stderr.flush()
