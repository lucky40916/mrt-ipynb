"""以 06 歷史步行路網與 07 距離門檻繪製步行範圍。"""

import ast
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import heapq
import json
import sqlite3
import struct

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as PolygonPath
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt


SPACING_M = 20
COLORS = ["#00000000", "#bd4135", "#daba74", "#217d95"]
INK = "#213447"
MUTED = "#516477"
YEARS = range(2014, 2020)


def load_network_helpers(notebook_dir):
    """載入 06 的指定函式和常數，沿用其算法且只讀取所需程式。"""
    path = notebook_dir / "06_歷史路網與交易距離計算.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    functions = {
        "read_only", "verify_crs", "geometry_xy", "load_network", "nearest_exit_paths",
        "validate_paths", "build_segment_index", "snap_to_road", "path_from_projection",
    }
    constants = {"MAX_SNAP_M", "GRID_SIZE_M", "OTHER_OPEN_STATIONS"}
    selected = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in functions:
                selected[node.name] = node
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in constants:
                    selected[target.id] = node
    expected = functions | constants
    if selected.keys() != expected:
        missing = "、".join(sorted(expected - selected.keys()))
        raise ValueError(f"06 缺少繪圖所需的路網函式或常數：{missing}")
    scope = {"np": np, "pd": pd, "sqlite3": sqlite3, "struct": struct, "closing": closing,
             "heapq": heapq, "defaultdict": defaultdict}
    code = ast.Module(body=list(selected.values()), type_ignores=[])
    exec(compile(code, str(path), "exec"), scope)
    return scope


def read_polygons(blob):
    """讀取七區圖層的 GeoPackage MultiPolygon 及內環。"""
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    cursor = 8 + envelope

    def header():
        nonlocal cursor
        order = "<" if blob[cursor] else ">"
        kind, count = struct.unpack_from(order + "II", blob, cursor + 1)
        cursor += 9
        return order, kind, count

    _, kind, count = header()
    assert kind == 6
    polygons = []
    for _ in range(count):
        order, kind, ring_count = header()
        assert kind == 3
        rings = []
        for _ in range(ring_count):
            size, = struct.unpack_from(order + "I", blob, cursor)
            cursor += 4
            ring = np.frombuffer(blob, dtype=order + "f8", count=2 * size, offset=cursor).reshape(-1, 2)
            cursor += ring.nbytes
            rings.append(ring)
        polygons.append(rings)
    return polygons

def within_districts(centers, areas):
    inside = np.zeros(len(centers), bool)
    for polygons in areas.values():
        for rings in polygons:
            outline = PolygonPath(rings[0])
            box = outline.get_extents()
            candidates = np.flatnonzero(
                (centers[:, 0] >= box.xmin) & (centers[:, 0] <= box.xmax)
                & (centers[:, 1] >= box.ymin) & (centers[:, 1] <= box.ymax)
            )
            matches = outline.contains_points(centers[candidates])
            for hole in rings[1:]:
                matches &= ~PolygonPath(hole).contains_points(centers[candidates])
            inside[candidates[matches]] = True
    return inside

def make_grid(segments, best, east, north, areas, distance_limits, snap_limit):
    """對各格中心尋找最近道路，再計入接入長度與路網距離。"""
    treat, control_min, control_max = distance_limits
    starts = segments[["x0", "y0"]].to_numpy()
    ends = segments[["x1", "y1"]].to_numpy()
    lo = np.minimum(starts, ends) - snap_limit
    hi = np.maximum(starts, ends) + snap_limit
    lo_x = np.searchsorted(east, lo[:, 0])
    hi_x = np.searchsorted(east, hi[:, 0], side="right")
    lo_y = np.searchsorted(north, lo[:, 1])
    hi_y = np.searchsorted(north, hi[:, 1], side="right")
    shapes = (len(north), len(east))
    best_gap2 = np.full(shapes, snap_limit ** 2 + 1.0)
    best_dist = np.full(shapes, np.inf)
    offsets = segments["offset"].to_numpy()
    segment_lengths = segments["segment_length"].to_numpy()
    lengths = segments["length"].to_numpy()
    from_u = np.array([best.get(node, (np.inf, -1))[0] for node in segments["u"]])
    from_v = np.array([best.get(node, (np.inf, -1))[0] for node in segments["v"]])

    for i in np.flatnonzero((lo_x < hi_x) & (lo_y < hi_y)):
        sy = slice(lo_y[i], hi_y[i])
        sx = slice(lo_x[i], hi_x[i])
        dx, dy = ends[i] - starts[i]
        x = east[sx][None, :] - starts[i, 0]
        y = north[sy][:, None] - starts[i, 1]
        fraction = np.clip((x * dx + y * dy) / (dx ** 2 + dy ** 2), 0, 1)
        gap2 = (x - fraction * dx) ** 2 + (y - fraction * dy) ** 2
        current_gaps = best_gap2[sy, sx]
        nearer = (gap2 <= snap_limit ** 2) & (gap2 < current_gaps)
        if not nearer.any():
            continue
        pos = offsets[i] + fraction[nearer] * segment_lengths[i]
        routes = np.minimum(pos + from_u[i], lengths[i] - pos + from_v[i])
        best_dist[sy, sx][nearer] = np.sqrt(gap2[nearer]) + routes
        current_gaps[nearer] = gap2[nearer]

    y_idx, x_idx = np.where(best_dist <= control_max)
    centers = np.column_stack((east[x_idx], north[y_idx]))
    inside = within_districts(centers, areas)
    ys, xs = y_idx[inside], x_idx[inside]
    distances = best_dist[ys, xs]
    classes = np.zeros(shapes, dtype=np.uint8)
    classes[ys, xs] = np.select([distances <= treat, distances <= control_min], [1, 2], default=3)
    return classes, best_dist

def validate_grid(year, segments, best, categories, distances, east, north, scope):
    """抽查格心距離，與 06 原始逐點吸附函式比對。"""
    rng = np.random.default_rng(year)
    index = scope["build_segment_index"](segments)
    checked = 0
    for code in (1, 2, 3):
        cells = np.argwhere(categories == code)
        if len(cells) == 0:
            continue
        picks = rng.choice(len(cells), size=min(70, len(cells)), replace=False)
        checked += len(picks)
        for row, col in cells[picks]:
            point = np.array([east[col], north[row]])
            i, fraction, gap = scope["snap_to_road"](point, index)
            segment = segments.iloc[i]
            position = segment.offset + fraction * segment.segment_length
            route, _ = scope["path_from_projection"](segment.u, segment.v, segment.length, position, best)
            assert abs(gap + route - distances[row, col]) < 0.001, (year, point, gap + route, distances[row, col])
    print(f"{year} 年底路網：{checked} 個格心距離與 06 一致。")

def extend_view_to_districts(areas, lower, upper):
    """為圖框外的行政區保留靠近研究走廊的區內空間。"""
    step = 400
    margin = 850
    for name, polygons in areas.items():
        outline = np.concatenate([rings[0] for rings in polygons])
        west, south = np.floor(outline.min(axis=0) / step) * step
        east, north = np.ceil(outline.max(axis=0) / step) * step
        x, y = np.meshgrid(np.arange(west, east + step, step), np.arange(south, north + step, step))
        centers = np.column_stack((x.ravel(), y.ravel()))
        inside = within_districts(centers, {name: polygons}).reshape(x.shape)
        interior = distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
        candidates = centers[interior.ravel() >= 2]
        if len(candidates) == 0:
            candidates = centers[inside.ravel()]
        assert len(candidates) > 0, name

        offset = np.maximum(lower + margin - candidates, candidates - (upper - margin)).clip(0)
        best = candidates[np.argmin(np.sum(offset ** 2, axis=1))]
        lower = np.minimum(lower, best - margin)
        upper = np.maximum(upper, best + margin)
    return lower, upper


def district_label_positions(areas, categories, extent, station_points):
    """每區在可見區界內選擇標註位置，優先避開已著色格網。"""
    stride = 8
    rows = np.arange(0, categories.shape[0], stride)
    cols = np.arange(0, categories.shape[1], stride)
    east = extent[0] + (cols + 0.5) * SPACING_M
    north = extent[2] + (rows + 0.5) * SPACING_M
    x, y = np.meshgrid(east, north)
    centers = np.column_stack((x.ravel(), y.ravel()))
    empty = categories[np.ix_(rows, cols)] == 0

    def interior_distance(mask):
        return distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]

    near_stations = np.zeros(x.shape, dtype=bool)
    for sx, sy in station_points.values():
        near_stations |= (np.hypot(x - sx, y - sy) < 1100)

    masks = {name: within_districts(centers, {name: polygons}).reshape(x.shape)
             for name, polygons in areas.items()}
    placed = []
    for name, inside in sorted(masks.items(), key=lambda item: item[1].sum()):
        if not inside.any():
            continue
        scores = interior_distance(inside) + np.minimum(interior_distance(inside & empty), 8)
        scores -= 25 * near_stations
        for label_x, label_y in placed:
            scores -= 10 * (np.hypot(x - label_x, y - label_y) < 1000)
        scores[~inside] = -np.inf
        row, col = np.unravel_index(scores.argmax(), x.shape)
        location = (east[col], north[row])
        placed.append(location)
        yield name, location


def base_map(ax, categories, areas, station_points, extent, roads=None, show_labels=False):
    station_coords = np.array(list(station_points.values()))
    ax.set_facecolor("#ffffff")
    boundaries = []
    for polygons in areas.values():
        for rings in polygons:
            boundaries.extend(rings)
            ax.fill(*rings[0].T, color="#f3f6f8", linewidth=0, zorder=0)
            for hole in rings[1:]:
                ax.fill(*hole.T, color="white", linewidth=0, zorder=0)
    if roads is not None:
        ax.add_collection(LineCollection(roads, color="#c5d0d8", linewidth=0.31, alpha=0.66, zorder=1))
    ax.imshow(categories, extent=extent, origin="lower", interpolation="nearest",
              cmap=ListedColormap(COLORS), vmin=-0.5, vmax=3.5, zorder=2)
    ax.add_collection(LineCollection(boundaries, color="#8797a5", linewidth=0.65, alpha=0.8, zorder=3))
    ax.scatter(*station_coords.T, s=23 if show_labels else 8, color=INK,
               edgecolors="white", linewidths=0.7 if show_labels else 0.35, zorder=5)
    if show_labels:
        offsets = {"A10": (4, 4), "A11": (4, 5), "A12": (4, 5), "A13": (4, -10),
                   "A14a": (-29, 2), "A15": (4, 5), "A16": (5, -12),
                   "A17": (5, 4), "A18": (-21, 5), "A19": (-24, -1),
                   "A20": (5, -3), "A21": (5, -3)}
        for code, coords in station_points.items():
            ax.annotate(code, coords, xytext=offsets[code], textcoords="offset points", fontsize=9,
                        color=INK, zorder=6, bbox={"facecolor": "white", "edgecolor": "none",
                                                   "alpha": 0.83, "pad": 0.35})
        for name, loc in district_label_positions(areas, categories, extent, station_points):
            ax.text(*loc, name, ha="center", va="center", fontsize=9,
                    color=MUTED, zorder=4, bbox={"facecolor": "white", "edgecolor": "none",
                                                "alpha": 0.87, "pad": 1})
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#becad4")

def scale_and_north(ax, extent, detailed):
    x0 = extent[0] + (extent[1] - extent[0]) * 0.06
    y0 = extent[2] + (extent[3] - extent[2]) * 0.066
    width = 2000
    ax.plot([x0, x0 + width], [y0, y0], color=INK, linewidth=1.5, solid_capstyle="butt", zorder=7)
    ax.text(x0 + width / 2, y0 + 230, "2 公里", fontsize=8 if detailed else 7,
            ha="center", va="bottom", zorder=7)
    if detailed:
        ax.annotate("北", xy=(0.945, 0.945), xytext=(0.945, 0.84), xycoords="axes fraction",
                    va="center", ha="center", fontsize=10, arrowprops={"arrowstyle": "-|>", "color": INK},
                    zorder=8)

def walk_range_figures(project_dir, raw_dir, processed_dir, stations, distance_limits):
    """取得依目前距離門檻產生的 2019 詳圖與逐年對照圖。"""
    scope = load_network_helpers(Path(__file__).resolve().parent)
    folder = "桃園七區步行路網_整理版"
    network_dir = next((parent / folder for parent in (project_dir, processed_dir, raw_dir)
                        if (parent / folder).is_dir()), None)
    if network_dir is None:
        raise FileNotFoundError("找不到桃園七區步行路網_整理版資料夾。")

    network_paths = {
        year: network_dir / f"Taoyuan_7districts_walk_{year}_Dijkstra_全站出口查核修正版.gpkg"
        for year in YEARS
    }
    with closing(scope["read_only"](network_paths[2019])) as connection:
        scope["verify_crs"](connection, ["study_area", "stations", "edges"])
        areas = {name: read_polygons(blob) for name, blob in
                 connection.execute("SELECT area_name, geom FROM study_area")}
        station_points = {code: scope["geometry_xy"](blob)[0] for code, blob in
                          connection.execute("SELECT station_code, geom FROM stations") if code in stations}
    assert len(areas) == 7 and set(station_points) == set(stations)

    treat, control_min, control_max = distance_limits
    station_coords = np.array(list(station_points.values()))
    district_coords = np.concatenate([rings[0] for polygons in areas.values() for rings in polygons])
    margin = control_max + 1000
    lower = np.maximum(station_coords.min(axis=0) - margin, district_coords.min(axis=0) - 500)
    upper = np.minimum(station_coords.max(axis=0) + margin, district_coords.max(axis=0) + 500)
    lower, upper = extend_view_to_districts(areas, lower, upper)
    lower_xy = np.floor(lower / SPACING_M) * SPACING_M
    upper_xy = np.ceil(upper / SPACING_M) * SPACING_M
    east = np.arange(lower_xy[0] + SPACING_M / 2, upper_xy[0], SPACING_M)
    north = np.arange(lower_xy[1] + SPACING_M / 2, upper_xy[1], SPACING_M)
    extent = (lower_xy[0], upper_xy[0], lower_xy[1], upper_xy[1])

    annual_maps = {}
    roads_2019 = None
    for year, path in network_paths.items():
        with closing(scope["read_only"](path)) as connection:
            scope["verify_crs"](connection, ["nodes", "edge_ends", "edges", "station_access"])
            date, = connection.execute("SELECT value FROM method WHERE item='source_date'").fetchone()
            assert date.startswith(f"{year}-12-31"), date
        _, graph, segments, exits, stored = scope["load_network"](path)
        best, _ = scope["nearest_exit_paths"](graph, exits, stations)
        other, _ = scope["nearest_exit_paths"](graph, exits, scope["OTHER_OPEN_STATIONS"])
        scope["validate_paths"](stored, best, other)
        categories, distances = make_grid(segments, best, east, north, areas, distance_limits,
                                           scope["MAX_SNAP_M"])
        validate_grid(year, segments, best, categories, distances, east, north, scope)
        annual_maps[year] = categories
        if year == 2019:
            roads_2019 = segments[["x0", "y0", "x1", "y1"]].to_numpy().reshape(-1, 2, 2)

    legend = [
        Patch(facecolor=COLORS[1], label=f"處理組　≤ {treat:,} 公尺"),
        Patch(facecolor=COLORS[3], label=f"對照組　> {control_min:,} 且 ≤ {control_max:,} 公尺"),
    ]
    if treat < control_min:
        legend.append(Patch(facecolor=COLORS[2], label=f"間隔區　> {treat:,} 且 ≤ {control_min:,} 公尺"))
    legend.append(Line2D([0], [0], color=INK, marker="o", linewidth=0, markersize=6, label="研究站 A10–A21"))

    fig, ax = plt.subplots(figsize=(7.4, 8.5))
    fig.subplots_adjust(left=0.05, right=0.95, top=0.91, bottom=0.11)
    base_map(ax, annual_maps[2019], areas, station_points, extent, roads_2019, show_labels=True)
    scale_and_north(ax, extent, True)
    ax.set_title("2019 年底步行分組", loc="left", fontsize=14, pad=9)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.02),
               ncol=2, frameon=False, fontsize=9, columnspacing=1.5)
    yield fig, "07_2019年底路網_處理組與對照組範圍.png"

    fig, axes = plt.subplots(2, 3, figsize=(12, 9.1))
    fig.subplots_adjust(left=0.045, right=0.955, top=0.90, bottom=0.10, wspace=0.04, hspace=0.17)
    for year, ax in zip(YEARS, axes.flat):
        base_map(ax, annual_maps[year], areas, station_points, extent)
        ax.set_title(str(year), loc="left", fontsize=11, pad=5)
    scale_and_north(axes[-1, 0], extent, False)
    fig.suptitle("逐年步行分組", fontsize=14, y=0.97)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.02),
               ncol=len(legend), frameon=False, fontsize=9, columnspacing=1.5)
    yield fig, "07_2014至2019逐年路網_處理組與對照組範圍.png"
