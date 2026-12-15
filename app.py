import streamlit as st
import networkx as nx
import math
import random
from collections import Counter
from ortools.sat.python import cp_model

# ==========================================
# 1. UI CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Reflexive Vertex Labeling",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .block-container {
            padding-top: 1.5rem !important; padding-bottom: 0rem !important;
            padding-left: 1rem !important; padding-right: 1rem !important;
            max-width: 100% !important;
        }
        footer { display: none !important; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. ALGORITHMS & GENERATORS
# ==========================================
def get_theoretical_rvs(edges, num_vertices):
    """
    Computes the Theorem 1 lower bound for Reflexive Vertex Strength rvs(G):
        rvs(G) >= max_{delta <= i <= Delta} { ceil((sum_{d=delta}^i v_d + delta - 1) / (i + 1)) + beta_i }
    where beta_i = 1 iff ((sum_{d=delta}^i v_d + delta - 1) / (i + 1)) == 1 (mod 2), else 0.

    Self-loops (u == v) contribute 2 to vertex degree, matching standard graph incidence
    and the weight convention wt(v) = L(v) + sum_{e ni v} L(e) where a self-loop contributes 2*L(e).
    """
    if num_vertices <= 0:
        return 0

    degrees = [0] * num_vertices
    for u, v in edges:
        degrees[u] += 1
        degrees[v] += 1

    delta = min(degrees)
    max_deg = max(degrees)
    deg_counts = Counter(degrees)

    lower_bound = 0
    cum_vertices = 0
    for i in range(delta, max_deg + 1):
        cum_vertices += deg_counts.get(i, 0)
        numerator = cum_vertices + delta - 1
        denominator = i + 1  # Strictly >= 1 even when delta == 0 (isolated vertices)

        ceil_val = (numerator + denominator - 1) // denominator
        is_exact_odd = (numerator % denominator == 0) and ((numerator // denominator) % 2 == 1)
        beta_i = 1 if is_exact_odd else 0

        lower_bound = max(lower_bound, ceil_val + beta_i)

    return lower_bound


@st.cache_data(show_spinner=False)
def construct_and_evaluate_labeling(edges_tuple, num_vertices):
    """
    Exact CP-SAT solver for Vertex Irregular Reflexive Labeling:
    Minimizes rvs(G) = max(max_{v in V} L(v), max_{e in E} L(e))
    subject to:
      - L(v) in {0, 2, 4, ...}
      - L(e) in {1, 2, 3, ...}
      - wt(v) = L(v) + sum_{e ni v} L(e) are pairwise distinct for all v in V.
        (On non-tree inputs with self-loops e=(v,v), L(e) contributes twice to wt(v)).
    """
    if num_vertices <= 0:
        return 0, {}, {}, {}

    edges = list(edges_tuple)
    num_edges = len(edges)

    # Edgeless graphs (e.g., n = 1 or isolated vertices): L(v) = 2v achieves optimal rvs = 2(n - 1)
    if num_edges == 0:
        vertex_labels = {v: 2 * v for v in range(num_vertices)}
        vertex_weights = dict(vertex_labels)
        return 2 * (num_vertices - 1), vertex_labels, {}, vertex_weights

    theo_lb = get_theoretical_rvs(edges, num_vertices)
    # 2*n*(n-1) is a guaranteed feasible upper bound for any simple graph on n vertices;
    # keep generous headroom above theo_lb for trees where rvs(T) > theo_lb.
    simple_guaranteed_ub = (
        2 * num_vertices * max(1, num_vertices - 1)
        if num_vertices <= 100
        else theo_lb + 2 * num_vertices + 10
    )
    MAX_BOUND = max(theo_lb + max(10, 2 * num_vertices), simple_guaranteed_ub)
    max_v_half = MAX_BOUND // 2

    model = cp_model.CpModel()

    # Vertex half-labels V_half[v] and even vertex labels L(v) = 2 * V_half[v]
    V_half = [model.NewIntVar(0, max_v_half, f'V_half_{v}') for v in range(num_vertices)]
    V_labels = [model.NewIntVar(0, 2 * max_v_half, f'V_{v}') for v in range(num_vertices)]
    for v in range(num_vertices):
        model.Add(V_labels[v] == 2 * V_half[v])

    # Positive integer edge labels L(e) in [1, MAX_BOUND]
    E_labels = [model.NewIntVar(1, MAX_BOUND, f'E_{i}') for i in range(num_edges)]

    # Build vertex weights wt(v) = L(v) + sum_{e ni v} L(e)
    incident_edges = [[] for _ in range(num_vertices)]
    for i, (u, v) in enumerate(edges):
        incident_edges[u].append(E_labels[i])
        incident_edges[v].append(E_labels[i])

    max_deg = max((len(inc) for inc in incident_edges), default=0)
    max_wt_ub = (2 * max_v_half) + max_deg * MAX_BOUND
    W_vars = [model.NewIntVar(0, max_wt_ub, f'W_{v}') for v in range(num_vertices)]
    for v in range(num_vertices):
        if incident_edges[v]:
            model.Add(W_vars[v] == V_labels[v] + sum(incident_edges[v]))
        else:
            model.Add(W_vars[v] == V_labels[v])

    # Vertex irregularity constraint: all vertex weights must be pairwise distinct
    model.AddAllDifferent(W_vars)

    # Objective: minimize max(max_v L(v), max_e L(e))
    max_v_label = model.NewIntVar(0, 2 * max_v_half, 'max_v_label')
    max_e_label = model.NewIntVar(1, MAX_BOUND, 'max_e_label')
    model.AddMaxEquality(max_v_label, V_labels)
    model.AddMaxEquality(max_e_label, E_labels)

    rvs_var = model.NewIntVar(1, MAX_BOUND, 'rvs_var')
    model.AddMaxEquality(rvs_var, [max_v_label, max_e_label])
    model.Minimize(rvs_var)

    solver = cp_model.CpSolver()
    solver.parameters.log_search_progress = False
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        vertex_labels = {v: solver.Value(V_labels[v]) for v in range(num_vertices)}
        vertex_weights = {v: solver.Value(W_vars[v]) for v in range(num_vertices)}
        edge_labels = {}
        for i, (u, v) in enumerate(edges):
            val = solver.Value(E_labels[i])
            edge_labels[(u, v)] = val
            edge_labels[(v, u)] = val

        evaluated_rvs = solver.Value(rvs_var)
        return evaluated_rvs, vertex_labels, edge_labels, vertex_weights

    return -1, {}, {}, {}


def generate_random_tree_string(n):
    if n <= 1:
        return ""
    edges = []
    for i in range(1, n):
        parent = random.randint(0, i - 1)
        edges.append((parent, i))

    labels = list(range(n))
    random.shuffle(labels)
    shuffled_edges = [(labels[u], labels[v]) for u, v in edges]

    return "\n".join([f"{u}-{v}" for u, v in shuffled_edges])


# ==========================================
# 3. VISUALIZATION HELPERS
# ==========================================
def check_vertex_weights_uniqueness(num_vertices, edges, vertex_labels, edge_labels):
    """
    Independently verifies that all vertex weights wt(v) = L(v) + sum_{e ni v} L(e)
    are pairwise distinct across all vertices in V(G).
    """
    seen_weights = {}
    duplicates = []

    computed_wt = {v: vertex_labels.get(v, 0) for v in range(num_vertices)}
    for u, v in edges:
        lbl_e = edge_labels.get((u, v), edge_labels.get((v, u), 0))
        computed_wt[u] += lbl_e
        computed_wt[v] += lbl_e

    for v in range(num_vertices):
        wt = computed_wt[v]
        if wt in seen_weights:
            prev_v = seen_weights[wt]
            duplicates.append({"weight": wt, "v1": prev_v, "v2": v})
        else:
            seen_weights[wt] = v

    if duplicates:
        error_msg = "⚠️ **Labeling Error: Duplicate Vertex Weights Found!**\n"
        for dup in duplicates:
            error_msg += f"- Found identical wt(v) = **{dup['weight']}** at vertex ({dup['v1']}) and vertex ({dup['v2']})\n"
        return False, error_msg
    return True, ""


@st.cache_data(show_spinner=False)
def compute_dynamic_svg_positions(edges_tuple, num_vertices, r_vertex=18.0):
    G = nx.Graph()
    G.add_nodes_from(range(num_vertices))
    G.add_edges_from(edges_tuple)

    if num_vertices == 0:
        return {}, 0, 0, {}, (0, 0, 1600, 450)
    if num_vertices == 1:
        pad = r_vertex * 4
        return {0: (0.0, 0.0)}, 0.0, 0.0, {0: 'center'}, (-pad, -pad, pad * 2, pad * 2)

    # 1. Compute base topology layout (Kamada-Kawai for small/medium, Spring for large n)
    if num_vertices <= 150:
        raw_pos = nx.kamada_kawai_layout(G)
    else:
        raw_pos = nx.spring_layout(G, k=1.0 / math.sqrt(num_vertices), iterations=100, seed=42)

    nodes = list(raw_pos.keys())
    coords = {u: [float(raw_pos[u][0]), float(raw_pos[u][1])] for u in nodes}

    # 2. Scale world space by nearest-neighbor distance rather than a fixed pixel box
    nn_dists = []
    for i, u in enumerate(nodes):
        ux, uy = coords[u]
        min_d = float('inf')
        for j, v in enumerate(nodes):
            if i == j:
                continue
            d = math.hypot(ux - coords[v][0], uy - coords[v][1])
            if d < min_d:
                min_d = d
        if min_d < float('inf'):
            nn_dists.append(min_d)

    nn_dists.sort()
    ref_dist = nn_dists[max(0, len(nn_dists) // 4)] if nn_dists else 1.0
    target_nn_dist = r_vertex * 3.8  # Comfortable spacing between connected/nearby nodes
    scale = target_nn_dist / max(ref_dist, 1e-5)

    for u in nodes:
        coords[u][0] *= scale
        coords[u][1] *= scale

    # 3. Fast sweep-and-prune collision resolution so no two vertex circles ever overlap
    min_sep = r_vertex * 2.7  # Guarantees clear gap outside circle borders
    for _ in range(60):
        sorted_nodes = sorted(nodes, key=lambda u: coords[u][0])
        moved = False
        for i in range(len(sorted_nodes)):
            u = sorted_nodes[i]
            ux, uy = coords[u]
            for j in range(i + 1, len(sorted_nodes)):
                v = sorted_nodes[j]
                dx = coords[v][0] - ux
                if dx >= min_sep:
                    break  # Remaining nodes are farther away on X-axis
                dy = coords[v][1] - uy
                dist = math.hypot(dx, dy)
                if dist < min_sep:
                    moved = True
                    if dist < 1e-4:
                        angle = (u * 2.39996) % (2 * math.pi)
                        nx_dir, ny_dir = math.cos(angle), math.sin(angle)
                    else:
                        nx_dir, ny_dir = dx / dist, dy / dist
                    push = (min_sep - dist) * 0.5
                    coords[u][0] -= nx_dir * push
                    coords[u][1] -= ny_dir * push
                    coords[v][0] += nx_dir * push
                    coords[v][1] += ny_dir * push
        if not moved:
            break

    scaled_pos = {u: (coords[u][0], coords[u][1]) for u in nodes}
    col_types = {u: 'center' for u in nodes}

    xs = [p[0] for p in scaled_pos.values()]
    ys = [p[1] for p in scaled_pos.values()]
    padding = r_vertex * 3.0

    vb_min_x = min(xs) - padding
    vb_max_x = max(xs) + padding
    vb_min_y = min(ys) - padding
    vb_max_y = max(ys) + padding

    vb_w = vb_max_x - vb_min_x
    vb_h = vb_max_y - vb_min_y
    cx = (vb_min_x + vb_max_x) / 2.0
    cy = (vb_min_y + vb_max_y) / 2.0

    return scaled_pos, cx, cy, col_types, (vb_min_x, vb_min_y, vb_w, vb_h)


def generate_visualgo_svg(
    G, pos, vertex_labels, edge_labels, vertex_weights, rvs_value, cx, cy, col_types, vb,
    show_labels=True, show_wt=True, width=1600, height=450
):
    r_vertex = 18.0  # Fixed world-space radius for clear outer vertex circles

    # Auto-fit font size to the widest vertex label so digits never cross the circle border
    max_v_val = max(vertex_labels.values()) if vertex_labels else 0
    max_digits = max(1, len(str(max_v_val)))
    inner_chord = r_vertex * 1.72
    font_val = min(14.5, inner_chord / (0.62 * max_digits))

    font_idx = 11.0
    font_edge = 12.5
    font_wt = 9.8
    stroke_width = 1.8

    vb_x, vb_y, vb_w, vb_h = vb
    # Estimate initial screen-to-world zoom ratio to hide clutter when zoomed far out on large graphs
    initial_screen_scale = min(width / max(vb_w, 1.0), height / max(vb_h, 1.0))
    hide_text_initially = initial_screen_scale < 0.42
    initial_lod_class = "lod-hidden" if hide_text_initially else ""

    svg = (
        f'<svg id="graph-svg" viewBox="{vb_x} {vb_y} {vb_w} {vb_h}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" style="background-color: #ffffff; border-radius: 8px; cursor: grab;">\n'
    )
    svg += '  <defs>\n    <style>\n'
    svg += '      .v-circle { fill: #ffffff; stroke: #222222; stroke-width: 2.2px; }\n'
    svg += f'      .v-val-text {{ font-family: sans-serif; font-size: {font_val:.2f}px; font-weight: bold; fill: #000000; dominant-baseline: central; text-anchor: middle; pointer-events: none; transition: opacity 0.15s; }}\n'
    svg += f'      .v-idx-text {{ font-family: sans-serif; font-size: {font_idx}px; font-weight: bold; fill: #555555; dominant-baseline: central; pointer-events: none; transition: opacity 0.15s; }}\n'
    svg += '      .v-wt-pill { fill: #ffffff; stroke: #444444; stroke-width: 1.2px; }\n'
    svg += f'      .v-wt-text {{ font-family: sans-serif; font-size: {font_wt}px; font-weight: bold; fill: #000000; text-anchor: middle; dominant-baseline: central; pointer-events: none; }}\n'
    svg += f'      .e-line {{ stroke: #000000; stroke-width: {stroke_width}; fill: none; opacity: 0.22; }}\n'
    svg += f'      .e-text {{ font-family: sans-serif; font-size: {font_edge}px; font-weight: bold; fill: #000000; text-anchor: middle; dominant-baseline: central; paint-order: stroke fill; stroke: #ffffff; stroke-width: 3.5px; stroke-linecap: round; stroke-linejoin: round; pointer-events: none; transition: opacity 0.15s; }}\n'
    svg += '      .lod-item { transition: opacity 0.15s; }\n'
    svg += '      .lod-hidden { opacity: 0 !important; }\n'
    svg += '    </style>\n  </defs>\n'
    svg += '  <g id="maingroup">\n    <g id="edges">\n'

    for u, v in G.edges():
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        lbl_e = edge_labels.get((u, v), edge_labels.get((v, u), 0))
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        svg += '      <g>\n'
        svg += f'        <title>Edge ({u}, {v}) | L(e) = {lbl_e}</title>\n'
        if u == v:
            # Render self-loop clearly above-left of vertex if present on non-tree inputs
            loop_r = r_vertex * 0.75
            svg += f'        <circle class="e-line" cx="{x1 - loop_r}" cy="{y1 - loop_r}" r="{loop_r}" />\n'
            svg += f'        <text class="e-text lod-item {initial_lod_class}" x="{x1 - loop_r * 1.7}" y="{y1 - loop_r * 1.7}">{lbl_e}</text>\n'
        else:
            svg += f'        <line class="e-line" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" />\n'
            svg += f'        <text class="e-text lod-item {initial_lod_class}" x="{mx}" y="{my}">{lbl_e}</text>\n'
        svg += '      </g>\n'

    svg += '    </g>\n    <g id="vertices">\n'
    for node, (x, y) in pos.items():
        v_val = vertex_labels.get(node, 0)
        wt_val = vertex_weights.get(node, v_val)

        svg += '      <g>\n'
        svg += f'        <title>Vertex ({node}) | L(v) = {v_val} | wt(v) = {wt_val}</title>\n'
        svg += f'        <circle class="v-circle" cx="{x}" cy="{y}" r="{r_vertex}" />\n'
        svg += f'        <text class="v-val-text lod-item {initial_lod_class}" x="{x}" y="{y}">{v_val}</text>\n'

        if show_wt:
            wt_str = str(wt_val)
            pill_w = max(21.0, len(wt_str) * 6.8 + 8.0)
            pill_h = 16.5
            wt_cy = y - (r_vertex + pill_h * 0.5 + 3.0)
            svg += f'        <g class="lod-item {initial_lod_class}">\n'
            svg += (
                f'          <rect class="v-wt-pill" x="{x - pill_w / 2.0:.2f}" y="{wt_cy - pill_h / 2.0:.2f}" '
                f'width="{pill_w:.2f}" height="{pill_h:.2f}" rx="{pill_h / 2.0:.2f}" />\n'
            )
            svg += f'          <text class="v-wt-text" x="{x}" y="{wt_cy:.2f}">{wt_str}</text>\n'
            svg += '        </g>\n'

        if show_labels:
            offset_idx = r_vertex + (font_idx * 0.95)
            svg += f'        <text class="v-idx-text lod-item {initial_lod_class}" x="{x}" y="{y + offset_idx}" text-anchor="middle">({node})</text>\n'

        svg += '      </g>\n'

    svg += '    </g>\n  </g>\n</svg>\n'

    html_with_js = f"""
    {svg}
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <script>
        const svgElement = d3.select("#graph-svg");
        const gElement = svgElement.select("#maingroup");
        const baseScale = {initial_screen_scale:.6f};

        const zoom = d3.zoom()
            .scaleExtent([0.05, 50])
            .on("zoom", (event) => {{
                gElement.attr("transform", event.transform);
                // Effective pixel size on screen determines whether labels are readable
                const effectiveScale = baseScale * event.transform.k;
                svgElement.selectAll(".lod-item").classed("lod-hidden", effectiveScale < 0.42);
            }});

        svgElement.call(zoom);
        svgElement.on("dblclick.zoom", () => {{
            svgElement.transition().duration(300).call(zoom.transform, d3.zoomIdentity);
        }});
    </script>
    """
    return html_with_js


# ==========================================
# 4. MAIN APP LAYOUT & LOGIC
# ==========================================
canvas_width = 1600
canvas_height = 450

if "edges_input_val" not in st.session_state:
    st.session_state.edges_input_val = "0-1\n0-2\n0-3\n1-4\n1-5"
if "rand_n_box" not in st.session_state:
    st.session_state.rand_n_box = ""  # Keeps the "Random" placeholder on initial load
if "gen_error" not in st.session_state:
    st.session_state.gen_error = ""


def parse_edges(edges_str):
    parsed = []
    max_v = -1
    for line in edges_str.strip().split('\n'):
        line = line.strip()
        if line:
            parts = line.split('-')
            if len(parts) != 2:
                raise ValueError("Invalid edge format")
            u, v = int(parts[0].strip()), int(parts[1].strip())
            if u < 0 or v < 0:
                raise ValueError("Vertex indices must be non-negative")
            parsed.append((u, v))
            max_v = max(max_v, u, v)
    n = max_v + 1 if max_v >= 0 else 0
    return parsed, n


def on_generate_click():
    raw_val = st.session_state.rand_n_box.strip()
    try:
        n_val = int(raw_val) if raw_val else random.randint(5, 30)
        n_val = max(2, min(n_val, 500))
        st.session_state.edges_input_val = generate_random_tree_string(n_val)
        st.session_state.rand_n_box = str(n_val)
        st.session_state.gen_error = ""
    except ValueError:
        st.session_state.gen_error = "Invalid integer"


def on_edges_change():
    try:
        _, n = parse_edges(st.session_state.edges_input_val)
        st.session_state.rand_n_box = str(n) if n > 0 else ""
    except ValueError:
        pass


with st.sidebar:
    st.header("Graph Parameters")

    st.markdown("##### Random Tree Generator")
    rand_col1, rand_col2 = st.columns([1, 1.2])

    with rand_col1:
        st.text_input("Vertices (n)", key="rand_n_box", placeholder="Random")

    with rand_col2:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        st.button("Generate", use_container_width=True, on_click=on_generate_click)

    if st.session_state.gen_error:
        st.error(st.session_state.gen_error)

    st.markdown("---")

    edges_input = st.text_area(
        "Edges (u-v per line, zero-indexed)",
        key="edges_input_val",
        height=250,
        on_change=on_edges_change
    )

    st.components.v1.html("""
        <script>
            const doc = window.parent.document;
            const textareas = doc.querySelectorAll('textarea');
            textareas.forEach(ta => {
                ta.addEventListener('keydown', function(e) {
                    if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault();
                        ta.blur();
                    }
                });
            });
        </script>
    """, height=0, width=0)

edges = []
num_vertices = 0
try:
    edges, num_vertices = parse_edges(edges_input)
except ValueError:
    st.sidebar.error("Invalid edge format.")

edges_tuple = tuple(edges)

G = nx.Graph()
G.add_nodes_from(range(num_vertices))
G.add_edges_from(edges)

is_tree = False
tree_warning = ""
if num_vertices > 0:
    has_self_loops = any(u == v for u, v in edges)
    has_duplicate_edges = len({tuple(sorted(e)) for e in edges}) != len(edges)
    if has_self_loops:
        tree_warning = (
            "⚠️ **Warning:** The current graph is **not a tree** (contains self-loop(s); "
            "each self-loop $e=(v,v)$ contributes $2L(e)$ to $\\text{wt}(v)$)."
        )
    elif has_duplicate_edges:
        tree_warning = "⚠️ **Warning:** The current graph is **not a tree** (contains duplicate edge(s))."
    elif not nx.is_tree(G):
        if not nx.is_connected(G):
            tree_warning = "⚠️ **Warning:** The current graph is **not a tree** (graph is disconnected / has isolated vertices)."
        else:
            tree_warning = "⚠️ **Warning:** The current graph is **not a tree** (contains cycle(s))."
    else:
        is_tree = True

# Calculate Theorem 1 lower bound for Reflexive Vertex Strength rvs(G)
theoretical_rvs = get_theoretical_rvs(edges, num_vertices)

with st.spinner("Solver is computing optimal vertex irregular reflexive labeling..."):
    rvs_value, vertex_labels, edge_labels, vertex_weights = construct_and_evaluate_labeling(
        edges_tuple, num_vertices
    )

graph_container = st.container()
controls_container = st.container()

with controls_container:
    st.markdown("---")
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.5, 1.5, 2, 2])

    with ctrl_col1:
        show_labels = st.checkbox("Show Index", value=False)

    with ctrl_col2:
        show_wt = st.checkbox("Show wt($v_i$)", value=False)

    with ctrl_col3:
        if rvs_value == -1:
            delta_text = None
        elif rvs_value == theoretical_rvs:
            delta_text = "Matches Theorem Bound"
        else:
            delta_text = f"+{rvs_value - theoretical_rvs} above Theorem"

        st.metric(
            label="Evaluated rvs(G) [Exact Optimal]",
            value=rvs_value if rvs_value != -1 else "No Solution",
            delta=delta_text,
            delta_color="off"
        )

    with ctrl_col4:
        st.metric(label="Theoretical rvs(G) [Theorem]", value=theoretical_rvs)

is_valid_labeling, error_msg = check_vertex_weights_uniqueness(
    num_vertices, edges, vertex_labels, edge_labels
)
pos, cx, cy, col_types, vb = compute_dynamic_svg_positions(edges_tuple, num_vertices)
html_code = generate_visualgo_svg(
    G, pos, vertex_labels, edge_labels, vertex_weights, rvs_value, cx, cy, col_types, vb,
    show_labels=show_labels, show_wt=show_wt, width=canvas_width, height=canvas_height
)

with graph_container:
    if tree_warning:
        st.warning(tree_warning)
    if not is_valid_labeling and rvs_value != -1:
        st.error(error_msg)
    elif rvs_value == -1:
        st.error("Solver failed to find a valid vertex irregular reflexive labeling for this graph.")

    st.components.v1.html(html_code, height=canvas_height, scrolling=False)
