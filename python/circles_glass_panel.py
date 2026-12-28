"""
Geometric glass panel designer (Bokeh server app).

Run:   bokeh serve --show circles_glass_panel.py

All dimensions in inches. Coordinates: origin at panel center, y up.
Export PNG with the floppy-disk "Save" tool in the plot toolbar.

Layout rules
------------
* Square panel, side S. Vertical/horizontal center lines and both corner-to-corner
  diagonals, all clipped where they enter a rondelle.
* Double ring (two concentric circles) of outer diameter / band width as given;
  arcs are clipped where they enter a corner rondelle.
* Center rondelle at the origin.
* Four corner rondelles centered on the diagonals at the ring's mid-line radius.
* Four small rondelles on the axes at a radius halfway between the center
  rondelle's edge and the ring's inner edge.
* Optional halo: a ring of width halo_w around each corner circle, divided into
  halo_n arc segments by radial dividers (halo_phase = 0 puts one on the
  diagonal). The main ring stops at the halo's outer edge instead of the circle.
"""
from pathlib import Path

import numpy as np
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (Button, CheckboxGroup, Circle,ColumnDataSource, Div, MultiLine, Spinner,
                          TextInput)
from bokeh.plotting import figure

# ----------------------------------------------------------------- defaults
DEFAULTS = dict(
    panel=20.0,        # square side
    ring_od=16.0,      # ring outer diameter
    ring_w=0.6,        # ring band width (radial)
    center=3.1875,     # center rondelle diameter (3 3/16")
    TL=3.125, TR=3.125, BL=3.125, BR=3.125,       # corner rondelles (3 1/8")
    top=1.375, bottom=1.375, left=1.375, right=1.375,  # jewels (1 3/8")
    clr=0.0,           # clearance added to every rondelle RADIUS
    # radial nudges (inches, + = outward from center) for the 8 outer pieces
    off_TL=0.0, off_TR=0.0, off_BL=0.0, off_BR=0.0,
    off_top=0.0, off_bottom=0.0, off_left=0.0, off_right=0.0,
    # halo ring around each corner circle
    halo_n=9,          # number of arc segments (0 = no halos)
    halo_w=0.5,        # halo band width (radial)
    halo_phase=0.0,    # degrees; 0 = a divider lies on the diagonal
    halo_center=False, # True: shift by half a segment so a segment is centered on the diagonal
)

CORNER_ANGLE = dict(TR=45.0, TL=135.0, BL=225.0, BR=315.0)  # degrees


# ----------------------------------------------------------------- geometry
def clip_segment(p0, p1, circles):
    """Split segment p0->p1 into pieces lying outside all circles.
    circles: list of (cx, cy, r). Returns list of ((x0,y0),(x1,y1))."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    a = d @ d
    cuts = []
    for cx, cy, r in circles:
        f = p0 - np.array([cx, cy])
        b = 2 * f @ d
        c = f @ f - r * r
        disc = b * b - 4 * a * c
        if disc <= 0:
            continue
        s = np.sqrt(disc)
        t0, t1 = (-b - s) / (2 * a), (-b + s) / (2 * a)
        if t1 > 0 and t0 < 1:
            cuts.append((max(t0, 0.0), min(t1, 1.0)))
    cuts.sort()
    pieces, t = [], 0.0
    for c0, c1 in cuts:
        if c0 > t:
            pieces.append((t, c0))
        t = max(t, c1)
    if t < 1:
        pieces.append((t, 1.0))
    return [(tuple(p0 + a_ * d), tuple(p0 + b_ * d)) for a_, b_ in pieces if b_ - a_ > 1e-9]


def clip_arc(R, excluded):
    """Arc of radius R around origin, minus angular intervals [(lo,hi)] (radians).
    Returns list of (theta_start, theta_end) in radians, going counter-clockwise."""
    ex = sorted(excluded)
    arcs = []
    if not ex:
        return [(0.0, 2 * np.pi)]
    # start from end of the last excluded interval, wrap around
    n = len(ex)
    for i in range(n):
        start = ex[i][1]
        end = ex[(i + 1) % n][0] + (2 * np.pi if i == n - 1 else 0)
        if end > start:
            arcs.append((start, end))
    return arcs


def build(p):
    S = p["panel"]
    h = S / 2
    Ro, Ri = p["ring_od"] / 2, p["ring_od"] / 2 - p["ring_w"]
    Rmid = (Ro + Ri) / 2
    c = p.get("clr", 0.0)
    rad = lambda n: p[n] / 2 + c            # drawn radius incl. clearance
    off = lambda n: p.get("off_" + n, 0.0)
    rc = rad("center")
    ds = (rc + Ri) / 2                      # nominal radial position of small rondelles

    circles = [("center", 0.0, 0.0, rc)]
    for name, ang in CORNER_ANGLE.items():
        a = np.radians(ang)
        R = Rmid + off(name)
        circles.append((name, R * np.cos(a), R * np.sin(a), rad(name)))
    circles += [("top", 0, ds + off("top"), rad("top")),
                ("bottom", 0, -(ds + off("bottom")), rad("bottom")),
                ("left", -(ds + off("left")), 0, rad("left")),
                ("right", ds + off("right"), 0, rad("right"))]

    # ---- halo: a ring of width halo_w around each corner circle, split into
    # halo_n arc segments by radial dividers (one divider lies on the diagonal
    # when halo_phase = 0). halo_n = 0 turns the halos off.
    hn = int(p.get("halo_n", 0))
    hw = p.get("halo_w", 0.0) if hn > 0 else 0.0
    hphase = p.get("halo_phase", 0.0)
    if hn > 0 and p.get("halo_center"):
        hphase += 180.0 / hn                 # center a segment on the diagonal
    corners = [cc for cc in circles if cc[0] in CORNER_ANGLE]
    divs = []                                # divider segments across each halo band
    if hn > 0:
        for name, cx, cy, r in corners:
            circles.append((name + "_halo", cx, cy, r + hw))
            for k in range(hn):
                phi = np.radians(CORNER_ANGLE[name] + hphase + k * 360.0 / hn)
                u = np.array([np.cos(phi), np.sin(phi)])
                divs.append(((cx + r * u[0], cy + r * u[1]),
                             (cx + (r + hw) * u[0], cy + (r + hw) * u[1])))

    # lines and ring arcs see the halo's OUTER edge (corner circle if no halo)
    cl = [(x, y, r +(hw if n in CORNER_ANGLE else 0.0))
          for (n, x, y, r) in circles if not n.endswith("_halo")]

    # straight lines (axes + diagonals), clipped by every circle / halo disc
    segs = []
    for p0, p1 in [((-h, 0), (h, 0)), ((0, -h), (0, h)),
                   ((-h, -h), (h, h)), ((-h, h), (h, -h))]:
        segs += clip_segment(p0, p1, cl)
    segs += divs

    # ring arcs, clipped by the corner circles (or their halos)
    arcs = []
    for R in (Ro, Ri):
        ex = []
        for name, ang in CORNER_ANGLE.items():
            r = rad(name) + hw
            dc = Rmid + off(name)           # actual distance of that rondelle's center
            arg = (R * R + dc ** 2 - r * r) / (2 * R * dc)
            if arg < 1:
                half = np.arccos(max(arg, -1))
                a0 = np.radians(ang)
                ex.append((a0 - half, a0 + half))
        # normalise intervals into [0, 2pi) ordering by start angle
        ex = [((lo % (2 * np.pi)), (lo % (2 * np.pi)) + (hi - lo)) for lo, hi in ex]
        for t0, t1 in clip_arc(R, ex):
            th = np.linspace(t0, t1, max(8, int((t1 - t0) * 120)))
            arcs.append((R * np.cos(th), R * np.sin(th)))

    # panel outline
    outline = [([-h, h, h, -h, -h], [-h, -h, h, h, -h])]

    xs = [[a[0], b[0]] for a, b in segs] + [list(a[0]) for a in arcs] + [o[0] for o in outline]
    ys = [[a[1], b[1]] for a, b in segs] + [list(a[1]) for a in arcs] + [o[1] for o in outline]
    return circles, xs, ys, dict(S=S, Ro=Ro, Ri=Ri, Rmid=Rmid, ds=ds)


def check(circles, info):
    """Overlap / clearance report."""
    msgs, mingap = [], np.inf
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            n1, x1, y1, r1 = circles[i]
            n2, x2, y2, r2 = circles[j]
            if n1 == n2 + "_halo" or n2 == n1 + "_halo":
                continue                      # a corner circle and its own halo
            g =np.hypot(x1 - x2, y1 - y2) - r1 - r2
            mingap = min(mingap, g)
            if g < 0:
                msgs.append(f"<b style='color:#c00'>{n1} overlaps {n2} by {-g:.2f}\"</b>")
    for n, x, y, r in circles:
        h = info["S"] / 2
        if max(abs(x), abs(y)) + r > h:
            msgs.append(f"<b style='color:#c00'>{n} extends past the panel edge</b>")
        if n in ("top", "bottom", "left", "right") and np.hypot(x, y) + r > info["Ri"]:
            msgs.append(f"<b style='color:#c00'>{n} runs into the ring</b>")
    txt = (f"Small-rondelle radius from center: {info['ds']:.3f}\"<br>"
           f"Corner rondelle radius from center: {info['Rmid']:.3f}\"<br>"
           f"Smallest rondelle-to-rondelle gap: {mingap:.3f}\"")
    return txt + ("<br>" + "<br>".join(msgs) if msgs else "")


# ----------------------------------------------------------------- analyzer export
def render_png(p, path, dpi=100, line_px=4):
    """Rasterize the pattern for analyze_glass_pattern.py: black lines on white,
    image edge == glass edge (the analyzer derives its scale from image width).
    `panel` is therefore the GLASS size, not the zinc outer size."""
    import cv2
    circles, xs, ys, info = build(p)
    S = p["panel"]
    N = int(round(S * dpi))
    scale = N / S
    sh = 4
    k = 1 << sh
    img = np.full((N, N), 255, np.uint8)

    def pts(x, y):
        return np.array([[round((a + S / 2) * scale * k), round((S / 2 - b) * scale * k)]
                         for a, b in zip(x, y)], np.int32)

    for x, y in zip(xs[:-1], ys[:-1]):          # last entry is the panel outline
        cv2.polylines(img, [pts(x, y)], False, 0, line_px, cv2.LINE_8, sh)
    for _, x, y, r in circles:
        cx, cy = pts([x], [y])[0]
        cv2.circle(img, (int(cx), int(cy)), int(round(r * scale * k)), 0, line_px, cv2.LINE_8, sh)
    # outline inset by half a line so it is not clipped by the image edge
    e = line_px / 2
    cv2.rectangle(img, (int(np.ceil(e)), int(np.ceil(e))),
                  (int(N - 1 - np.ceil(e)), int(N - 1 - np.ceil(e))), 0, line_px)
    cv2.imwrite(str(path), img)
    return N


def export_file(p, folder, name, dpi, depth):
    """Write the analyzer PNG; returns (path, pixels, analyzer_command)."""
    name = (name or "").strip() or "circles_glass_panel_pattern.png"
    if not name.lower().endswith(".png"):
        name += ".png"
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    n = render_png(p, path, dpi=int(dpi))
    cmd = (f"python analyze_glass_pattern.py {path} --panel-width {p['panel'] + 2 * depth:g} "
           f"--zinc-channel-depth {depth:g} -o ./output")
    return path, n, cmd


# ----------------------------------------------------------------- command line
def parse_args(argv=None):
    """All parameters can be set on the command line (inches). Under bokeh serve,
    put them after --args:  bokeh serve --show circles_glass_panel.py --args --panel 24
    """
    import argparse
    ap = argparse.ArgumentParser(
        description="Glass panel designer. Dimensions in inches; flags set the initial "
                    "values (the app's widgets can still change them).")
    labels = dict(panel="glass size (side of square, inside the zinc)",
                  ring_od="ring outer diameter", ring_w="ring band width",
                  center="center rondelle diameter", clr="clearance added to every radius")
    for k, v in DEFAULTS.items():
        flags = ["--" + k.lower().replace("_", "-")]
        if k == "halo_center":
            # bare flag = on; also accepts an explicit 0/1/true/false/yes/no
            ap.add_argument(*flags, dest=k, nargs="?", const=True, default=v,
                            type=lambda s: s.strip().lower() in ("1", "true", "yes", "on", "y"),
                            help="center a halo segment on the diagonal (shifts by half a "
                                 "segment). Bare flag = on; or give 0/1")
            continue
        if k == "clr":
            flags.append("--clearance")
        if k.startswith("off_"):
            h = f"radial nudge of {k[4:]} (+ = outward)"
        elif k in CORNER_ANGLE:
            h = f"{k} corner rondelle diameter"
        elif k in ("top", "bottom", "left", "right"):
            h = f"{k} jewel diameter"
        else:
            h = labels.get(k, k)
        if k == "halo_n":
            h = "number of arc segments in each corner halo (0 = no halos)"
        elif k == "halo_w":
            h = "halo band width"
        elif k == "halo_phase":
            h = "halo rotation in degrees (0 = divider on the diagonal)"
        ap.add_argument(*flags, dest=k, type=int if k == "halo_n" else float,
                        default=v, help=f"{h} (default {v:g})")
    ap.add_argument("--dpi", type=int, default=100, help="export pixels per inch (default 100)")
    ap.add_argument("--channel-depth", type=float, default=0.25,
                    help="zinc channel depth for the analyzer command (default 0.25)")
    ap.add_argument("--out-dir", default=str(Path.cwd()),
                    help="export folder (default: current working directory)")
    ap.add_argument("--out-name", default="circles_glass_panel_pattern.png",
                    help="export filename (default circles_glass_panel_pattern.png)")
    ap.add_argument("--export", action="store_true",
                    help="write the PNG and exit, without starting the app "
                         "(run with plain python, not bokeh serve)")
    return ap.parse_args(argv)


ARGS = parse_args()
DEFAULTS.update({k: getattr(ARGS, k) for k in DEFAULTS})

if ARGS.export:
    _path, _n, _cmd = export_file(DEFAULTS, ARGS.out_dir, ARGS.out_name, ARGS.dpi, ARGS.channel_depth)
    print(f"Wrote {_n}x{_n} px to {_path}\n{_cmd}")
    raise SystemExit(0)


# ----------------------------------------------------------------- app
def make_spinner(title, key, low=0.1, step=0.0625):
    return Spinner(title=title, value=DEFAULTS[key], low=low, step=step, width=130)


spin = {
    "panel": make_spinner("Panel side", "panel"),
    "ring_od": make_spinner("Ring outer dia", "ring_od"),
    "ring_w": make_spinner("Ring width", "ring_w"),
    "center": make_spinner("Center dia", "center"),
    "TL": make_spinner("Corner TL dia", "TL"), "TR": make_spinner("Corner TR dia", "TR"),
    "BL": make_spinner("Corner BL dia", "BL"), "BR": make_spinner("Corner BR dia", "BR"),
    "top": make_spinner("Small top dia", "top"), "bottom": make_spinner("Small bottom dia", "bottom"),
    "left": make_spinner("Small left dia", "left"), "right": make_spinner("Small right dia", "right"),
    "clr": make_spinner("Clearance (per radius)", "clr", low=0, step=0.015625),
}
spin["halo_n"] = make_spinner("Halo segments (0=off)", "halo_n", low=0, step=1)
spin["halo_w"] = make_spinner("Halo width", "halo_w", low=0.05, step=0.03125)
spin["halo_phase"] = make_spinner("Halo rotation (deg)", "halo_phase", low=-180, step=1)
for _n in CORNER_ANGLE:
    spin["off_" + _n] = make_spinner(f"Nudge {_n}", "off_" + _n, low=-3, step=0.03125)
for _n in ("top", "bottom", "left", "right"):
    spin["off_" + _n] = make_spinner(f"Nudge {_n}", "off_" + _n, low=-3, step=0.03125)

circ_src = ColumnDataSource(dict(x=[], y=[], r=[]))
line_src = ColumnDataSource(dict(xs=[], ys=[]))
info_div = Div(text="", width=300)

fig = figure(width=800, height=800, match_aspect=True, tools="pan,wheel_zoom,reset,save",
             title="Glass panel (inches)")
fig.grid.visible = False
fig.add_glyph(line_src, MultiLine(xs="xs", ys="ys", line_color="#333", line_width=1))
fig.add_glyph(circ_src, Circle(x="x", y="y", radius="r", fill_color="white",
                               fill_alpha=0.0, line_color="#333", line_width=1))
fig.toolbar.logo = None


halo_center_cb = CheckboxGroup(labels=["Center a halo segment on the diagonal"],
                               active=[0] if DEFAULTS["halo_center"] else [])


def params():
    p = {k: s.value for k, s in spin.items()}
    p["halo_center"] = 0 in halo_center_cb.active
    return p


def update():
    p = params()
    circles, xs, ys, info = build(p)
    circ_src.data = dict(x=[c[1] for c in circles], y=[c[2] for c in circles],
                         r=[c[3] for c in circles])
    line_src.data = dict(xs=xs, ys=ys)
    m = info["S"] / 2 * 1.05
    fig.x_range.start, fig.x_range.end = -m, m
    fig.y_range.start, fig.y_range.end = -m, m
    info_div.text = check(circles, info)


for s in spin.values():
    s.on_change("value", lambda attr, old, new: update())
halo_center_cb.on_change("active", lambda attr, old, new: update())
update()

export_dir = TextInput(title="Output folder", width=270, value=ARGS.out_dir)
export_name = TextInput(title="Filename", width=270, value=ARGS.out_name)
dpi_spin = Spinner(title="Export px/inch", value=ARGS.dpi, low=25, step=25, width=130)
depth_spin = Spinner(title="Zinc channel depth", value=ARGS.channel_depth, low=0, step=0.0625, width=130)
export_btn = Button(label="Export for analyzer", button_type="primary", width=270)
export_msg = Div(text="", width=300)


def do_export():
    p = params()
    try:
        path, n, cmd = export_file(p, export_dir.value, export_name.value,
                                   dpi_spin.value, depth_spin.value)
    except Exception as e:  # show the problem in the page
        export_msg.text = f"<b style='color:#c00'>Export failed: {e}</b>"
        return
    export_msg.text = f"Wrote {n}x{n} px to {path}. Run:<br><code>{cmd}</code>"


export_btn.on_click(do_export)

controls = column(
    Div(text="<b>Overall</b> (glass size, inside the zinc)"), row(spin["panel"], spin["ring_od"]), row(spin["ring_w"], spin["center"]),
    Div(text="<b>Corner rondelles</b>"), row(spin["TL"], spin["TR"]), row(spin["BL"], spin["BR"]),
    Div(text="<b>Small rondelles</b>"), row(spin["top"], spin["bottom"]), row(spin["left"], spin["right"]),
    Div(text="<b>Corner halos</b>"),
    row(spin["halo_n"], spin["halo_w"]), row(spin["halo_phase"]), halo_center_cb,
    Div(text="<b>Clearance &amp; radial nudges</b> (inches; + = outward)"),
    row(spin["clr"]),
    row(spin["off_TL"], spin["off_TR"]), row(spin["off_BL"], spin["off_BR"]),
    row(spin["off_top"], spin["off_bottom"]), row(spin["off_left"], spin["off_right"]),
    info_div,
    Div(text="<b>Export</b>"), row(dpi_spin, depth_spin), export_dir, export_name, export_btn, export_msg,
)
curdoc().add_root(row(controls, fig))
curdoc().title = "Glass panel"
