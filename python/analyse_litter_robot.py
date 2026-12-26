from datetime import datetime, date, timedelta
import argparse
import calendar
from collections import OrderedDict

import numpy as np
import pandas
from bokeh.models.widgets import Div, NumberFormatter
from bokeh.models.formatters import DatetimeTickFormatter
from bokeh.models import (ColumnDataSource, Span, LinearAxis, Range1d, LinearColorMapper, HoverTool,
                          DateSlider, CustomJS)
from bokeh.plotting import figure, output_file, reset_output, show, save
from bokeh.layouts import row, layout, column

"""
Parse Litter Robot 4 data

Steps:

1. download Litter Robot 4 data
2. edit in emacs to prepend yy/ to dates; use M-x reverse-region
3. open in excel; select new rows
4. paste and maintain style
5. sort timestamp column Z-> A

The output html has a date slider at the top selecting how far back to show.  All plots are
recomputed in the browser (CustomJS) from the full history whenever the slider moves.
"""

DAY_MS = 86400000.0
DEFAULT_WINDOW_DAYS = 90   # ~3 months


def to_ms(dt):
    """naive datetime -> ms since epoch, the same convention bokeh uses for naive datetimes"""
    return calendar.timegm(dt.timetuple()) * 1000.0 + dt.microsecond / 1000.0


def from_ms(ms):
    """inverse of to_ms (naive datetime)"""
    return datetime(1970, 1, 1) + timedelta(milliseconds=float(ms))


def floor_day(ms):
    return np.floor(ms / DAY_MS) * DAY_MS


def hist10(vals):
    """np.histogram(vals, bins=10) -> (counts, edges).  The JS callback mirrors this."""
    return np.histogram(vals, bins=10)


def window_state(d, start_ms):
    """
    Everything that depends on the slider, for one cat, computed from the full-history dict d.
    The JavaScript callback in make_callback() mirrors this function exactly, so keep them in sync.
    """
    t = d["t"]
    idx = np.where(t >= start_ms)[0]
    T = t[idx]
    W = d["w"][idx]
    H = d["hour"][idx]
    # gap to the previous event, only when that event is also inside the window
    gidx = np.array([i for i in idx if i > 0 and t[i - 1] >= start_ms], dtype=int)
    G = d["gap"][gidx] if len(gidx) else np.array([])

    dsel = d["day_t"] >= floor_day(start_ms)
    D = d["day_t"][dsel]
    U = d["day_n"][dsel]

    gap_c, gap_e = hist10(G)
    hr_c, hr_e = np.histogram(H, bins=np.arange(0, 25, 2))
    pd_c, pd_e = np.histogram(U, bins=np.arange(-0.5, 10, 1))

    lo = max(floor_day(start_ms), floor_day(t[0])) - 0.5 * DAY_MS
    hi = floor_day(t[-1]) + 1.5 * DAY_MS
    bw = gap_e[1] - gap_e[0]

    return dict(
        wsrc=dict(date=T, weight=W),
        usrc=dict(date=D, uses=U),
        gsrc=dict(x=gap_e[:-1] + bw / 2, top=gap_c, width=np.full(10, bw)),
        hsrc=dict(x=hr_e[:-1] + 1, top=hr_c),
        psrc=dict(x=pd_e[1:] - 0.5, top=pd_c),
        ranges=dict(time=(lo, hi),
                    uses_y=(0, (U.max() if len(U) else 0) * 1.1 + 1),
                    gap_x=(gap_e[0] - bw, gap_e[-1] + bw),
                    gap_y=(0, gap_c.max() * 1.1 + 1),
                    hr_y=(0, hr_c.max() * 1.1 + 1),
                    pd_y=(0, pd_c.max() * 1.1 + 1)),
    )


# JavaScript mirror of window_state().  One CustomJS per cat; all of the names below are passed in args.
CALLBACK_JS = """
const DAY = 86400000;
const start = slider.value;
const startDay = Math.floor(start / DAY) * DAY;

function hist(vals, edges) {
    // numpy semantics: bins are [e_k, e_k+1) except the last, which is closed
    const n = edges.length - 1, counts = new Array(n).fill(0);
    for (const v of vals) {
        if (v < edges[0] || v > edges[n]) continue;
        let k = n - 1;
        for (let j = 0; j < n; j++) { if (v < edges[j + 1]) { k = j; break; } }
        counts[k] += 1;
    }
    return counts;
}
function hist10(vals) {
    let lo = 0, hi = 1;
    if (vals.length) {
        lo = Math.min(...vals); hi = Math.max(...vals);
        if (lo === hi) { lo -= 0.5; hi += 0.5; }
    }
    const edges = [];
    const step = (hi - lo) / 10;
    for (let k = 0; k <= 10; k++) edges.push(lo + k * step);
    edges[10] = hi;
    return [hist(vals, edges), edges];
}
const mx = a => a.length ? Math.max(...a) : 0;

// --- raw events inside the window
const t = raw.data['t'], wt = raw.data['w'], hr = raw.data['hour'], gp = raw.data['gap'];
const T = [], W = [], H = [], G = [];
for (let i = 0; i < t.length; i++) {
    if (t[i] >= start) {
        T.push(t[i]); W.push(wt[i]); H.push(hr[i]);
        if (i > 0 && t[i - 1] >= start) G.push(gp[i]);
    }
}
// --- per-day counts inside the window
const dt = daily.data['date'], dn = daily.data['uses'];
const D = [], U = [];
for (let i = 0; i < dt.length; i++) { if (dt[i] >= startDay) { D.push(dt[i]); U.push(dn[i]); } }

wsrc.data = {date: T, weight: W};
usrc.data = {date: D, uses: U};

const [gc, ge] = hist10(G);
const bw = ge[1] - ge[0];
gsrc.data = {x: ge.slice(0, 10).map(v => v + bw / 2), top: gc, width: new Array(10).fill(bw)};

const he = []; for (let k = 0; k < 13; k++) he.push(2 * k);   // 0,2,...,24
const hc = hist(H, he);
hsrc.data = {x: he.slice(0, 12).map(v => v + 1), top: hc};

const pe = []; for (let k = 0; k < 11; k++) pe.push(-0.5 + k);   // -0.5,...,9.5
const pc = hist(U, pe);
psrc.data = {x: pe.slice(1).map(v => v - 0.5), top: pc};

// --- ranges
const first = all_t.data['t'][0], last = all_t.data['t'][all_t.data['t'].length - 1];
const lo = Math.max(startDay, Math.floor(first / DAY) * DAY) - 0.5 * DAY;
const hi = Math.floor(last / DAY) * DAY + 1.5 * DAY;
uses_x.start = lo; uses_x.end = hi;
wt_x.start = lo;   wt_x.end = hi;
uses_y.start = 0;  uses_y.end = mx(U) * 1.1 + 1;
gap_x.start = ge[0] - bw; gap_x.end = ge[10] + bw;
gap_y.start = 0;   gap_y.end = mx(gc) * 1.1 + 1;
hr_y.start = 0;    hr_y.end = mx(hc) * 1.1 + 1;
pd_y.start = 0;    pd_y.end = mx(pc) * 1.1 + 1;
"""


class analyse_litter_robot:

    def __init__(self):
        self.full_datestamp = []
        self.activity = []
        self.timestamp = []
        self.value = []

        self.tillie = OrderedDict()
        self.opie = OrderedDict()

    def parse_sheet(self, sheet_url=None, t_offset=None, t_start=None, t_end=None):
        print(sheet_url)
        csv_assign = pandas.read_csv(sheet_url, header=0, skipinitialspace=True)

        timestamp = []
        activity = []
        value = []

        start_offset_time = datetime.strptime(t_start, '%y/%m/%d %I:%M%p')
        end_offset_time = datetime.strptime(t_end, '%y/%m/%d %I:%M%p')

        print("rows in sheet", len(list(csv_assign.iterrows())))

        for index, row in csv_assign.iterrows():
            try:
                a = row["Activity"]
                v = row["Value"]
                t = row["Timestamp"]
                # export to google sheets puts space before AM/PM compared to exported csv file
                try:
                    full_date = datetime.strptime(t, '%y/%m/%d %I:%M%p')
                except ValueError:
                    full_date = datetime.strptime(t, '%y/%m/%d %I:%M %p')

                if full_date > start_offset_time and full_date < end_offset_time:  # subtract the offset time
                    full_date -= timedelta(hours=t_offset)

                if a.lower() == "weight recorded":   # case changed 2025-10-05...
                    # from fit to scale data: R = a + b*S, so true wt = (R-a)/b
                    wt = (float(v.strip("lbs")) - 0.1007)/1.012
                    if wt > 5.5 and wt < 10:
                        self.tillie[full_date] = wt
                    elif wt > 10:
                        self.opie[full_date] = wt
                    else:  # invalid weight. Probably a partial weight.
                        print("skipped wt", a, t, v)
                        continue
            except KeyError:
                print(a, t, v)
                continue

            timestamp.append(full_date)
            activity.append(a)
            value.append(v)

        sorted_indices = sorted(range(len(timestamp)), key=lambda i: timestamp[i])
        self.timestamp = [timestamp[i] for i in sorted_indices]
        self.activity = [activity[i] for i in sorted_indices]
        self.value = [value[i] for i in sorted_indices]

        print(len(self.activity))

    def full_history(self, who):
        """Full (unfiltered) history for one cat as numpy arrays: events, plus a per-day use count."""
        src = self.tillie if who == "Tillie" else self.opie
        items = sorted(src.items())
        if len(items) == 0:
            return None
        times = [k for k, _ in items]
        weights = np.array([v for _, v in items])

        t = np.array([to_ms(tm) for tm in times])
        hour = np.array([tm.hour for tm in times], dtype=float)
        gap = np.array([-1.0] + [(b - a).total_seconds() / 3600 for a, b in zip(times[:-1], times[1:])])

        t0 = floor_day(t[0])
        n_days = int((floor_day(t[-1]) - t0) / DAY_MS) + 1
        day_t = t0 + DAY_MS * np.arange(n_days)
        day_idx = ((floor_day(t) - t0) / DAY_MS).astype(int)
        day_n = np.bincount(day_idx, minlength=n_days).astype(float)

        return dict(t=t, w=weights, hour=hour, gap=gap, day_t=day_t, day_n=day_n)

    def analyze_sheet(self, who, slider, start_ms):
        """
        Returns (column of plots, first, last) for one cat, or -1 if there is no data.  The plots are
        initialised for the default slider position and the slider's CustomJS updates them.
        """

        color = "red"
        if who == "Tillie":
            y_range = Range1d(6.5, 9.5)
        else:
            y_range = Range1d(9.5, 12.5)
            color = "blue"

        d = self.full_history(who)
        if d is None:
            return -1

        print(who, "first time", from_ms(d["t"][0]),
              "last time", from_ms(d["t"][-1]))

        st = window_state(d, start_ms)
        rg = st["ranges"]

        # sources that the slider callback rewrites
        wsrc = ColumnDataSource(st["wsrc"])
        usrc = ColumnDataSource(st["usrc"])
        gsrc = ColumnDataSource(st["gsrc"])
        hsrc = ColumnDataSource(st["hsrc"])
        psrc = ColumnDataSource(st["psrc"])
        # sources holding the full history (never modified)
        raw = ColumnDataSource(dict(t=d["t"], w=d["w"], hour=d["hour"], gap=d["gap"]))
        daily = ColumnDataSource(dict(date=d["day_t"], uses=d["day_n"]))
        all_t = ColumnDataSource(dict(t=d["t"]))

        p_hist = figure(title=who + ": Time between uses",
                        x_axis_label='difference in hours', y_axis_label='counts',
                        width=750, x_range=Range1d(*rg["gap_x"]), y_range=Range1d(*rg["gap_y"]))
        p_hist.vbar(x="x", top="top", width="width", source=gsrc, fill_color=color, fill_alpha=0.2, bottom=0)

        q_hist = figure(title=who + ": Time of day used",
                        x_axis_label='hour of day (24 hrs)', y_axis_label='counts',
                        width=750, x_range=Range1d(0, 24), y_range=Range1d(*rg["hr_y"]))
        q_hist.vbar(x="x", top="top", width=2, source=hsrc, fill_color=color, fill_alpha=0.2, bottom=0)

        r_hist = figure(title=who + ": Uses vs Date",
                        x_axis_label='Date', y_axis_label='counts', x_axis_type="datetime",
                        width=750, x_range=Range1d(*rg["time"]), y_range=Range1d(*rg["uses_y"]))
        hover_uses = HoverTool(tooltips=[("Date", "@date{%F}"), ("Use", "@uses")], formatters={"@date": "datetime"})
        r_hist.add_tools(hover_uses)
        r_hist.line(x="date", y="uses", source=usrc, line_width=2, color=color)
        r_hist.scatter(x="date", y="uses", source=usrc, size=8, fill_color="white")

        w_hist = figure(title=who + ": Weights vs Time",
                        x_axis_label='Date', y_axis_label='counts', x_axis_type="datetime",
                        width=750, y_range=y_range, x_range=Range1d(*rg["time"]))
        hover_wt = HoverTool(tooltips=[("Date", "@date{%F}"), ("Weight", "@weight")], formatters={"@date": "datetime"})
        w_hist.add_tools(hover_wt)
        w_hist.line(x="date", y="weight", source=wsrc, line_width=2, color=color)
        w_hist.scatter(x="date", y="weight", source=wsrc, size=8, fill_color="white")

        s_hist = figure(title=who + ": Uses per Day",
                        x_axis_label='Times per Day', y_axis_label='counts',
                        width=750, x_range=Range1d(-1, 10), y_range=Range1d(*rg["pd_y"]))
        s_hist.vbar(x="x", top="top", width=1, source=psrc, fill_color=color, fill_alpha=0.2, bottom=0)

        slider.js_on_change("value", CustomJS(
            args=dict(slider=slider, raw=raw, daily=daily, all_t=all_t,
                      wsrc=wsrc, usrc=usrc, gsrc=gsrc, hsrc=hsrc, psrc=psrc,
                      uses_x=r_hist.x_range, uses_y=r_hist.y_range, wt_x=w_hist.x_range,
                      gap_x=p_hist.x_range, gap_y=p_hist.y_range,
                      hr_y=q_hist.y_range, pd_y=s_hist.y_range),
            code=CALLBACK_JS))

        return column(r_hist, w_hist, q_hist, p_hist, s_hist)

# Command line arguments


parser = argparse.ArgumentParser(description='Parse Litter Robot activity data')

#   The following are 'convenience options' which could also be specified in the filter string
parser.add_argument('-d', '--delta', default=30, help="time window prior to reminder")
parser.add_argument('--t_offset', type=float, default=7, help="hrs reported relative to Pacific timezone")
parser.add_argument('--t_start', default="25/6/22 10:18AM", help="start time of tz offset")
parser.add_argument('--t_end', default="35/1/1 1:00AM", help="end time of tz offset")
parser.add_argument('--window_days', type=int, default=DEFAULT_WINDOW_DAYS,
                    help="initial look-back window in days (slider default)")
parser.add_argument('--sheet', default=None, help="override the sheet url / csv file (for testing)")

args = parser.parse_args()

t = analyse_litter_robot()

#sheet_url = "litter_robot_4_activity_8-19-2024.csv"
sheet_url = args.sheet or ("https://docs.google.com/spreadsheets/d/1vy244xta0ozBen_4ZjCwGfzYmZfeQmHVW0ku9Zg3bdw/pub?"
                           "gid=1291622082&single=true&output=csv")

t.parse_sheet(sheet_url=sheet_url, t_offset=args.t_offset, t_start=args.t_start, t_end=args.t_end)

# Slider limits come from the full history of both cats
all_times = [to_ms(k) for k in list(t.tillie.keys()) + list(t.opie.keys())]
first_ms = floor_day(min(all_times))
last_ms = floor_day(max(all_times))
default_start = max(first_ms, last_ms - args.window_days * DAY_MS)

slider = DateSlider(title="Show data since", start=first_ms, end=last_ms, value=default_start,
                    step=1, format="%Y-%m-%d", width=750)

t_plots = t.analyze_sheet("Tillie", slider, default_start)
o_plots = t.analyze_sheet("Opie", slider, default_start)

del_div = Div(text="Run on: " + datetime.now().strftime("%Y-%m-%d") + " for " + str(len(t.tillie)) +
              " Tillie uses and " + str(len(t.opie)) + " Opie uses (full history; plots show data since the slider date)",)

if o_plots != -1:
    l = layout(slider, del_div, row(t_plots, o_plots))
else:
    l = layout(slider, del_div, t_plots)

output_file("Litter_Robot_4.html")
save(l, title="Litter_Robot_4")
