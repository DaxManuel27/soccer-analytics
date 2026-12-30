"""Possession, passes, xT and EPV, worked out from the 2D map."""
import numpy as np
import pandas as pd

XT = np.loadtxt("tables/xt.csv", delimiter=",")     # Karun Singh's grid
EPV = np.loadtxt("tables/epv.csv", delimiter=",")   # Laurie Shaw's grid
REACH = 2       # metres: how close a player must be to have the ball
HOLD = 5        # frames: how long they must stay that close, so a ball flying past doesn't count
TRAVEL = 5      # metres: how far the ball must go to count as a pass
FLIGHT = 125    # frames: a ball loose for longer than this (5 seconds) isn't a pass


def look_up(table, x, y):
    """The table's value at this spot, for a team attacking left to right."""
    rows, cols = table.shape
    return table[int(np.clip(y / 68 * rows, 0, rows - 1)), int(np.clip(x / 105 * cols, 0, cols - 1))]


def work_out(df):
    """One row per frame: who has the ball, passes so far, possession so far, xT and EPV."""
    frames = range(df.frame.max() + 1)
    ball = df[df.team == "ball"].set_index("frame")[["x", "y"]].reindex(frames).interpolate(limit=12, limit_area="inside")
    people = df[df.kind.isin(["player", "goalkeeper"])].copy()
    people["gap"] = np.hypot(people.x - people.frame.map(ball.x), people.y - people.frame.map(ball.y))
    teams = dict(tuple(people.groupby("frame")))

    # The team whose goalkeeper is on the left attacks to the right. No goalkeeper in view: use the whole team.
    keepers = people[people.kind == "goalkeeper"]
    side = (keepers if len(keepers) else people).groupby("team").x.mean()
    if len(side) == 1:
        attacks_right = {t: (side.iloc[0] < 52.5) == (t in side) for t in ("team 0", "team 1")}
    else:
        attacks_right = {t: side[t] == side.min() for t in side.index}

    passes = {"team 0": 0, "team 1": 0}
    time = {"team 0": 0, "team 1": 0}
    near, count, holder, left_at, left_when, rows = None, 0, None, None, 0, []
    for n in frames:
        here, spot = teams.get(n), ball.loc[n]
        if here is not None and here.gap.min() < REACH:
            p = here.loc[here.gap.idxmin()]
            count = count + 1 if near == (p.id, p.team) else 1
            near = (p.id, p.team)
            if count >= HOLD:
                passed = holder and holder != near and holder[1] == p.team
                if passed and np.hypot(*(spot - left_at)) > TRAVEL and n - left_when < FLIGHT:
                    passes[p.team] += 1
                holder, left_at, left_when = near, spot, n
        else:
            near, count = None, 0

        team, xt, epv = holder[1] if holder else None, np.nan, np.nan
        if team:
            time[team] += 1
            if here is not None and not np.isnan(spot.x):
                x, y = spot if attacks_right[team] else (105 - spot.x, 68 - spot.y)
                # Share of the space around the ball the attackers control: nearer players count for more.
                pull = np.exp(-here.gap / 5).groupby(here.team).sum()
                xt, epv = look_up(XT, x, y), look_up(EPV, x, y) * pull.get(team, 0) / pull.sum()
        total = max(1, sum(time.values()))
        rows.append((team, xt, epv, *passes.values(), *(100 * t / total for t in time.values())))
    return pd.DataFrame(rows, columns=["team", "xt", "epv", "passes 0", "passes 1", "possession 0", "possession 1"])
