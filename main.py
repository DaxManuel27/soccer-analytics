"""Turn a match video into a 2D map of the players and ball, with live stats.

    python main.py data/clip.mp4

Saves positions.csv (where everyone is, in metres), stats.csv and dashboard.mp4.
"""
import sys
import cv2
import numpy as np
import pandas as pd
import supervision as sv
import torch
from sklearn.cluster import KMeans
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration
from ultralytics import YOLO
from dashboard import COLOURS, charts, scoreboard
from stats import work_out

PITCH = SoccerPitchConfiguration(length=10500, width=6800, penalty_box_length=1650, penalty_box_width=4032)  # cm
KINDS = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def shirt_colour(frame, box):
    """Average colour of the middle of the shirt."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    shirt = frame[int(y1 + .2 * h):int(y1 + .5 * h) + 1, int(x1 + .3 * w):int(x1 + .7 * w) + 1]
    return cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0)


def find_everyone(video):
    """Run the three YOLO models on every frame. One row per person or ball per frame."""
    players, ball, pitch = (YOLO(f"models/{m}.pt").to(DEVICE) for m in ("players", "ball", "pitch"))
    find_ball = sv.InferenceSlicer(lambda tile: sv.Detections.from_ultralytics(ball(tile, imgsz=640, verbose=False)[0]))
    rows = []
    for n, frame in enumerate(sv.get_video_frames_generator(video)):
        # Pitch markings tell us how to turn pixels into metres.
        marks = sv.KeyPoints.from_ultralytics(pitch(frame, verbose=False)[0])
        to_metres = None
        if len(marks) and (seen := marks.keypoint_confidence[0] > 0.5).sum() >= 4:
            to_metres = ViewTransformer(marks.xy[0][seen], np.array(PITCH.vertices)[seen])

        def add(kind, who, u, v, colour=(None,) * 3):
            x, y = to_metres.transform_points(np.array([[u, v]]))[0] / 100 if to_metres else (None, None)
            rows.append((n, kind, who, u, v, x, y, *colour))

        people = players.track(frame, imgsz=1280, persist=True, verbose=False)[0].boxes
        for box, kind, who in zip(people.xyxy.tolist(), people.cls.tolist(), people.id.tolist() if people.is_track else []):
            if kind != 0:
                add(KINDS[int(kind)], int(who), (box[0] + box[2]) / 2, box[3], shirt_colour(frame, box))

        # Keep the surest ball, ignoring the penalty spots, which look just like one.
        balls = find_ball(frame)
        spots = balls.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        if to_metres and len(balls):
            gaps = to_metres.transform_points(spots)[:, None] - np.array(PITCH.vertices)[[8, 21]]
            balls.confidence[np.linalg.norm(gaps, axis=2).min(1) < 250] = 0
        if len(balls) and balls.confidence.max() > 0:
            add("ball", 0, *spots[balls.confidence.argmax()])
        print(f"\rframe {n}", end="")
    return pd.DataFrame(rows, columns=["frame", "kind", "id", "u", "v", "x", "y", "c1", "c2", "c3"])


def drop_ball_blips(df):
    """Remove single frames where the ball leaps away and back: something else was mistaken for it."""
    ball = df[df.kind == "ball"][["x", "y"]].astype(float)
    leap = np.hypot(*(ball - ball.rolling(7, center=True, min_periods=1).median()).to_numpy().T)
    return df.drop(ball.index[leap > 5])


def split_teams(df):
    """Group players by shirt colour. Goalkeepers join the team they stand closest to."""
    df["team"] = df.kind
    shirts = df[df.kind == "player"].groupby("id")[["c1", "c2", "c3"]].median()
    team = pd.Series(KMeans(2, n_init=10, random_state=0).fit_predict(shirts), shirts.index)
    players = df.kind == "player"
    df.loc[players, "team"] = "team " + df.id[players].map(team).astype(str)
    middle = df[players].groupby("team").x.mean()
    for who, x in df[df.kind == "goalkeeper"].groupby("id").x.mean().items():
        df.loc[(df.kind == "goalkeeper") & (df.id == who), "team"] = (middle - x).abs().idxmin()
    return df.drop(columns=["c1", "c2", "c3"])


def draw(video, df, stats, out):
    """The match video on top, with the stats, 2D map and charts underneath."""
    info = sv.VideoInfo.from_video_path(video)
    blank = draw_pitch(PITCH)
    map_w = info.width // 2
    map_h = blank.shape[0] * map_w // blank.shape[1] // 2 * 2
    side = info.width // 4
    lines = charts(stats, side, map_h, info.fps)
    size = sv.VideoInfo(width=info.width, height=info.height + map_h, fps=info.fps)
    with sv.VideoSink(out, size) as sink:
        for n, frame in enumerate(sv.get_video_frames_generator(video)):
            pitch, here = blank.copy(), df[df.frame == n]
            for team, colour in COLOURS.items():
                c, group = sv.Color.from_hex(colour), here[here.team == team]
                for u, v in group[["u", "v"]].astype(int).to_numpy():
                    cv2.ellipse(frame, (int(u), int(v)), (22, 8), 0, 0, 360, c.as_bgr(), 3)
                spots = group[["x", "y"]].dropna().to_numpy(float) * 100
                draw_points_on_pitch(PITCH, spots, face_color=c, radius=10 if team == "ball" else 16, pitch=pitch)
            panel = np.hstack([scoreboard(stats.loc[n], side, map_h), cv2.resize(pitch, (map_w, map_h)), lines(n)])
            sink.write_frame(np.vstack([frame, panel]))


if __name__ == "__main__":
    video = sys.argv[1]
    positions = split_teams(drop_ball_blips(find_everyone(video)))
    positions.to_csv("positions.csv", index=False)
    stats = work_out(positions)
    stats.to_csv("stats.csv")
    draw(video, positions, stats, "dashboard.mp4")
    print("\nSaved positions.csv, stats.csv and dashboard.mp4")
