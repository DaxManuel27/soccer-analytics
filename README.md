# Soccer analytics

Turns a match video into a live dashboard with a 2D map, possession, passes, xT and EPV. It joins together open source models, so nothing is trained here.

![Dashboard: scoreboard, 2D map and xT and EPV charts](example.png)

`video → find players, ball and pitch markings → 2D map → stats → dashboard`

## Run it

Needs Python 3.11 or newer. [uv](https://docs.astral.sh/uv/) can install one for you.

    uv venv --python 3.12 --seed .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    sh download.sh
    python main.py data/clip.mp4

You get `dashboard.mp4`, `positions.csv` (where everyone is in each frame, in metres) and `stats.csv` (the stats in each frame).

## How it works

| File | Job |
|---|---|
| `main.py` | Finds and follows everyone with YOLO and ByteTrack, maps them to the pitch, splits teams by shirt colour |
| `stats.py` | Works out the stats from the map |
| `dashboard.py` | Draws the scoreboard and charts |

- **Possession:** a player has the ball after staying within 2 metres of it for 5 frames. Their team keeps it until the other team does the same.
- **Passes:** the ball moves more than 5 metres from one player to a teammate within 5 seconds. Only completed passes count.
- **xT:** the value of the ball's square in Karun Singh's published grid.
- **EPV:** the value in Laurie Shaw's published grid, multiplied by the attacking team's share of the space around the ball. This is a rough estimate, not a full EPV model.

## Limits

- Tested on one 30-second clip from a steady camera. Cuts, replays and close-ups will break it.
- It assumes teams don't change ends during the video.
- A long loose ball counts as possession for the last team that had it.

## Credits

- Models, sample clip and pitch drawing: [Roboflow sports](https://github.com/roboflow/sports) (code is MIT)
- YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- xT grid: Karun Singh, [Introducing Expected Threat](https://karun.in/blog/expected-threat.html)
- EPV grid: Laurie Shaw, [LaurieOnTracking](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking) (MIT, Copyright (c) 2021 Friends-of-Tracking-Data-FoTD)
- Footage: [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout), downloaded by `download.sh` and not stored here
