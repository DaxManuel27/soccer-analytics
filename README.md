# Soccer analytics

Turns a match video into a 2D map of the players and ball, using open source models.

![2D map of both teams, the referee and the ball](example.png)

`video → find players, ball and pitch markings → 2D map → stats (next)`

## Run it

Needs Python 3.11 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    sh download.sh
    python main.py data/clip.mp4

You get `map.mp4` (the video with the map below it) and `positions.csv` (where everyone is in each frame, in metres).

## How it works

Everything is in `main.py`.

1. **Find:** one YOLO model finds players, goalkeepers and referees, and another finds the ball.
2. **Follow:** ByteTrack, built into Ultralytics, gives each person an id from frame to frame.
3. **Map:** a third YOLO model finds pitch markings, which show how to turn pixels into metres.
4. **Teams:** players are split into two groups by shirt colour.

## Credits

- Models, sample clip and pitch drawing: [Roboflow sports](https://github.com/roboflow/sports) (code is MIT)
- YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- Footage: [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout), downloaded by `download.sh` and not stored here
