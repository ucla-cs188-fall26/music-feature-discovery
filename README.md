# Shape Search

![App screenshot](IMG_0446.jpg)

Draw how music should rise and fall (louder or quieter, brighter or darker), and Shape Search finds the stretches of songs that match.

There are two ways to get going:

- **[Option A: Use our music](#option-a-use-our-music)** takes about 10 minutes. Download our songs and run the app.
- **[Option B: Use your own music](#option-b-use-your-own-music)** takes longer. Add your own songs and genre labels, and build everything yourself.

Both start with the same one-time setup.

---

## One-time setup

You need **Python 3.11 or newer** and **git**.

1. **Get the code:**
   ```bash
   git clone https://github.com/ucla-cs188-fall26/music-feature-discovery.git
   cd music-feature-discovery
   ```

2. **Make a virtual environment and turn it on:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```
   Run the `activate` line again whenever you open a new terminal.

3. **Install everything:**
   ```bash
   pip install -e .
   pip install numpy scipy librosa pyloudnorm soundfile matplotlib jupyter fastapi uvicorn numba pytest httpx
   ```

> Run every command in this README from the `music-feature-discovery` folder (the one with `shapesearch/` and `data/` inside).

---

## Option A: Use our music

The song database (`data/shapes.db`) is already in the repository. You only need the audio files to play the results.

1. **Download the songs** from this Google Drive folder: https://drive.google.com/drive/folders/1hjHNUtIhWDe2FY62QiYIf0nn4t0dv-ZW?usp=sharing

2. **Put them in `data/processed/`.** Unzip the download and move the `.wav` files into `data/processed/`. When you're done it should look like this:
   ```
   data/
   ├── shapes.db
   └── processed/
       ├── 0000.wav
       ├── 0001.wav
       └── ...
   ```
   Make sure the `.wav` files sit directly in `processed/`, not in a folder inside it.

3. **Start the app.** Pick one of the versions (see [Running the app](#running-the-app)). The version below is our final version:
   ```bash
   uvicorn shapesearch.demo_genre_multi:app --port 8003
   ```

4. **Open http://127.0.0.1:8003** in your browser. The top of the page should say how many tracks are loaded.

That's it. Skip to [Using the app](#using-the-app).

> If you skip the download, searching still works, but the play buttons won't.

---

## Option B: Use your own music

This builds the whole song database on your machine from your own audio files.

### Extra setup: install ffmpeg

ffmpeg converts your songs into the format the app reads.

- **Mac:** `brew install ffmpeg`
- **Windows:** `winget install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`

Check that it worked with `ffmpeg -version`.

### Starting your own collection from scratch (optional)

If you only want *your* songs and not ours, first move our files out of the way. Rename them rather than deleting them, in case you want them back:

```bash
mkdir -p old_data
mv data/shapes.db data/manifest.csv data/id_map.csv old_data/ 2>/dev/null
mv data/features data/processed data/raw old_data/ 2>/dev/null
mkdir -p data/raw data/processed
```

To add songs to the existing collection instead, skip this.

### Step 1: Add the songs

Copy your audio files (`.mp3`, `.wav`, `.flac`, `.m4a`, …) into `data/raw/`.

### Step 2: Number the songs

Open `notebooks/audio_basics.ipynb` (run `jupyter notebook` and click it) and run the rename cell. It does two things:

- Renames each new file to a 4-digit number (`0040.mp3`, `0041.mp3`, …), continuing after the last existing one.
- Records the original song name for each number in `data/id_map.csv`.

It's safe to run again. Songs that already have a number are left alone.

### Step 3: Convert the songs and make the song list

```bash
python scripts/prepare_dataset.py
```

This converts every song into `data/processed/` and writes the song list, `data/manifest.csv`.

### Step 4: Add genre labels

Open `data/manifest.csv` in a spreadsheet app or a text editor. In the `genre` column, type a genre for each song:

```
track_id,title,...,genre
0,1st Contact - Duty Free,...,Rock
1,Kevin MacLeod - Ghost Dance,...,Classical
```

Tips:

- **Spell genres the same way every time.** Capital letters don't matter, but `Hip-hop` and `Hip Hop` count as two different genres.
- **Blank is fine.** Those songs show as "no genre" and are left out when you search by genre.
- **Save as CSV**, not as an Excel file.

> ⚠️ **Running Step 3 again rewrites `manifest.csv` and erases your genres.** Copy them first (`cp data/manifest.csv data/manifest_backup.csv`) and paste them back afterwards.

### Step 5: Analyse the songs

```bash
python -m shapesearch.features.extract
```

This measures loudness, brightness and sudden "hits" for every song. Expect a few seconds per song. Songs that were already analysed are skipped. If a song fails, the reason is written to `data/extraction_failures.log`.

### Step 6: Build the database and check it

```bash
python scripts/build_db.py --load
python scripts/check_integrity.py
```

The first command should report how many tracks it loaded. The second should end with **"All checks passed."**

### Step 7: Run the app

See [Running the app](#running-the-app).

### Adding more songs or changing genres later

| You want to… | Run these steps |
|---|---|
| Add more songs | 1 → 2 → 3 → 4 (put the genres back) → 5 → 6, then restart the app |
| Only change genres | Edit `data/manifest.csv`, run `python scripts/build_db.py --load`, then restart the app |

The app reads the database once when it starts, so **always restart it** after changing anything. Press `Ctrl+C` in its terminal, then start it again.

---

## Running the app

There are four versions. Each one is started by its own command, then opened in your browser:

| Version | What it does | Command | Open |
|---|---|---|---|
| Original | Shape search, no genres | `uvicorn shapesearch.app:app --port 8000` | http://127.0.0.1:8000 |
| Genre labels | Shows each result's genre | `uvicorn shapesearch.demo_genre_labels:app --port 8001` | http://127.0.0.1:8001 |
| Type a genre | Search within one genre you type | `uvicorn shapesearch.demo_genre_typed:app --port 8002` | http://127.0.0.1:8002 |
| Pick genres | Search within several genres, or by genre alone | `uvicorn shapesearch.demo_genre_multi:app --port 8003` | http://127.0.0.1:8003 |

To run several at once, start each in its own terminal (activate the virtual environment in each). To stop one, press `Ctrl+C` in its terminal.

---

## Using the app

1. **Draw a shape.** Pick a starting shape ("Build then peak", "Sudden drop", …) or make your own:
   - Click a plot to add a point.
   - Drag a point to move it.
   - Double-click a point to remove it.
2. **Set the length** with the slider. This is how long a stretch of music you're looking for, not how much of each song is searched.
3. **(Optional) Pin a sudden moment** to require something abrupt, like a drop, at that second.
4. **(Optional) Choose genres**, in the genre versions.
5. **Press Search.** Each result shows:
   - the song and where in it the match is
   - a score from 0 to 100
   - your sketch (dashed) over the real music (solid)
   - a player for just that stretch
6. **Press New search** to start over.

**Timing:** *Flexible* lets the music's timing bend a little to fit your sketch. *Strict* compares point by point.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Database not found at data/shapes.db` | Run the command from the `music-feature-discovery` folder. For Option B, finish Step 6. |
| Results say "no genre" | Fill in the `genre` column (Step 4), run `python scripts/build_db.py --load`, then restart the app. |
| Play buttons don't work | The `.wav` files are missing from `data/processed/`. Download them (Option A) or run Step 3 (Option B). |
| `command not found: uvicorn` or `No module named …` | Turn on the virtual environment (`source .venv/bin/activate`) and redo the install step. |
| `address already in use` | That port is taken. Stop the other app, or use another port, e.g. `--port 8010`. |
| The first search is slow | Normal. The first Flexible search takes a few extra seconds to warm up, and later ones are fast. |
| New songs don't show up | Restart the app after rebuilding the database. |

To check the code itself, run `pytest`.
