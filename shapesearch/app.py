"""A small web app for the demo: serves a sketch page and answers searches.

Run from the project root:
    uvicorn shapesearch.app:app                                    # the original page
    uvicorn shapesearch.demo_genre_labels:app --port 8001          # genre prototype 1: genre shown on results
    uvicorn shapesearch.demo_genre_typed:app --port 8002           # genre prototype 2: type one genre
    uvicorn shapesearch.demo_genre_multi:app --port 8003           # genre prototype 3: pick several genres
then open http://127.0.0.1:<port> in a browser. All of them share this backend.

    GET  /                    the page
    GET  /api/info            the features, genres and how many tracks are loaded
    POST /api/search          {"query": {...} or null, "method": "dtw" | "euclidean",
                               "genres": ["Rock", ...] (optional), "top_k": 10 (genre-only searches)}
                              With a query: shape search, limited to the genres if any are given.
                              With no query: genre-only search (needs at least one genre).
    GET  /api/audio/{id}      ?start=..&end=.. a WAV of that stretch of a track
"""
import io
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from scipy.signal import resample_poly

from shapesearch.db import DB_PATH, connect, list_features, list_tracks
from shapesearch.matching.prep import CurveCache, normalize_feature, normalize_sketch
from shapesearch.matching.query import SKETCH_RATE, Query, query_curves
from shapesearch.matching.search import DEFAULT_METHOD, genre_only, search

STATIC_DIR = Path(__file__).parent / "static"
MAX_CLIP_S = 900      # the longest stretch of audio the audio endpoint will cut (genre-only plays whole songs)


def _rounded(values):
    return np.round(np.asarray(values, dtype=np.float64), 3).tolist()


def _genres_from(body):
    """The optional genre list in a search request, checked. None means no genre filter."""
    genres = body.get("genres")
    if genres is None or genres == []:
        return None
    if isinstance(genres, str):
        genres = [genres]
    if not isinstance(genres, list) or not all(isinstance(g, str) for g in genres):
        raise ValueError("genres must be a list of genre names, like [\"Rock\", \"Pop\"]")
    genres = [g.strip() for g in genres if g.strip()]
    return genres or None


def create_app(db_path=DB_PATH, page="index.html"):
    """Build the app. `page` is the file in shapesearch/static/ served at /.
    The database is read once at startup and kept in memory."""
    page_path = STATIC_DIR / page
    if not page_path.exists():
        raise FileNotFoundError(f"page {page_path} not found")

    @asynccontextmanager
    async def lifespan(app):
        if not Path(db_path).exists():
            raise RuntimeError(f"Database not found at {db_path}. Run this from the project root, "
                               f"after python scripts/build_db.py --load")
        con = connect(db_path)
        try:
            app.state.cache = CurveCache.from_database(con)
            app.state.tracks = {t["track_id"]: t for t in list_tracks(con)}
            app.state.features = [{"name": f["name"], "unit": f["unit"], "description": f["description"]}
                                  for f in list_features(con)]
        finally:
            con.close()
        yield

    app = FastAPI(title="Shape Search demo", lifespan=lifespan)

    @app.get("/")
    def home():
        return FileResponse(page_path)

    @app.get("/api/info")
    def info():
        genres = app.state.cache.genres
        return {"tracks": len(app.state.tracks), "features": app.state.features, "default_method": DEFAULT_METHOD,
                "genres": [{"name": g, "tracks": n} for g, n in genres.items()],
                "tracks_without_genre": len(app.state.tracks) - sum(genres.values())}

    @app.post("/api/search")
    def run_search(body: dict = Body(...)):
        cache, tracks = app.state.cache, app.state.tracks
        method = body.get("method", DEFAULT_METHOD)
        query_body = body.get("query")
        try:
            genres = _genres_from(body)
            if query_body is None:                   # genre alone, no shape
                if not genres:
                    raise ValueError("Draw a shape or choose at least one genre to search.")
                top_k = body.get("top_k", 10)
                if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
                    raise ValueError(f"top_k must be a whole number of at least 1, got {top_k!r}")
                query = None
                response = genre_only(cache, genres, top_k)
            else:
                query = Query.from_dict(query_body, known_features=cache.feature_names)
                response = search(cache, query, method=method, genres=genres)
        except ValueError as exc:                    # a bad query, genre or method: tell the page what to fix
            raise HTTPException(status_code=400, detail=str(exc)) from None

        out = response.to_dict()
        out["method"] = method if query else None
        spelled = {g.casefold(): g for g in cache.genres}        # report genres as the database spells them
        out["genres"] = [spelled.get(g.casefold(), g) for g in genres or []]
        out["duration_s"] = query.duration_s if query else None
        out["sketch"] = {f: _rounded(normalize_sketch(c)) for f, c in query_curves(query).items()} if query else {}
        shown = list(out["sketch"]) or cache.feature_names
        for result, entry in zip(response.results, out["results"]):
            track = tracks[result.track_id]
            entry["title"] = track["title"]
            entry["genre"] = cache.genre(result.track_id)
            lo, hi = round(result.start_s * SKETCH_RATE), round(result.end_s * SKETCH_RATE)
            # the matched stretch (or the whole song, for genre-only), rescaled the way the search sees it
            entry["curves"] = {f: _rounded(normalize_feature(cache.curve(result.track_id, f)[lo:hi], f)) for f in shown}
        return out

    @app.get("/api/audio/{track_id}")
    def audio(track_id: int, start: float = 0.0, end: float | None = None):
        track = app.state.tracks.get(track_id)
        if track is None:
            raise HTTPException(status_code=404, detail=f"no track {track_id}")
        path = Path(track["file_path"])
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"audio file {path} not found (run from the project root)")
        with sf.SoundFile(path) as f:
            rate = f.samplerate
            first = max(0, int(start * rate))
            last = f.frames if end is None else min(f.frames, int(end * rate))
            if last <= first or (last - first) / rate > MAX_CLIP_S:
                raise HTTPException(status_code=400, detail=f"start/end must select between 0 and {MAX_CLIP_S} seconds")
            f.seek(first)
            data = f.read(last - first, dtype="float32")
        mono = data.mean(axis=1) if data.ndim > 1 else data
        if rate % 2 == 0:                            # half the sample rate: a smaller download, fine for listening
            mono, rate = resample_poly(mono, 1, 2), rate // 2
        buffer = io.BytesIO()
        sf.write(buffer, mono, rate, format="WAV", subtype="PCM_16")
        return Response(buffer.getvalue(), media_type="audio/wav")

    return app


app = create_app()
