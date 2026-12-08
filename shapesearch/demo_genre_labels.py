"""Genre prototype 1: genre shown next to the loudness and brightness scores on every result.

Run from the project root:
    uvicorn shapesearch.demo_genre_labels:app --port 8001
then open http://127.0.0.1:8001
"""
from shapesearch.app import create_app

app = create_app(page="genre_labels.html")
