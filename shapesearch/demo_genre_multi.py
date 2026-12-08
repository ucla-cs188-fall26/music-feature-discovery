"""Genre prototype 3: pick several genres from a list, or search by genre alone (optional).

Run from the project root:
    uvicorn shapesearch.demo_genre_multi:app --port 8003
then open http://127.0.0.1:8003
"""
from shapesearch.app import create_app

app = create_app(page="genre_multi.html")
