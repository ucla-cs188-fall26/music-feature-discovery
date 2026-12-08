"""Genre prototype 2: type one genre to search only that genre (optional, can be cleared).

Run from the project root:
    uvicorn shapesearch.demo_genre_typed:app --port 8002
then open http://127.0.0.1:8002
"""
from shapesearch.app import create_app

app = create_app(page="genre_typed.html")
