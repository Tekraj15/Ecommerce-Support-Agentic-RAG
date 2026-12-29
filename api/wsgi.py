"""
WSGI entry point for the business + RAG API.

Run from the repository root:
    python -m api.wsgi                      # dev server on 127.0.0.1:5000
    flask --app api.wsgi run --port 5000    # equivalent
"""
import os

from dotenv import load_dotenv

load_dotenv()

from api.app import create_app  # noqa: E402  (load .env before building the app)

app = create_app()

if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("FLASK_PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
    )
