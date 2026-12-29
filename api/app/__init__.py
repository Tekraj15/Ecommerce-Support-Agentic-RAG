from flask import Flask, jsonify


def create_app(config_overrides: dict | None = None) -> Flask:
    """Application factory. Importing this package has no side effects; the WSGI
    entry point (api/wsgi.py) creates the app.

    config_overrides["RAG_CONTROLLER"] injects a controller (tests, offline runs).
    """
    app = Flask(__name__)
    if config_overrides:
        app.config.update(config_overrides)

    from api.app.routes import api_blueprint

    app.register_blueprint(api_blueprint, url_prefix="/api")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    return app
