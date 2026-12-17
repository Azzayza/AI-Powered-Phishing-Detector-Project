"""Flask web adapter and JSON prediction endpoint."""
from flask import Flask, jsonify, render_template, request

from src.use_cases.predict_email import PredictEmail

MAX_EMAIL_LENGTH = 20_000


def create_app(model_dir: str = "models") -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024

    @app.get("/")
    def home():
        return render_template("index.html", result=None, error=None, email_text="")

    @app.post("/predict")
    def predict():
        email_text = request.form.get("email_text", "").strip()
        if not email_text:
            return render_template(
                "index.html", result=None,
                error="Please paste an email message.", email_text=""
            ), 400
        if len(email_text) > MAX_EMAIL_LENGTH:
            return render_template(
                "index.html", result=None,
                error=f"Email must be under {MAX_EMAIL_LENGTH:,} characters.",
                email_text=email_text[:MAX_EMAIL_LENGTH]
            ), 413
        try:
            result = PredictEmail(model_dir).execute(email_text)
        except FileNotFoundError as exc:
            return render_template(
                "index.html", result=None, error=str(exc), email_text=email_text
            ), 503

        if request.is_json:
            return jsonify(result)
        return render_template(
            "index.html", result=result, error=None, email_text=email_text
        )

    return app
