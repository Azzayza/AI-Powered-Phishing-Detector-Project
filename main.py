"""Command-line entry point. Run with: python main.py --serve"""
import argparse

from src.adapters.web.flask_app import create_app
from src.use_cases.train_detector import train_detector


def main():
    parser = argparse.ArgumentParser(description="AI-powered phishing email detector")
    parser.add_argument("--serve", action="store_true", help="Start the Flask web application")
    parser.add_argument("--train", action="store_true", help="Train and evaluate the model")
    parser.add_argument("--data", default="data/emails.csv", help="Training CSV path")
    args = parser.parse_args()

    if args.train:
        metrics = train_detector(args.data)
        print(f"Holdout accuracy: {metrics['accuracy']:.3f}")
        print("Detailed metrics saved in models/evaluation_metrics.json")
    elif args.serve:
        app = create_app()
        # Local development only; use a production WSGI server for deployment.
        app.run(host="127.0.0.1", port=5000, debug=False)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
