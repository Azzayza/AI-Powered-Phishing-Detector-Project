# Dataset format

Put your prepared dataset at `data/emails.csv`. It must contain:

- `text`: email subject/body or combined message text.
- `label`: ground-truth class, for example `safe`, `phishing`, or `promotional`.

Use a reputable dataset and verify its license and permitted use. Record its source, license, access date, and label mapping in your project notes. Remove duplicates and empty rows, avoid private/confidential email content, and ensure each class has at least two records for a stratified split.

The dataset is intentionally not bundled in this repository. CSV files in this directory are ignored by Git.
