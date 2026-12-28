# RecallDB

A DSA revision planner that estimates recall risk and builds a queue within a time budget. Open **index.html** to use the web version. All assets use relative paths, so the app also works under a GitHub Pages project URL.

## Publish on GitHub Pages

1. Extract the ZIP. Create an empty public GitHub repository named RecallDB. Skip the starter README.
2. Upload the **contents** of the extracted folder, including the subfolders. The repository should show index.html and assets/ side by side at the top level. Commit to main.
3. In Settings → Pages, choose **Deploy from a branch**, then **main** and **/(root)**. Save.
4. Once the Pages deployment succeeds, open **Visit site** in Pages settings. Use that URL even if a custom domain is inherited. No separate domain or build command is needed.

[GitHub Pages publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## Use the app

- Select Student 01 and 45 minutes to reproduce the demo. The expected queue contains Coin Change, Graph BFS, Longest Subsequence and Tree Diameter, totalling 39 minutes. Try another budget or one of 80 profiles.
- Expand a problem to compare recall estimates and inspect the forgetting curve. Save plan downloads a text file.
- Choose **My practice · local** and log a solved problem. Expand it to record a review. Each Recalled or Missed click counts once. The planner uses full UTC calendar days. Only the latest attempt day and aggregate review counts are kept.
- Personal practice data stays in local storage for this browser and origin. Other devices, private sessions and different domains do not share it. Other pages on the same origin can access that storage. Clearing site data removes the records. Use the hosted URL for consistent persistence. Avoid sensitive information.
- Mistake search ranks distinct simulated descriptions by TF-IDF cosine similarity and shows K-Means clusters. Models shows the time-split results.

## What runs where

The browser runs the exported Half-Life Regression and Logistic Regression coefficients and planner locally. It needs no Python server, API key, or installation. The public model uses synthetic data only. The simulator favours HLR. The results do not demonstrate real-world effectiveness. Personal entries update inputs without retraining the models.

The included Python project handles training, custom paged storage, full mistake retrieval and tests. See [PYTHON.md](PYTHON.md) for the full workflow. On Windows, run these commands in PowerShell from this directory with Python installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe export_web.py
```

The demo regenerates data/ and outputs/ including local joblib files. The exporter independently regenerates assets/model.js from seed 42. Commit the updated browser assets to publish changes. Keep real student data out of this public repository.
