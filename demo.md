# Wiki Next

## Run the full demo

Download both **text_full.csv** and **tfidf_full.csv** from the [team Drive folder](https://drive.google.com/drive/folders/1O6jlmoqT23LhcQLE7rQlxrqC9vkvQnEj). Place them in `wikirecommender/` next to the sample files. Keep both files in place while the server is running.

From the repository root with Python 3.11 on Windows, run the following in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-demo.txt
.\.venv\Scripts\python.exe -m nltk.downloader punkt_tab words wordnet stopwords
.\.venv\Scripts\python.exe -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

On Linux or macOS, use `python3.11` and `.venv/bin/python`. Wait for startup to finish before opening http://127.0.0.1:8000. Stop the server with Ctrl+C.

If the files live elsewhere, set both `WIKI_MODEL_PATH` and `WIKI_TEXT_PATH` to their respective CSV paths before launching. With neither full file present and no overrides, the app uses the 1,000-article sample. Check the header or `/api/health` before presenting. A missing file in a full pair or a mismatch between text and model URLs prevents startup.

## Presentation walkthrough

1. Choose **Eris (dwarf planet)**. The reader opens the local article.
2. Set temperature to zero and click **Next article**. Note the score and history.
3. Move the slider to 1 and click **Next article** again to explore a wider pool.
4. Reopen an earlier item via its history entry. Use **Start over** to clear the session.

[Report section and scoring details](report/demo/README.md)

## Verification

Run `python -m pytest -q test/test_demo.py` inside the environment. The API test uses the selected file pair and blocks network requests during navigation. The examples use the local snapshot. Arbitrary titles outside it require internet access and NLTK resources.
