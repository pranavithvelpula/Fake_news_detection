# Newsproof - AI-Powered Fake News Detection and Verification System

A complete, multi-user web application (Flask + MySQL + scikit-learn + TensorFlow/Keras) that estimates whether a
news headline/article reads like **real** or **fake** news, explains why, and keeps a private history for every user.

> **Prediction is not verification.** The models learn the *wording and writing style* of real and fake articles
> in a 2015-2018 dataset. They do not check facts, sources or events. The app labels low-confidence or
> too-short inputs **"Needs verification"** and always tells the user to confirm important stories elsewhere.

There is **no default account**. The first person to open the app registers on the Registration page like everyone
else; every user's data is stored and shown only under their own account.

---------------------------------------------------------------------------

## 1. What is in the box

```
fake_news_detection/
    app.py                      Flask application (run this)
    config.py                   Settings read from .env (no secrets in code)
    requirements.txt            Python packages (Python 3.11, Windows)
    requirements-advanced.txt   Optional: TensorFlow for the LSTM model
    .env.example                Template for your private .env
    setup_windows.bat / run_windows.bat / train_models.bat / run_tests.bat
    database/   schema.sql, init_db.py, db_connection.py
    authentication/   register.py, login.py, logout.py, utils.py
    pages/      dashboard.py, news_analysis.py, model_performance.py, analysis_history.py, profile.py
    src/        preprocessing.py, feature_extraction.py, model_training.py, prediction.py, evaluation.py
    models/     trained models + metrics.json (written by the training script)
    templates/  HTML pages (Jinja2)        assets/  css, js (Chart.js bundled locally), images
    dataset/    Fake.csv, True.csv + README.md (source and limitations)
    tests/      test_authentication.py, test_user_data_isolation.py, test_prediction.py, ...
    scripts/    create_env.py, take_screenshots.py
    docs/       test_results.txt, screenshots/
```

## 2. Install on Windows (Python 3.11 + MySQL)

### 2.1 Prerequisites
1. **Python 3.11** - https://www.python.org/downloads/ (tick *"Add python.exe to PATH"* in the installer).
2. **MySQL Server 8.x** - https://dev.mysql.com/downloads/installer/ . Remember the password you set for the `root` user.
   Make sure the MySQL service is running (Windows *Services* -> `MySQL80` -> Running).

### 2.2 Quick way (recommended)
Unzip the project, open **Command Prompt** in the folder, then:

```
setup_windows.bat
run_windows.bat
```
`setup_windows.bat` creates a virtual environment, installs the packages, asks for your MySQL password (and
generates a random secret key) to create `.env`, creates the database and tables, and trains the models if needed.

Open **http://127.0.0.1:5000**, click **Create one**, register, and sign in.

### 2.3 Manual way (exact commands)
```
cd path\to\fake_news_detection
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\create_env.py
python database\init_db.py
python -m src.model_training --models lr rf
python app.py
```
(PowerShell: use `.venv\Scripts\Activate.ps1`; if scripts are blocked run
`Set-ExecutionPolicy -Scope Process Bypass` first.)

**Creating `.env` by hand instead:** copy `.env.example` to `.env`, set `DB_PASSWORD`, and set `SECRET_KEY` to the output of
`python -c "import secrets; print(secrets.token_hex(32))"`. The app refuses to start without a real `SECRET_KEY`.

### 2.4 Database
`python database\init_db.py` connects with the `DB_*` values in `.env`, creates the database (default `fake_news_db`)
and the tables `users`, `user_settings`, `analysis_history` (see `database/schema.sql`). It is safe to run again and
**creates no accounts**. The MySQL user in `.env` needs permission to create databases (the `root` user has it).
To do it manually in the MySQL command line instead:

```
CREATE DATABASE fake_news_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE fake_news_db;
SOURCE C:/path/to/fake_news_detection/database/schema.sql;
```
Optional, a dedicated least-privilege user: `CREATE USER 'fnd'@'localhost' IDENTIFIED BY 'your-password';
GRANT ALL ON fake_news_db.* TO 'fnd'@'localhost';` and put it in `.env` (it also needs `CREATE` on the test database if you run the tests).

## 3. Using the app
| Page | What it does |
|------|--------------|
| Registration / Login | Create your own account (full name, email, username, password + confirmation); sign in with username **or** email |
| Dashboard | Your totals: articles analysed, real / fake predictions, articles requiring verification, 14-day activity chart, recent activity |
| News Analysis | Headline and/or full article -> prediction, confidence meter (with your threshold marked), explanation, other-model cross-check |
| Model Performance | Real metrics, confusion matrices, ROC curves, unseen-sections test, top words, dataset cleaning summary |
| Analysis History | Only your records; search, filter by result/date, pagination, delete entries |
| User Profile | Update name/email, change password (ends your other sessions), choose default model and verification threshold |
| Log out | Ends and clears the session |

## 4. Machine learning
* **Data**: ISOT Fake and Real News (see `dataset/README.md`). 44,898 rows -> 38,298 after removing
  631 rows without body text, 444 very short texts and 5,525 duplicates
  (21,149 real / 17,149 fake). Fixed stratified split: 30,638 train / 7,660 test.
* **Anti-leakage**: the Reuters dateline / the word "Reuters" and publisher boilerplate are removed (otherwise a model can score ~99% by spotting one word).
* **Pipeline**: cleaning and tokenisation -> TF-IDF (1-2 word n-grams, 30,000 features, fitted on training data only) -> models.
* **Models**: Logistic Regression (C chosen by 3-fold cross-validation), Random Forest (120 trees), and an LSTM
  (Embedding -> LSTM(64) -> Dense -> Sigmoid, 8 epochs). Saved with `joblib` / Keras in `models/`.
* **Explanations**: the words that pushed the score most (Logistic Regression coefficients x TF-IDF), plus simple
  writing-style checks (ALL CAPS, exclamation marks, sensational words, attributions).
* **Verdict logic**: confidence below the user's threshold (default 80%) **or** fewer than 40 words -> *Needs verification*.

### Results on the held-out test set (7,660 articles, FAKE = positive class)
These were produced by the training script in this project (`models/metrics.json`), not typed in:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------|-----------|--------|----|---------|
| Logistic Regression (TF-IDF) | 99.39% | 99.56% | 99.07% | 99.31% | 0.9997 |
| Random Forest (TF-IDF) | 97.82% | 98.11% | 97.00% | 97.55% | 0.9979 |
| LSTM neural network | 98.11% | 97.54% | 98.25% | 97.89% | 0.9957 |

**Please do not read ~98-99% as "it detects fake news with 99% accuracy".** In this dataset real and fake articles come
from different publishers, so much of the score is style recognition. When the models are trained on some news sections and tested on
**different** sections, accuracy drops:

| Model | Random test split | Unseen news sections |
|-------|------------------|----------------------|
| Logistic Regression (TF-IDF) | 99.39% | 95.04% |
| Random Forest (TF-IDF) | 97.82% | 87.37% |

Expect lower accuracy on other publishers, topics, years and languages.

### Training instructions
```
python -m src.model_training --models lr rf        # Logistic Regression + Random Forest (a few minutes)
python -m src.model_training --models shift         # unseen-sections generalisation test
pip install -r requirements-advanced.txt            # TensorFlow, only for the LSTM
python -m src.model_training --models lstm --epochs 8
python -m src.model_training --models all --epochs 8
python -m src.model_training --models lr rf --rebuild-data   # re-clean the CSV files
```
LSTM training can be paused/resumed: `--time-budget 240` stops safely after 240 s, `--resume` continues.
The web app picks up new models and `metrics.json` automatically (restart it after retraining). If TensorFlow is not installed
the LSTM is simply shown as unavailable and the other two models work normally.
The shipped models were trained with the exact package versions in `requirements.txt`; if you use different versions and a
model fails to load, retrain it with the commands above.

## 5. Security
* Passwords: Werkzeug PBKDF2-SHA256 (600,000 iterations, per-password salt). Plain text is never stored or logged.
* No default users or passwords anywhere; `SECRET_KEY` and DB credentials come from `.env` (git-ignored; only `.env.example` is committed).
* Sessions: signed, `HttpOnly`, `SameSite=Lax` cookie, 2-hour idle timeout, session reset at login (prevents fixation), ended on password change (other devices), `Cache-Control: no-store` on pages.
* Every database query is parameterised (`%s` placeholders); every history query includes `user_id = <signed-in user>`; other users' records return **404**, whether opened, searched or deleted via URL.
* CSRF tokens on all forms; logout is POST-only; strict Content-Security-Policy (no inline scripts); open-redirect protection on `next=`.
* Account lock for 15 minutes after 5 failed logins; identical error message for wrong password and unknown user.
* Input validation on all fields (length, characters, e-mail format, password strength incl. common-password list), request size limit 512 KB.
* Set `SESSION_COOKIE_SECURE=true` if you ever serve the app over HTTPS. This project is designed for local use; put it behind a proper HTTPS reverse proxy before exposing it to the internet.

## 6. Tests
```
run_tests.bat            (or:  python -m pytest tests -v)
```
Tests use a separate database (`fake_news_db_test`, created and wiped automatically) and the real trained models:
registration/validation, login (username/email, wrong password, lockout), logout, protected pages, CSRF, password change,
**user data isolation** (dashboards, history, URL tampering, delete, SQL-injection strings, foreign keys), prediction
quality on held-out articles, metrics-recomputation check, database connection, and every page. Results are saved in
`docs/test_results.txt`; browser screenshots are in `docs/screenshots/` (regenerate with `scripts/take_screenshots.py`).

## 7. Troubleshooting
| Problem | Fix |
|---------|-----|
| `Access denied for user` | `DB_USER` / `DB_PASSWORD` in `.env` are wrong. Re-run `python scripts\create_env.py` |
| `Can't connect to MySQL server` | Start the MySQL service (Windows Services -> MySQL80) and check `DB_HOST` / `DB_PORT` |
| `SECRET_KEY is missing` | Create `.env` (see 2.3) |
| `Unknown database` | Run `python database\init_db.py` |
| Port 5000 in use | Set `PORT=5001` in `.env` |
| "No trained model was found" | `python -m src.model_training --models lr rf` |
| LSTM shows "TensorFlow is not installed" | `pip install -r requirements-advanced.txt` (optional) |
| "Model could not be loaded" | Package versions differ from the ones the models were trained with: retrain (section 4) |
| Forgot password | There is no e-mail reset in this local app; create a new account or reset the hash directly in MySQL |

## 8. Known limitations
* Not a fact-checker; trained on English political news from 2015-2018; the dataset's real/fake split is by publisher.
* No e-mail verification or password-reset e-mail (would need an SMTP service).
* Designed for single-machine use with the bundled `waitress` server.
