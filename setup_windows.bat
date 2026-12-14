@echo off
REM One-time setup for Windows (Python 3.11 + MySQL must already be installed).
REM Run from the project folder:  setup_windows.bat
setlocal
cd /d "%~dp0"

echo.
echo === 1/5  Creating virtual environment (.venv) ===
if not exist .venv\Scripts\python.exe (
    py -3.11 -m venv .venv || python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
    echo Could not create the virtual environment. Is Python 3.11 installed and on PATH?
    exit /b 1
)
call .venv\Scripts\activate.bat

echo.
echo === 2/5  Installing packages ===
python -m pip install --upgrade pip
pip install -r requirements.txt || exit /b 1

echo.
echo === 3/5  Creating .env (database password and secret key) ===
if not exist .env (
    python scripts\create_env.py || exit /b 1
) else (
    echo .env already exists - keeping it.
)

echo.
echo === 4/5  Creating the MySQL database and tables ===
python database\init_db.py || exit /b 1

echo.
echo === 5/5  Checking trained models ===
if not exist models\logistic_regression.joblib (
    echo No trained models found - training Logistic Regression and Random Forest now ^(a few minutes^).
    python -m src.model_training --models lr rf || exit /b 1
) else (
    echo Trained models found.
)

echo.
echo Setup finished. Start the app with:  run_windows.bat
echo ^(Optional LSTM model: pip install -r requirements-advanced.txt, then train_models.bat all^)
endlocal
