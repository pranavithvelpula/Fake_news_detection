@echo off
REM Retrain the models.  Usage:  train_models.bat            (Logistic Regression + Random Forest)
REM                             train_models.bat all        (adds LSTM and the generalisation test)
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if "%1"=="all" (
    python -m src.model_training --models all --epochs 8
) else (
    python -m src.model_training --models lr rf
)
