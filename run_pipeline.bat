@echo off
setlocal enabledelayedexpansion

echo ========================================
echo   TMJ SEGMENTATION PIPELINE
echo   Attention U-Net 2D + 10 epochs
echo ========================================

set VENV_PYTHON=%~dp0.venv\Scripts\python.exe
set SCRIPT_DIR=%~dp0

if not exist "!VENV_PYTHON!" (
    echo ERROR: Virtual environment not found at !VENV_PYTHON!
    echo Run: uv venv ^&^& uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    pause
    exit /b 1
)

cd /d "%~dp0"

:: --force flag: full clean re-run
if /i "%1"=="--force" (
    echo.
    echo [FORCE] Full clean rebuild...
    powershell -Command "Remove-Item -LiteralPath '%~dp0data\processed' -Recurse -Force -ErrorAction SilentlyContinue; Remove-Item -LiteralPath '%~dp0models' -Recurse -Force -ErrorAction SilentlyContinue; Remove-Item -LiteralPath '%~dp0results' -Recurse -Force -ErrorAction SilentlyContinue; Remove-Item -LiteralPath '%~dp0stl_files' -Recurse -Force -ErrorAction SilentlyContinue; Remove-Item -LiteralPath '%~dp0__pycache__' -Recurse -Force -ErrorAction SilentlyContinue; Remove-Item -LiteralPath '%~dp0data\_temp_extract' -Recurse -Force -ErrorAction SilentlyContinue"
    mkdir "%~dp0data\processed" 2>nul
    mkdir "%~dp0models" 2>nul
    mkdir "%~dp0results" 2>nul
)

mkdir "%~dp0data\processed" 2>nul
mkdir "%~dp0models" 2>nul
mkdir "%~dp0results" 2>nul

echo.
echo ========================================
echo STEP 1/4: Data Preparation
echo ========================================
"!VENV_PYTHON!" prepare_data.py
if !errorlevel! neq 0 (
    echo ERROR: Data preparation failed.
    pause
    exit /b 1
)

echo.
echo ========================================
echo STEP 2/4: Training (10 epochs)
echo ========================================
if /i "%1"=="--force" (
    "!VENV_PYTHON!" train.py 10 --force
) else (
    "!VENV_PYTHON!" train.py 10
)
if !errorlevel! neq 0 (
    echo ERROR: Training failed.
    pause
    exit /b 1
)

echo.
echo ========================================
echo STEP 3/4: Prediction and Volume Calculation
echo ========================================
"!VENV_PYTHON!" predict_and_volume.py
if !errorlevel! neq 0 (
    echo ERROR: Prediction failed.
    pause
    exit /b 1
)

echo.
echo ========================================
echo STEP 4/4: STL File Generation
echo ========================================
"!VENV_PYTHON!" masks_to_stl.py
if !errorlevel! neq 0 (
    echo ERROR: STL generation failed.
    pause
    exit /b 1
)

echo.
echo ========================================
echo  PIPELINE COMPLETED SUCCESSFULLY!
echo ========================================
echo  Results: results\tmj_volumes.csv
echo  Model:   models\best_model.pth
echo  STLs:    stl_files\
echo ========================================
echo.
echo  NOTE: Re-run without --force to skip completed steps.
echo        Use --force to clean and re-run everything.
pause
