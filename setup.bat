@echo off
setlocal enabledelayedexpansion

echo ========================================
echo   Setting up TMJ Segmentation Project
echo ========================================

:: Check for python
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.10+ and try again.
    pause
    exit /b 1
)

:: Check for uv
where uv >nul 2>nul
if %errorlevel% equ 0 (
    set UV_CMD=uv
) else (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set UV_CMD="%USERPROFILE%\.local\bin\uv.exe"
    ) else (
        echo uv not found. Installing uv...
        powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
        if exist "%USERPROFILE%\.local\bin\uv.exe" (
            set UV_CMD="%USERPROFILE%\.local\bin\uv.exe"
        ) else (
            echo ERROR: uv installation failed.
            pause
            exit /b 1
        )
    )
)

echo Creating virtual environment...
%UV_CMD% venv
if %errorlevel% neq 0 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)

echo Installing PyTorch with CUDA 12.4 support...
%UV_CMD% pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if %errorlevel% neq 0 (
    echo WARNING: Failed to install PyTorch with CUDA. Retrying with CPU version...
    %UV_CMD% pip install torch torchvision torchaudio
)

echo Installing other dependencies from requirements.txt...
if exist "requirements.txt" (
    %UV_CMD% pip install -r requirements.txt
) else (
    echo WARNING: requirements.txt not found, installing key packages...
    %UV_CMD% pip install numpy nibabel SimpleITK scipy scikit-image matplotlib tqdm pandas
)

echo Installing GUI and download dependencies...
%UV_CMD% pip install PyQt5 pyqtgraph PyOpenGL gdown


echo ========================================
echo  SETUP COMPLETED SUCCESSFULLY!
echo ========================================
echo  To run the pipeline, execute run_pipeline.bat
echo  To start the GUI app, run: .venv\Scripts\python.exe gui_app.py
echo ========================================
pause
