@echo off
REM Start the headband clamping-force GUI (needs Python 3.11+ from python.org)
cd /d "%~dp0"
python -c "import numpy, scipy, matplotlib, gmsh" 2>nul || python -m pip install numpy scipy matplotlib gmsh
start "" pythonw clamp_gui.py
