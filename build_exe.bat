@echo off
REM Build a single ClampTool.exe with PyInstaller (run once on a PC with Python 3.11+)
cd /d "%~dp0"
python -m pip install --upgrade numpy scipy matplotlib gmsh pyinstaller
REM gmsh is a DLL loaded by ctypes: find it and put it next to the program inside the exe
for /f "delims=" %%i in ('python -c "import gmsh; print(gmsh.libpath)"') do set GMSHLIB=%%i
echo gmsh library: %GMSHLIB%
python -m PyInstaller --noconfirm --onefile --windowed --name ClampTool ^
  --add-binary "%GMSHLIB%;." --collect-submodules fem3d ^
  --exclude-module pytest --exclude-module openpyxl --exclude-module meshio ^
  clamp_gui.py
echo.
echo Output: %~dp0dist\ClampTool.exe
pause
