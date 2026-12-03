@echo off
setlocal EnableExtensions
REM Compila detectar_folhas (Ninja + MSVC cl) com OpenCV local em src\opencv
REM Uso: src\compilar.bat

cd /d "%~dp0"
set "SRC_DIR=%CD%"
set "CPP_DIR=%SRC_DIR%\cpp"
set "OPENCV_DIR=%SRC_DIR%\opencv\build"
set "BUILD_DIR=%CPP_DIR%\build"

if not exist "%OPENCV_DIR%\OpenCVConfig.cmake" (
  echo [ERRO] OpenCVConfig.cmake nao encontrado em:
  echo   %OPENCV_DIR%
  exit /b 1
)
if not exist "%CPP_DIR%\CMakeLists.txt" (
  echo [ERRO] CMakeLists.txt nao encontrado em %CPP_DIR%
  exit /b 1
)

REM --- Sempre carregar vcvars64 (garante INCLUDE do Windows SDK / float.h) ---
set "VCVARS="
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
  for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
  )
)
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" (
  set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
  set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
)

if not defined VCVARS (
  echo [ERRO] vcvars64.bat nao encontrado. Instale Visual Studio com workload C++.
  exit /b 1
)

echo [info] Carregando: %VCVARS%
call "%VCVARS%"
if errorlevel 1 (
  echo [ERRO] Falha ao executar vcvars64.bat
  exit /b 1
)

where cl >nul 2>&1
if errorlevel 1 (
  echo [ERRO] cl.exe nao esta no PATH apos vcvars64.
  exit /b 1
)
where rc >nul 2>&1
if errorlevel 1 (
  echo [ERRO] rc.exe nao encontrado. Instale o Windows SDK ^(ex.: 10.0.26100^).
  exit /b 1
)
where cmake >nul 2>&1
if errorlevel 1 (
  echo [ERRO] cmake nao encontrado no PATH.
  exit /b 1
)
where ninja >nul 2>&1
if errorlevel 1 (
  echo [ERRO] ninja nao encontrado no PATH ^(ex.: MinGW ninja.exe^).
  exit /b 1
)

echo [info] OpenCV_DIR=%OPENCV_DIR%
echo [info] Configurando CMake ^(Ninja + cl, Release^)...
cmake -S "%CPP_DIR%" -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl -DOpenCV_DIR="%OPENCV_DIR%"
if errorlevel 1 (
  echo [ERRO] cmake configure falhou
  exit /b 1
)

echo [info] Compilando...
cmake --build "%BUILD_DIR%" --config Release
if errorlevel 1 (
  echo [ERRO] cmake build falhou
  exit /b 1
)

REM CMake POST_BUILD ja copia; reforco explicito para src\
if exist "%BUILD_DIR%\detectar_folhas.exe" (
  copy /Y "%BUILD_DIR%\detectar_folhas.exe" "%SRC_DIR%\detectar_folhas.exe" >nul
)
if exist "%OPENCV_DIR%\x64\vc16\bin\opencv_world4140.dll" (
  copy /Y "%OPENCV_DIR%\x64\vc16\bin\opencv_world4140.dll" "%SRC_DIR%\opencv_world4140.dll" >nul
)
if exist "%OPENCV_DIR%\x64\vc16\bin\opencv_world4140d.dll" (
  copy /Y "%OPENCV_DIR%\x64\vc16\bin\opencv_world4140d.dll" "%SRC_DIR%\opencv_world4140d.dll" >nul
)

if not exist "%SRC_DIR%\detectar_folhas.exe" (
  echo [ERRO] detectar_folhas.exe nao apareceu em src\
  exit /b 1
)

echo.
echo [OK] Build concluido.
echo   Executavel: %SRC_DIR%\detectar_folhas.exe
echo   Ex.: detectar_folhas.exe ..\images\IMG_20230504_090748.bmp ..\models\best.onnx
exit /b 0
