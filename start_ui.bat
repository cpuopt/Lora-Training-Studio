@echo off
setlocal
call "%~dp0training-ui\start_training_ui_anima.bat" %*
exit /b %errorlevel%
