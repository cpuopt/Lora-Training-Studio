@echo off
setlocal
node "%~dp0..\..\training-ui\scripts\manage-environment.js" moss %*
exit /b %errorlevel%
