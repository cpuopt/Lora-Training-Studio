@echo off
setlocal
node "%~dp0..\..\training-ui\scripts\manage-environment.js" anima-lumina %*
exit /b %errorlevel%
