$moduleRoot = $PSScriptRoot
& (Join-Path $moduleRoot '.venv/Scripts/python.exe') (Join-Path $moduleRoot 'api.py') --host 0.0.0.0 --port 5001
exit $LASTEXITCODE
