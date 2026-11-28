$ErrorActionPreference = 'Continue'
$moduleRoot = $PSScriptRoot
$pythonPath = Join-Path $moduleRoot '.venv/Scripts/python.exe'
$outputPath = Join-Path $moduleRoot 'data/prepared_development'
$datasetPath = Join-Path (Split-Path $moduleRoot -Parent) 'signdataset/lsa64_raw/all'
$statusPath = Join-Path $outputPath 'job_status.json'
$startedAt = [DateTime]::UtcNow.ToString('o')

# Refuse to overwrite job status if another extraction owns the output log.
$extractionLogPath = Join-Path $outputPath 'extraction.log'
if (Test-Path -LiteralPath $extractionLogPath) {
    try {
        $probeStream = [System.IO.File]::Open($extractionLogPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        $probeStream.Dispose()
    } catch {
        Write-Error 'The extraction log is already in use. The existing job status was preserved.'
        exit 1
    }
}

function Write-JobStatus([string] $state, [int] $code) {
    $payload = @{
        state = $state
        process_id = $PID
        started_utc = $startedAt
        updated_utc = [DateTime]::UtcNow.ToString('o')
        exit_code = $code
    } | ConvertTo-Json
    $temporaryPath = "$statusPath.tmp"
    Set-Content -LiteralPath $temporaryPath -Value $payload -Encoding UTF8
    Move-Item -LiteralPath $temporaryPath -Destination $statusPath -Force
}

Write-JobStatus 'extracting' 0
$LASTEXITCODE = $null
& $pythonPath -u (Join-Path $moduleRoot 'prepare_dataset.py') --dataset $datasetPath --full 1> (Join-Path $outputPath 'extraction.log') 2> (Join-Path $outputPath 'extraction-errors.log')
$resultCode = $LASTEXITCODE
if ($null -eq $resultCode) { $resultCode = 1 }
if ($resultCode -ne 0) {
    Write-JobStatus 'extraction_failed' $resultCode
    exit $resultCode
}
Write-JobStatus 'auditing' 0
& $pythonPath (Join-Path $moduleRoot 'audit_preparation.py') 1> (Join-Path $outputPath 'audit.log') 2> (Join-Path $outputPath 'audit-errors.log')
$resultCode = $LASTEXITCODE
if ($resultCode -ne 0) {
    Write-JobStatus 'audit_failed' $resultCode
    exit $resultCode
}
Write-JobStatus 'complete' 0
