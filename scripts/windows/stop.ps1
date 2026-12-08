<#
.SYNOPSIS
  Stop everything: the project's Python services (simulation, workers, dashboard) that may still be
  running from an earlier start.ps1, then the Docker services (Kafka, PostgreSQL).
  Data is kept in Docker volumes.

  -KeepDocker  stop only the Python services (use this before starting again).
#>
param([switch]$KeepDocker, [int]$DashboardPort = 5000)
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

# This project's services, matched by their module names (python -m scripts.run_stack / workers.<name>).
$workers = "sensor_persistence|energy_processor|record_persistence|external_data_publisher|prediction_service|" +
           "optimization_service|security_service|agent_service|simulation_manager|sensor_publisher|topic_monitor"
$pattern = "-m\s+(scripts\.run_stack|workers\.($workers))\b"
$ids = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
         Where-Object { $_.CommandLine -match $pattern } | ForEach-Object { $_.ProcessId })
# The dashboard (python app.py): the Python process listening on the dashboard port.
$ids += @(Get-NetTCPConnection -LocalPort $DashboardPort -State Listen -ErrorAction SilentlyContinue |
          ForEach-Object { Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue } |
          Where-Object { $_.ProcessName -eq "python" } | ForEach-Object { $_.Id })

$ids = $ids | Sort-Object -Unique
if ($ids) {
    foreach ($id in $ids) {
        $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId = $id").CommandLine
        Write-Host ("stopping {0,6}  {1}" -f $id, ($cmd -replace '^.*python(\.exe)?"?\s*', ''))
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
    }
} else {
    Write-Host "no project Python services running"
}

if (-not $KeepDocker) {
    docker compose -f docker/docker-compose.yml --env-file .env stop
}
