# PowerShell Script to Execute the CCTV Processing Pipeline on Windows
# Ensure we run in the directory where the script is located
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Define mapping from video filename to camera identifier
$CamMapping = @{
    "CAM 1.mp4" = "CAM_ENTRY_01"
    "CAM 2.mp4" = "CAM_FLOOR_01"
    "CAM 3.mp4" = "CAM_BILLING_01"
    "CAM 4.mp4" = "CAM_FLOOR_01"
    "CAM 5.mp4" = "CAM_FLOOR_01"
}

# Source Dataset directory containing CCTV clips
$DatasetDir = Join-Path $ScriptDir "..\dataset\CCTV Footage"

# Check if dataset directory exists
if (-not (Test-Path $DatasetDir)) {
    Write-Host "[WARNING] Dataset directory not found at: $DatasetDir" -ForegroundColor Yellow
    # Attempt sibling layout path fallback
    $DatasetDir = Join-Path $ScriptDir "..\..\dataset\CCTV Footage"
    if (-not (Test-Path $DatasetDir)) {
        Write-Host "[ERROR] Could not resolve dataset directory. Please verify that 'dataset\CCTV Footage' exists." -ForegroundColor Red
        Exit
    }
}

# Clear or initialize the shared events log
$EventsFile = Join-Path $ScriptDir "events.jsonl"
Clear-Content -Path $EventsFile -ErrorAction SilentlyContinue
New-Item -ItemType File -Path $EventsFile -Force | Out-Null

# Clean up re-id persisted gallery for a fresh session run
$GalleryFile = Join-Path $ScriptDir "reid_gallery.json"
Remove-Item -Path $GalleryFile -ErrorAction SilentlyContinue

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "Starting Store Intelligence CCTV Processing Batch Pipeline" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "Searching for video files in: $DatasetDir" -ForegroundColor Cyan

$Videos = Get-ChildItem -Path $DatasetDir -Filter *.mp4

if ($Videos.Count -eq 0) {
    Write-Host "[WARNING] No MP4 video clips found in $DatasetDir." -ForegroundColor Yellow
    Exit
}

Write-Host "Found $($Videos.Count) video files to process." -ForegroundColor Cyan

$Idx = 1
foreach ($Video in $Videos) {
    $Basename = $Video.Name
    $CamId = $CamMapping[$Basename]
    if ($null -eq $CamId) {
        $CamId = "CAM_FLOOR_01" # Default fallback
    }

    Write-Host "`n[$Idx / $($Videos.Count)] Processing $Basename as $CamId..." -ForegroundColor Cyan
    Write-Host "----------------------------------------------------------"
    
    # Run the Python process
    python detect.py "$($Video.FullName)" "$CamId"
    
    $Idx++
}

Write-Host "`n==========================================================" -ForegroundColor Green
Write-Host "Pipeline completed! Events successfully saved to: $EventsFile" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
