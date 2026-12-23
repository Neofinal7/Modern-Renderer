param(
    [string]$ExePath = "build/vs2026/Release/ModernRenderer.exe",
    [int]$Warmup = 15,
    [int]$Frames = 135
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ExePath)) {
    throw "Executable not found at '$ExePath'. Build Release first: cmake --build --preset vs2026-release"
}

$resolvedExe = (Resolve-Path $ExePath).Path

function Invoke-PerfCase {
    param(
        [string]$Label,
        [string[]]$ExtraArgs
    )

    Write-Host ">>> Running: $Label" -ForegroundColor Cyan
    $allArgs = @("--perf-report", "--no-vsync", "--no-overlay", "--warmup", "$Warmup", "--frames", "$Frames") + $ExtraArgs
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $resolvedExe
    $psi.Arguments = ($allArgs -join " ")
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $false

    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdout = $proc.StandardOutput.ReadToEnd()
    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()

    if ($proc.ExitCode -ne 0) {
        Write-Host $stderr -ForegroundColor Red
        throw "Benchmark case '$Label' failed with exit code $($proc.ExitCode)"
    }

    Write-Host $stdout
}

Write-Host "============================================================"
Write-Host "ModernRenderer: EternaPoly vs LOD 0 Meshlet Performance Suite"
Write-Host "Warmup: $Warmup frames | Total Frames: $Frames (Samples: $($Frames - $Warmup))"
Write-Host "============================================================`n"

# 1. Bistro 720p
Invoke-PerfCase -Label "Bistro 720p - EternaPoly (HZB+SW, Err<=1.0px)" -ExtraArgs @()
Invoke-PerfCase -Label "Bistro 720p - EternaPoly (HZB+HW only, --no-sw-raster)" -ExtraArgs @("--no-sw-raster")
Invoke-PerfCase -Label "Bistro 720p - LOD 0 Meshlet (--lod0)" -ExtraArgs @("--lod0")

# 2. Bistro 1080p
Invoke-PerfCase -Label "Bistro 1080p - EternaPoly (HZB+SW, Err<=1.0px)" -ExtraArgs @("--width", "1920", "--height", "1080")
Invoke-PerfCase -Label "Bistro 1080p - LOD 0 Meshlet (--lod0)" -ExtraArgs @("--lod0", "--width", "1920", "--height", "1080")

# 3. Bistro Stress Grid 2x2 (16.84M source tris)
Invoke-PerfCase -Label "Bistro 2x2 (16.8M tris) 720p - EternaPoly" -ExtraArgs @("--stress-grid", "2")
Invoke-PerfCase -Label "Bistro 2x2 (16.8M tris) 720p - LOD 0 Meshlet (--lod0)" -ExtraArgs @("--lod0", "--stress-grid", "2")

# 4. Bistro Stress Grid 3x3 (37.88M source tris)
Invoke-PerfCase -Label "Bistro 3x3 (37.9M tris) 720p - EternaPoly" -ExtraArgs @("--stress-grid", "3")
Invoke-PerfCase -Label "Bistro 3x3 (37.9M tris) 720p - LOD 0 Meshlet (--lod0)" -ExtraArgs @("--lod0", "--stress-grid", "3")

# 5. Procedural Icosphere Subdiv 8 (~1.31M tris)
Invoke-PerfCase -Label "Procedural Icosphere Subdiv 8 (1.31M tris) 720p - EternaPoly" -ExtraArgs @("--procedural", "--procedural-subdiv", "8")
Invoke-PerfCase -Label "Procedural Icosphere Subdiv 8 (1.31M tris) 720p - LOD 0 Meshlet (--lod0)" -ExtraArgs @("--lod0", "--procedural", "--procedural-subdiv", "8")
