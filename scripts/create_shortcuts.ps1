# Creates "Subtitle Translator" shortcuts on your Desktop and in the Start menu.
# They start the app without a terminal window (via the project's pythonw.exe).
# Run again if you move the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\create_shortcuts.ps1
# To remove them, just delete the two "Subtitle Translator" shortcuts.

$root = Split-Path -Parent $PSScriptRoot
$target = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $target)) {
    Write-Error "Missing $target - set up the .venv first (README.md, Setup)."
    exit 1
}
$icon = Join-Path $root "assets\icon.ico"
$shell = New-Object -ComObject WScript.Shell
foreach ($dir in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "Subtitle Translator.lnk"))
    $lnk.TargetPath = $target
    $lnk.Arguments = '"' + (Join-Path $root "run.py") + '"'
    $lnk.WorkingDirectory = $root
    if (Test-Path $icon) { $lnk.IconLocation = "$icon,0" }
    $lnk.Description = "Translate burnt-in Chinese subtitles on screen"
    $lnk.Save()
    "created $($lnk.FullName)"
}
