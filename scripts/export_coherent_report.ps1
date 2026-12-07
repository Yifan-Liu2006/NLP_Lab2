$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$reportName = -join ([char[]]@(25991,26412,20998,31867,23454,39564,25253,21578))
$path = Join-Path (Join-Path $root 'docs') ($reportName + '.docx')
$output = Join-Path $root 'artifacts\report_restructure'
New-Item -ItemType Directory -Path $output -Force | Out-Null
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($path, $false, $true)
    $document.Repaginate()
    $pages = $document.ComputeStatistics(2)
    if ($pages -gt 5) { throw "Report exceeds five pages: $pages" }
    $document.ExportAsFixedFormat((Join-Path $output 'final.pdf'), 17)
    Write-Output "Word pages: $pages"
} finally {
    if ($null -ne $document) { $document.Close(0) }
    if ($null -ne $word) { $word.Quit() }
}
