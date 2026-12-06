$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$path = Join-Path $root 'docs\文本分类实验报告.docx'
$output = Join-Path $root 'artifacts\a10_report_render'
New-Item -ItemType Directory -Path $output -Force | Out-Null
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($path)
    $document.Repaginate()
    $pages = $document.ComputeStatistics(2)
    if ($pages -gt 5) { throw "Report exceeds five pages: $pages" }
    $document.Save()
    $pdf = Join-Path $output 'a10_report.pdf'
    $document.ExportAsFixedFormat($pdf, 17)
    Write-Output "Word pages: $pages"
    Write-Output "PDF: $pdf"
} finally {
    if ($null -ne $document) { $document.Close(0) }
    if ($null -ne $word) { $word.Quit() }
}
