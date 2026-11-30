$ErrorActionPreference = 'Stop'
$sourceRoot = $PSScriptRoot
$outputRoot = Split-Path -Parent $sourceRoot
function Invoke-Tool([string]$Tool, [string[]]$Arguments) {
  & $Tool @Arguments
  if ($LASTEXITCODE -ne 0) { throw "$Tool failed with exit code $LASTEXITCODE" }
}
Push-Location $sourceRoot
try {
  Invoke-Tool 'xelatex' @('-interaction=nonstopmode','-halt-on-error','main.tex')
  $aux = if (Test-Path 'main.aux') { Get-Content 'main.aux' -Raw } else { '' }
  if ($aux.Contains('\bibstyle{') -and $aux.Contains('\citation{')) { Invoke-Tool 'bibtex' @('main') }
  Invoke-Tool 'xelatex' @('-interaction=nonstopmode','-halt-on-error','main.tex')
  Invoke-Tool 'xelatex' @('-interaction=nonstopmode','-halt-on-error','main.tex')
  Copy-Item -LiteralPath 'main.pdf' -Destination (Join-Path $outputRoot 'DeMe_CjC_SingleColumn.pdf') -Force
  Write-Host 'BUILD_SUCCESS'
} finally { Pop-Location }
