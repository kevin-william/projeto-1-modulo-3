param(
    [ValidateRange(1024, 65534)]
    [int]$Porta = 2024
)

$ErrorActionPreference = 'Stop'
$projeto = Split-Path -Parent $PSScriptRoot
$pythonDoProjeto = Join-Path $projeto '.venv/Scripts/python.exe'
$cli = Join-Path $projeto '.venv/Scripts/langgraph.exe'
if (!(Test-Path -LiteralPath $cli -PathType Leaf)) {
    throw 'Instale langgraph-cli[inmem] na venv do projeto.'
}

& $pythonDoProjeto -m pip check
if ($LASTEXITCODE -ne 0) {
    throw 'As dependências do Agent Server estão incompatíveis.'
}

Push-Location -LiteralPath $projeto
try {
    & $cli dev --no-reload --no-browser --host 127.0.0.1 --port $Porta
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
