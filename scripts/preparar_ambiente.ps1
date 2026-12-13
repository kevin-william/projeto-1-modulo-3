<#
.SYNOPSIS
    Prepara o ambiente virtual Python 3.12, instala dependencias reproduziveis,
    cria .env se ausente e inicializa o banco SQLite de forma idempotente.
.EXAMPLE
    .\scripts\preparar_ambiente.ps1
.EXAMPLE
    .\scripts\preparar_ambiente.ps1 --pular-instalacao
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Argumentos
)

$ErrorActionPreference = "Stop"
$RaizDoProjeto = Split-Path -Parent $PSScriptRoot
$ScriptPython = Join-Path $PSScriptRoot "preparar_ambiente.py"
$PythonDoVenv = Join-Path $RaizDoProjeto ".venv\Scripts\python.exe"

if (Test-Path $PythonDoVenv) {
    & $PythonDoVenv $ScriptPython @Argumentos
    exit $LASTEXITCODE
}

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 $ScriptPython @Argumentos
    exit $LASTEXITCODE
}

if (Get-Command python -ErrorAction SilentlyContinue) {
    & python $ScriptPython @Argumentos
    exit $LASTEXITCODE
}

Write-Error "Python 3.12 nao encontrado no PATH. Instale Python 3.12 para preparar o ambiente."
exit 1
