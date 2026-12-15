"""Preparacao idempotente do ambiente Python, dependencias e banco SQLite."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

RAIZ_DO_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_DO_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_DO_PROJETO))

VERSAO_PYTHON_SUPORTADA = (3, 12)
ARQUIVO_LOCK_PADRAO = "requirements.lock.txt"
ARQUIVO_REQUISITOS_PADRAO = "requirements.txt"

ExecutorDeComando = Callable[[Sequence[str], Path], subprocess.CompletedProcess[str]]


class ErroDePreparacaoDoAmbiente(RuntimeError):
    """Erro acionavel quando uma etapa da preparacao do ambiente falha."""


@dataclass(frozen=True)
class ResultadoDaPreparacaoDoAmbiente:
    """Resumo estruturado da execucao de preparo do ambiente local."""

    caminho_venv: Path
    python_do_venv: Path
    venv_criado: bool
    arquivo_dependencias: Path
    dependencias_instaladas: bool
    arquivo_env_criado: bool
    caminho_banco: Path
    mensagens: list[str] = field(default_factory=list)


def obter_executavel_python_do_venv(caminho_venv: Path) -> Path:
    """Resolve o caminho do executavel Python dentro do ambiente virtual."""
    candidato_windows = caminho_venv / "Scripts" / "python.exe"
    if candidato_windows.exists() or sys.platform.startswith("win"):
        return candidato_windows
    return caminho_venv / "bin" / "python"


def validar_versao_python(
    versao_atual: tuple[int, int] | None = None,
    versao_suportada: tuple[int, int] = VERSAO_PYTHON_SUPORTADA,
) -> None:
    """Garante compatibilidade com a versao principal/secundaria do Python suportada."""
    atual = versao_atual or (sys.version_info.major, sys.version_info.minor)
    if atual != versao_suportada:
        raise ErroDePreparacaoDoAmbiente(
            f"Python {atual[0]}.{atual[1]} nao corresponde a versao suportada "
            f"({versao_suportada[0]}.{versao_suportada[1]}). "
            "Instale Python 3.12 ou execute novamente com --ignorar-versao-python."
        )


def executar_comando_padrao(
    comando: Sequence[str], diretorio_de_trabalho: Path
) -> subprocess.CompletedProcess[str]:
    """Executa um subprocesso capturando stdout e stderr como texto."""
    return subprocess.run(
        list(comando),
        cwd=str(diretorio_de_trabalho),
        capture_output=True,
        text=True,
        check=False,
    )


def criar_ou_reutilizar_venv(
    caminho_venv: Path,
    criador_venv: Callable[[Path], None] | None = None,
) -> tuple[Path, bool]:
    """Cria o ambiente virtual somente se ainda nao existir, preservando instalacoes validas."""
    python_do_venv = obter_executavel_python_do_venv(caminho_venv)
    if python_do_venv.is_file():
        return python_do_venv, False

    caminho_venv.parent.mkdir(parents=True, exist_ok=True)
    if criador_venv is not None:
        criador_venv(caminho_venv)
    else:
        venv.EnvBuilder(with_pip=True).create(str(caminho_venv))

    if not python_do_venv.is_file():
        raise ErroDePreparacaoDoAmbiente(
            f"Ambiente virtual criado em '{caminho_venv}', mas o executavel '{python_do_venv}' "
            "nao foi encontrado."
        )
    return python_do_venv, True


def garantir_arquivo_env(raiz_do_projeto: Path) -> bool:
    """Cria `.env` a partir de `.env.example` apenas se `.env` ainda nao existir."""
    caminho_env = raiz_do_projeto / ".env"
    caminho_exemplo = raiz_do_projeto / ".env.example"
    if caminho_env.exists():
        return False
    if not caminho_exemplo.is_file():
        raise ErroDePreparacaoDoAmbiente(
            f"Arquivo modelo '{caminho_exemplo}' ausente; nao foi possivel criar '.env'."
        )
    shutil.copy2(caminho_exemplo, caminho_env)
    return True


def instalar_dependencias(
    python_do_venv: Path,
    arquivo_dependencias: Path,
    raiz_do_projeto: Path,
    executor: ExecutorDeComando = executar_comando_padrao,
) -> None:
    """Instala dependencias a partir do lock ou requirements com diagnostico acionavel."""
    if not arquivo_dependencias.is_file():
        raise ErroDePreparacaoDoAmbiente(
            f"Arquivo de dependencias nao encontrado: '{arquivo_dependencias}'."
        )
    comando = [
        str(python_do_venv),
        "-m",
        "pip",
        "install",
        "-r",
        str(arquivo_dependencias),
    ]
    resultado = executor(comando, raiz_do_projeto)
    if resultado.returncode != 0:
        detalhe = (resultado.stderr or resultado.stdout or "").strip()
        ultima_linha = detalhe.splitlines()[-1] if detalhe else "sem detalhes adicionais"
        raise ErroDePreparacaoDoAmbiente(
            f"Falha ao instalar dependencias de '{arquivo_dependencias.name}' "
            f"(codigo {resultado.returncode}): {ultima_linha}. "
            "Verifique conectividade, indice de pacotes e permissoes e execute novamente."
        )


def preparar_ambiente(
    raiz_do_projeto: Path = RAIZ_DO_PROJETO,
    caminho_venv: Path | None = None,
    arquivo_dependencias: Path | None = None,
    caminho_banco: Path | None = None,
    pular_instalacao: bool = False,
    ignorar_versao_python: bool = False,
    versao_python_atual: tuple[int, int] | None = None,
    executor: ExecutorDeComando = executar_comando_padrao,
    criador_venv: Callable[[Path], None] | None = None,
) -> ResultadoDaPreparacaoDoAmbiente:
    """Executa preparo idempotente do ambiente virtual, dependencias, `.env` e SQLite."""
    raiz = Path(raiz_do_projeto).resolve()
    if not ignorar_versao_python:
        validar_versao_python(versao_python_atual)

    mensagens: list[str] = []
    alvo_venv = (
        Path(caminho_venv)
        if caminho_venv is not None
        else raiz / ".venv"
    )
    python_do_venv, venv_criado = criar_ou_reutilizar_venv(
        alvo_venv, criador_venv=criador_venv
    )
    mensagens.append(
        f"Ambiente virtual criado em '{alvo_venv}'."
        if venv_criado
        else f"Ambiente virtual reutilizado em '{alvo_venv}'."
    )

    if arquivo_dependencias is not None:
        alvo_dependencias = Path(arquivo_dependencias)
    else:
        lock_padrao = raiz / ARQUIVO_LOCK_PADRAO
        alvo_dependencias = (
            lock_padrao if lock_padrao.is_file() else raiz / ARQUIVO_REQUISITOS_PADRAO
        )

    dependencias_instaladas = False
    if not pular_instalacao:
        instalar_dependencias(
            python_do_venv=python_do_venv,
            arquivo_dependencias=alvo_dependencias,
            raiz_do_projeto=raiz,
            executor=executor,
        )
        dependencias_instaladas = True
        mensagens.append(f"Dependencias sincronizadas a partir de '{alvo_dependencias.name}'.")
    else:
        mensagens.append("Instalacao de dependencias pulada por parametro (--pular-instalacao).")

    env_criado = garantir_arquivo_env(raiz)
    mensagens.append(
        "Arquivo '.env' criado a partir de '.env.example'."
        if env_criado
        else "Arquivo '.env' existente preservado."
    )

    try:
        from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
        from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados
    except ModuleNotFoundError:
        # O interpretador inicial pode ser um Python limpo; as dependencias ja
        # foram instaladas no venv, que deve finalizar a preparacao.
        if Path(sys.executable).resolve() == python_do_venv.resolve():
            raise ErroDePreparacaoDoAmbiente(
                "Dependencias ausentes no ambiente virtual; execute a preparacao sem --pular-instalacao."
            )
        comando = [str(python_do_venv), str(RAIZ_DO_PROJETO / "scripts/preparar_ambiente.py"),
                   "--caminho-venv", str(alvo_venv), "--pular-instalacao"]
        if caminho_banco is not None:
            comando.extend(["--caminho-banco", str(caminho_banco)])
        if ignorar_versao_python:
            comando.append("--ignorar-versao-python")
        resultado = subprocess.run(comando, cwd=str(raiz), capture_output=True, text=True)
        if resultado.returncode != 0:
            raise ErroDePreparacaoDoAmbiente(
                "Falha ao finalizar preparacao no ambiente virtual: " + (resultado.stderr or "erro desconhecido")
            )
        # O caminho padrao e lido pelo processo filho, a partir do .env.
        banco_linha = next((linha for linha in resultado.stdout.splitlines()
                            if "Banco SQLite preparado de forma idempotente em '" in linha), None)
        if banco_linha is None:
            raise ErroDePreparacaoDoAmbiente("O ambiente virtual nao informou o banco preparado.")
        banco_pronto = Path(banco_linha.split(" em '", 1)[1].rsplit("'.", 1)[0])
        return ResultadoDaPreparacaoDoAmbiente(alvo_venv, python_do_venv, venv_criado,
            alvo_dependencias, dependencias_instaladas, env_criado, banco_pronto, mensagens + [banco_linha])

    alvo_banco = caminho_banco
    if alvo_banco is None:
        configuracao = carregar_configuracao_do_sistema(carregar_arquivo_env=True)
        alvo_banco = configuracao.caminho_do_banco_de_dados_sqlite
        if not alvo_banco.is_absolute():
            alvo_banco = raiz / alvo_banco

    banco_pronto = inicializar_banco_de_dados(alvo_banco)
    mensagens.append(f"Banco SQLite preparado de forma idempotente em '{banco_pronto}'.")

    return ResultadoDaPreparacaoDoAmbiente(
        caminho_venv=alvo_venv,
        python_do_venv=python_do_venv,
        venv_criado=venv_criado,
        arquivo_dependencias=alvo_dependencias,
        dependencias_instaladas=dependencias_instaladas,
        arquivo_env_criado=env_criado,
        caminho_banco=banco_pronto,
        mensagens=mensagens,
    )


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepara ambiente virtual, dependencias reproduziveis, .env e banco SQLite."
    )
    parser.add_argument(
        "--caminho-venv",
        type=Path,
        default=None,
        help="Diretorio do ambiente virtual (padrao: .venv na raiz do projeto).",
    )
    parser.add_argument(
        "--arquivo-dependencias",
        type=Path,
        default=None,
        help="Arquivo de lock ou requirements (padrao: requirements.lock.txt).",
    )
    parser.add_argument(
        "--sem-lock",
        action="store_true",
        help="Usa requirements.txt em vez de requirements.lock.txt (util fora do Windows/Python 3.12).",
    )
    parser.add_argument(
        "--caminho-banco",
        type=Path,
        default=None,
        help="Caminho alternativo para o banco SQLite.",
    )
    parser.add_argument(
        "--pular-instalacao",
        action="store_true",
        help="Pula `pip install` e executa apenas validacao de venv, .env e banco.",
    )
    parser.add_argument(
        "--ignorar-versao-python",
        action="store_true",
        help="Permite executar fora do Python 3.12 (por sua conta e risco).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    arquivo_deps = args.arquivo_dependencias
    if arquivo_deps is None and args.sem_lock:
        arquivo_deps = RAIZ_DO_PROJETO / ARQUIVO_REQUISITOS_PADRAO
    try:
        resultado = preparar_ambiente(
            raiz_do_projeto=RAIZ_DO_PROJETO,
            caminho_venv=args.caminho_venv,
            arquivo_dependencias=arquivo_deps,
            caminho_banco=args.caminho_banco,
            pular_instalacao=args.pular_instalacao,
            ignorar_versao_python=args.ignorar_versao_python,
        )
    except ErroDePreparacaoDoAmbiente as erro:
        print(f"Erro na preparacao do ambiente: {erro}", file=sys.stderr)
        return 1

    for mensagem in resultado.mensagens:
        print(f"[OK] {mensagem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
