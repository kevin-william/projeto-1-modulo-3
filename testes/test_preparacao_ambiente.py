"""Testes unitarios e de regressao para preparacao reproduzivel do ambiente (T01)."""

from __future__ import annotations

import re
import json
import subprocess
from pathlib import Path

import pytest

from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from scripts.preparar_ambiente import (
    ARQUIVO_LOCK_PADRAO,
    ARQUIVO_REQUISITOS_PADRAO,
    ErroDePreparacaoDoAmbiente,
    main,
    obter_executavel_python_do_venv,
    preparar_ambiente,
    validar_versao_python,
)

RAIZ_DO_PROJETO = Path(__file__).resolve().parent.parent


def test_cli_inicia_sem_pacotes_de_terceiros() -> None:
    import sys
    resultado = subprocess.run(
        [sys.executable, "-S", str(RAIZ_DO_PROJETO / "scripts/preparar_ambiente.py"), "--help"],
        capture_output=True, text=True,
    )
    assert resultado.returncode == 0, resultado.stderr


def _criar_venv_simulado(caminho_venv: Path) -> None:
    executavel = obter_executavel_python_do_venv(caminho_venv)
    executavel.parent.mkdir(parents=True, exist_ok=True)
    executavel.write_text("# python simulado", encoding="utf-8")


def test_lock_cobre_todas_as_dependencias_diretas_e_fixa_versoes() -> None:
    caminho_req = RAIZ_DO_PROJETO / ARQUIVO_REQUISITOS_PADRAO
    caminho_lock = RAIZ_DO_PROJETO / ARQUIVO_LOCK_PADRAO
    assert caminho_req.is_file()
    assert caminho_lock.is_file()

    def extrair_nomes(caminho: Path) -> dict[str, str]:
        pacotes: dict[str, str] = {}
        for linha in caminho.read_text(encoding="utf-8-sig").splitlines():
            limpa = linha.strip()
            if not limpa or limpa.startswith("#") or limpa.startswith("--"):
                continue
            correspondencia = re.match(r"^([A-Za-z0-9_.-]+)\s*(==|>=|<=|<|>|~=|!=)(.+)$", limpa)
            assert correspondencia is not None, f"Linha de dependencia invalida: {limpa}"
            nome_normalizado = correspondencia.group(1).lower().replace("_", "-")
            pacotes[nome_normalizado] = correspondencia.group(2)
        return pacotes

    diretas = extrair_nomes(caminho_req)
    travadas = extrair_nomes(caminho_lock)

    assert diretas, "requirements.txt nao pode estar vazio"
    assert travadas, "requirements.lock.txt nao pode estar vazio"
    assert all(operador == "==" for operador in travadas.values())
    faltantes = sorted(set(diretas) - set(travadas))
    assert not faltantes, f"Dependencias diretas ausentes no lock: {faltantes}"


def test_manifesto_do_agent_server_instala_dependencias_da_raiz():
    manifesto = json.loads((RAIZ_DO_PROJETO / "langgraph.json").read_text(encoding="utf-8"))
    dependencias_locais = [
        RAIZ_DO_PROJETO / dependencia
        for dependencia in manifesto["dependencies"]
        if dependencia.startswith(".")
    ]
    assert RAIZ_DO_PROJETO in dependencias_locais
    assert all(diretorio.is_dir() for diretorio in dependencias_locais)
    modulo, _ = manifesto["graphs"]["supervisor_documental"].split(":", 1)
    assert (RAIZ_DO_PROJETO / modulo).is_file()


def test_preparacao_em_ambiente_limpo_e_repeticao_preserva_banco_e_env(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text(
        "MODO_DE_EXECUCAO_DO_MODELO=simulado\n", encoding="utf-8"
    )
    (tmp_path / ARQUIVO_LOCK_PADRAO).write_text("pytest==9.2.0\n", encoding="utf-8")
    caminho_venv = tmp_path / ".venv"
    caminho_banco = tmp_path / "dados" / "banco_teste.sqlite3"
    comandos_executados: list[list[str]] = []

    def executor_sucesso(comando, diretorio):
        comandos_executados.append(list(comando))
        return subprocess.CompletedProcess(comando, 0, stdout="ok", stderr="")

    resultado_inicial = preparar_ambiente(
        raiz_do_projeto=tmp_path,
        caminho_venv=caminho_venv,
        caminho_banco=caminho_banco,
        versao_python_atual=(3, 12),
        executor=executor_sucesso,
        criador_venv=_criar_venv_simulado,
    )

    assert resultado_inicial.venv_criado is True
    assert resultado_inicial.dependencias_instaladas is True
    assert resultado_inicial.arquivo_env_criado is True
    assert resultado_inicial.caminho_banco == caminho_banco
    assert caminho_banco.is_file()
    assert len(comandos_executados) == 1
    assert comandos_executados[0][-1].endswith(ARQUIVO_LOCK_PADRAO)

    # Personaliza .env e grava uma sessao no SQLite para validar preservacao na reexecucao
    (tmp_path / ".env").write_text(
        "MODO_DE_EXECUCAO_DO_MODELO=simulado\nOPENCODE_GO_API_KEY=segredo-local\n",
        encoding="utf-8",
    )
    repositorio = RepositorioDeSessoesSqlite(caminho_banco)
    repositorio.registrar_turno(
        "perfil_sintetico_ana",
        "streamlit:simulado:sessao_preservada",
        "turno_1",
        [
            MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo="Pergunta preservada"),
            MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo="Resposta preservada"),
        ],
    )

    resultado_repetido = preparar_ambiente(
        raiz_do_projeto=tmp_path,
        caminho_venv=caminho_venv,
        caminho_banco=caminho_banco,
        versao_python_atual=(3, 12),
        executor=executor_sucesso,
        criador_venv=_criar_venv_simulado,
    )

    assert resultado_repetido.venv_criado is False
    assert resultado_repetido.arquivo_env_criado is False
    assert "segredo-local" in (tmp_path / ".env").read_text(encoding="utf-8")
    mensagens = repositorio.listar_mensagens(
        "perfil_sintetico_ana", "streamlit:simulado:sessao_preservada"
    )
    assert [m.conteudo for m in mensagens] == ["Pergunta preservada", "Resposta preservada"]


def test_preparacao_falha_com_diagnostico_quando_instalacao_retorna_erro(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("MODO_DE_EXECUCAO_DO_MODELO=simulado\n", encoding="utf-8")
    (tmp_path / ARQUIVO_LOCK_PADRAO).write_text("pacote-inexistente==0.0.1\n", encoding="utf-8")

    def executor_falha(comando, diretorio):
        return subprocess.CompletedProcess(
            comando, 2, stdout="", stderr="ERROR: Could not find a version that satisfies the requirement"
        )

    with pytest.raises(ErroDePreparacaoDoAmbiente, match="Falha ao instalar dependencias"):
        preparar_ambiente(
            raiz_do_projeto=tmp_path,
            caminho_venv=tmp_path / ".venv",
            caminho_banco=tmp_path / "banco.sqlite3",
            versao_python_atual=(3, 12),
            executor=executor_falha,
            criador_venv=_criar_venv_simulado,
        )


def test_validacao_de_versao_python_rejeita_versao_nao_suportada() -> None:
    validar_versao_python((3, 12))
    with pytest.raises(ErroDePreparacaoDoAmbiente, match="3.12"):
        validar_versao_python((3, 10))


def test_cli_retorna_codigo_nao_zero_quando_arquivo_dependencias_ausente(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    codigo = main(
        [
            "--caminho-venv",
            str(RAIZ_DO_PROJETO / ".venv"),
            "--arquivo-dependencias",
            str(tmp_path / "inexistente.txt"),
            "--caminho-banco",
            str(tmp_path / "banco.sqlite3"),
        ]
    )
    assert codigo == 1
    assert "Arquivo de dependencias nao encontrado" in capsys.readouterr().err
