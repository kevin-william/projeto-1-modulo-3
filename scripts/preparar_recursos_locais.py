"""CLI para preparar e validar previamente os recursos locais da aplicacao."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

RAIZ_DO_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_DO_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_DO_PROJETO))

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.preparacao.recursos_locais import (
    ErroDePreparacaoDeRecursoLocal,
    preparar_recursos_locais,
)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepara e valida o banco de dados, o índice de bulas e o modelo local de verificação."
    )
    parser.add_argument(
        "--apenas-validar",
        action="store_true",
        help="Valida os recursos existentes sem baixar o modelo de verificação.",
    )
    parser.add_argument(
        "--modo-verificacao",
        choices=("simulado", "real"),
        default=None,
        help="Sobrescreve MODO_DE_VERIFICACAO_FACTUAL apenas para esta execucao.",
    )
    parser.add_argument(
        "--backend-indice",
        choices=("faiss", "pgvector"),
        default=None,
        help="Sobrescreve BACKEND_DO_INDICE_VETORIAL apenas para esta execucao.",
    )
    parser.add_argument(
        "--modo-indice",
        choices=("amostra", "integral"),
        default=None,
        help="Sobrescreve MODO_DO_INDICE_VETORIAL apenas para esta execucao.",
    )
    parser.add_argument(
        "--diretorio-cache",
        type=Path,
        default=None,
        help="Sobrescreve DIRETORIO_DE_CACHE_DE_MODELOS apenas para esta execucao.",
    )
    parser.add_argument(
        "--snapshot-anvisa",
        type=Path,
        default=None,
        help="Caminho do arquivo CSV autorizado da Anvisa para importação e conciliação locais.",
    )
    parser.add_argument(
        "--sha256-snapshot-anvisa",
        type=str,
        default=None,
        help="SHA-256 esperado para conferir o conteúdo do arquivo antes da importação.",
    )
    parser.add_argument(
        "--versao-snapshot-anvisa",
        type=str,
        default=None,
        help="Data ou versão de referência do arquivo CSV (por exemplo, 2026-12-11).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    configuracao = carregar_configuracao_do_sistema(carregar_arquivo_env=True)
    if args.backend_indice == "pgvector" and args.modo_indice == "amostra":
        print(
            "Erro na preparacao de recursos locais: --backend-indice pgvector nao aceita --modo-indice amostra.",
            file=sys.stderr,
        )
        return 1
    atualizacoes = {}
    if args.backend_indice is not None:
        atualizacoes["backend_do_indice_vetorial"] = args.backend_indice
    if args.modo_verificacao is not None:
        atualizacoes["modo_de_verificacao_factual"] = args.modo_verificacao
    if args.modo_indice is not None:
        atualizacoes["modo_do_indice_vetorial"] = args.modo_indice
    if args.diretorio_cache is not None:
        atualizacoes["diretorio_de_cache_de_modelos"] = args.diretorio_cache
    if atualizacoes:
        configuracao = configuracao.model_copy(update=atualizacoes)

    try:
        resultado = preparar_recursos_locais(
            configuracao,
            apenas_validar=args.apenas_validar,
            caminho_snapshot_anvisa=args.snapshot_anvisa,
            sha256_snapshot_anvisa=args.sha256_snapshot_anvisa,
            versao_snapshot_anvisa=args.versao_snapshot_anvisa,
        )
    except ErroDePreparacaoDeRecursoLocal as erro:
        print(f"Erro na preparacao de recursos locais: {erro}", file=sys.stderr)
        return 1

    for mensagem in resultado.mensagens:
        print(f"[OK] {mensagem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
