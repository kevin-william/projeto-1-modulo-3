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
        description="Prepara e valida banco SQLite, indice FAISS e modelo NLI local."
    )
    parser.add_argument(
        "--apenas-validar",
        action="store_true",
        help="Valida artefatos existentes estritamente offline, sem baixar modelo NLI.",
    )
    parser.add_argument(
        "--modo-verificacao",
        choices=("simulado", "real"),
        default=None,
        help="Sobrescreve MODO_DE_VERIFICACAO_FACTUAL apenas para esta execucao.",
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    configuracao = carregar_configuracao_do_sistema(carregar_arquivo_env=True)
    atualizacoes = {}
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
        )
    except ErroDePreparacaoDeRecursoLocal as erro:
        print(f"Erro na preparacao de recursos locais: {erro}", file=sys.stderr)
        return 1

    for mensagem in resultado.mensagens:
        print(f"[OK] {mensagem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
