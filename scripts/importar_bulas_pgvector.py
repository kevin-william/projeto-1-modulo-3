"""Importa um índice FAISS validado para um acervo versionado no Supabase."""

import argparse
import hashlib
from itertools import batched
from math import isfinite
from pathlib import Path

import httpx

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.ferramentas.buscador_pgvector import cabecalhos_supabase
from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss, _normalizar_nome_exato


def preparar_acervo(buscador: BuscadorVetorialFaiss) -> tuple[str, list[dict]]:
    manifesto = buscador.manifesto_validado
    if manifesto is None:
        raise ValueError("O manifesto do índice é obrigatório para publicação.")
    digest = hashlib.sha256(f"{manifesto.sha256_faiss}:{manifesto.sha256_metadados}".encode()).hexdigest()
    acervo = f"{buscador.modo_do_indice}-{digest}"
    registros = []
    for trecho, vetor in buscador.iterar_trechos_com_vetores():
        if len(vetor) != 1024 or not all(map(isfinite, vetor)):
            raise ValueError("O acervo contém um vetor inválido.")
        registros.append({
            "acervo": acervo,
            "identificador": str(trecho.get("span_id") or f"trecho-{trecho['posicao_faiss']}"),
            "medicamento_normalizado": _normalizar_nome_exato(trecho["medicamento_normalizado"]),
            "nome_arquivo": trecho["nome_arquivo"],
            "id_bula": str(trecho["id_bula"]) if trecho.get("id_bula") is not None else None,
            "texto": trecho["texto"],
            "texto_normalizado": _normalizar_nome_exato(trecho["texto"]),
            "embedding": vetor,
        })
    if not registros or len({r["identificador"] for r in registros}) != len(registros):
        raise ValueError("O acervo precisa de identificadores de trecho distintos.")
    return acervo, registros


def publicar(cliente: httpx.Client, acervo: str, registros: list[dict]) -> None:
    for lote in batched(registros, 100):
        cliente.post(
            "/rest/v1/trechos_de_bulas",
            params={"on_conflict": "acervo,identificador"},
            headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
            json=list(lote),
        ).raise_for_status()
    cliente.post(
        "/rest/v1/rpc/publicar_acervo_de_bulas",
        json={"p_acervo": acervo, "p_quantidade": len(registros)},
    ).raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diretorio_do_indice", type=Path)
    parser.add_argument("--modo", choices=["amostra", "integral"], default="amostra")
    parser.add_argument("--apenas-validar", action="store_true")
    opcoes = parser.parse_args()
    buscador = BuscadorVetorialFaiss(opcoes.diretorio_do_indice, opcoes.modo, exigir_manifesto=True)
    acervo, registros = preparar_acervo(buscador)
    if not opcoes.apenas_validar:
        config = carregar_configuracao_do_sistema()
        if not config.supabase_url or config.supabase_chave is None:
            parser.error("Configure SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY.")
        with httpx.Client(
            base_url=config.supabase_url, headers=cabecalhos_supabase(config.supabase_chave.get_secret_value()),
            timeout=30,
        ) as cliente:
            publicar(cliente, acervo, registros)
    print(f"SUPABASE_ACERVO={acervo} ({len(registros)} trechos)")


if __name__ == "__main__":
    main()
