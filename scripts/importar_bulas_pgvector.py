"""Importa um índice FAISS validado para um acervo versionado no Supabase."""

import argparse
import hashlib
from math import isfinite
from pathlib import Path

import httpx

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.ferramentas.buscador_pgvector import cabecalhos_supabase
from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss, _normalizar_nome_exato
from fonte.observabilidade.registrador_de_execucao import sanitizar_texto_de_evento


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


def _erro_da_api(resposta: httpx.Response) -> dict:
    try:
        dados = resposta.json()
    except ValueError:
        return {}
    return dados if isinstance(dados, dict) else {}


def _identificadores_gravados(cliente: httpx.Client, acervo: str) -> set[str]:
    existentes: set[str] = set()
    offset = 0
    while True:
        resposta = cliente.get(
            "/rest/v1/trechos_de_bulas",
            params={
                "acervo": f"eq.{acervo}", "select": "identificador",
                "order": "identificador.asc", "limit": 1000, "offset": offset,
            },
        )
        resposta.raise_for_status()
        pagina = resposta.json()
        if not pagina:
            return existentes
        existentes.update(item["identificador"] for item in pagina)
        offset += len(pagina)


def publicar(
    cliente: httpx.Client,
    acervo: str,
    registros: list[dict],
    *,
    tamanho_lote: int = 25,
    metadados_de_procedencia: dict[str, str] | None = None,
) -> None:
    if tamanho_lote < 1:
        raise ValueError("O tamanho do lote deve ser maior que zero.")
    existentes = _identificadores_gravados(cliente, acervo)
    pendentes = [registro for registro in registros if registro["identificador"] not in existentes]
    total = len(registros)
    ja_gravados = total - len(pendentes)
    print(f"{ja_gravados}/{total} trechos já gravados. Faltam {len(pendentes)}.", flush=True)
    enviados = 0
    while enviados < len(pendentes):
        lote = pendentes[enviados:enviados + tamanho_lote]
        try:
            resposta = cliente.post(
                "/rest/v1/trechos_de_bulas",
                params={"on_conflict": "acervo,identificador"},
                headers={"Prefer": "resolution=ignore-duplicates,return=minimal"},
                json=lote,
            )
            resposta.raise_for_status()
        except (httpx.TimeoutException, httpx.HTTPStatusError) as erro:
            dados = _erro_da_api(erro.response) if isinstance(erro, httpx.HTTPStatusError) else {}
            timeout = (
                isinstance(erro, httpx.TimeoutException)
                or dados.get("code") == "57014"
                or erro.response.status_code == 504
            )
            if not timeout or len(lote) == 1:
                raise
            tamanho_lote = max(1, len(lote) // 2)
            print(f"Timeout na gravação. Repetindo a partir do mesmo trecho com lotes de {tamanho_lote}.", flush=True)
            continue
        enviados += len(lote)
        if enviados == len(pendentes) or enviados // 500 != (enviados - len(lote)) // 500:
            print(f"{ja_gravados + enviados}/{total} trechos gravados.", flush=True)
    if metadados_de_procedencia is not None:
        cliente.post(
            "/rest/v1/rpc/publicar_acervo_de_bulas_com_procedencia",
            json={
                "p_acervo": acervo,
                "p_quantidade": total,
                "p_tipo_de_acervo": metadados_de_procedencia["tipo_de_acervo"],
                "p_sha256_faiss": metadados_de_procedencia["sha256_faiss"],
                "p_sha256_metadados": metadados_de_procedencia["sha256_metadados"],
                "p_arquivo_metadados": metadados_de_procedencia.get("arquivo_metadados", "piloto_jev_chunks.json"),
            },
        ).raise_for_status()
    else:
        cliente.post(
            "/rest/v1/rpc/publicar_acervo_de_bulas",
            json={"p_acervo": acervo, "p_quantidade": total},
        ).raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diretorio_do_indice", type=Path)
    parser.add_argument("--modo", choices=["amostra", "integral"], default="amostra")
    parser.add_argument("--apenas-validar", action="store_true")
    parser.add_argument("--tamanho-lote", type=int, default=25)
    opcoes = parser.parse_args()
    if opcoes.tamanho_lote < 1:
        parser.error("--tamanho-lote deve ser maior que zero.")
    buscador = BuscadorVetorialFaiss(opcoes.diretorio_do_indice, opcoes.modo, exigir_manifesto=True)
    acervo, registros = preparar_acervo(buscador)
    if not opcoes.apenas_validar:
        config = carregar_configuracao_do_sistema()
        if not config.supabase_url or config.supabase_chave is None:
            parser.error("Configure SUPABASE_URL e SUPABASE_SECRET_KEY.")
        with httpx.Client(
            base_url=config.supabase_url, headers=cabecalhos_supabase(config.supabase_chave.get_secret_value()),
            timeout=30,
        ) as cliente:
            try:
                manifesto = buscador.manifesto_validado
                assert manifesto is not None
                publicar(
                    cliente,
                    acervo,
                    registros,
                    tamanho_lote=opcoes.tamanho_lote,
                    metadados_de_procedencia={
                        "tipo_de_acervo": buscador.modo_do_indice,
                        "sha256_faiss": manifesto.sha256_faiss,
                        "sha256_metadados": manifesto.sha256_metadados,
                        "arquivo_metadados": manifesto.arquivo_metadados,
                    },
                )
            except httpx.HTTPStatusError as erro:
                dados = _erro_da_api(erro.response)
                mensagem = sanitizar_texto_de_evento(
                    str(dados.get("message") or erro.response.reason_phrase),
                    (config.supabase_chave.get_secret_value(),),
                )
                parser.exit(
                    1, f"Importação interrompida em {erro.request.url.path}. "
                    f"HTTP {erro.response.status_code}, código {dados.get('code') or 'indisponível'}. {mensagem}\n",
                )
            except httpx.RequestError as erro:
                parser.exit(
                    1, f"Importação interrompida em {erro.request.url.path}. {type(erro).__name__}.\n",
                )
    print(f"SUPABASE_ACERVO={acervo} ({len(registros)} trechos)")


if __name__ == "__main__":
    main()
