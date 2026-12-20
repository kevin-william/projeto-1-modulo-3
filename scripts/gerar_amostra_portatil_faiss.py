"""Gera a amostra portatil FAISS a partir dos trechos de referencia em `dados/indice_vetorial_amostra/`."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import faiss

RAIZ_DO_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_DO_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_DO_PROJETO))

from fonte.adaptadores.vetorizador_compativel import (
    DIMENSAO_DO_VETOR,
    NOME_DO_MODELO_DE_VETORES,
    VetorizadorCompativelComBulas,
)

TRECHOS_DE_AMOSTRA_PADRAO = Path("dados/indice_vetorial_amostra/amostra_bulas_chunks.json")
DIRETORIO_AMOSTRA_PADRAO = Path("dados/indice_vetorial_amostra")

POSICOES_SELECIONADAS_DO_ACERVO_INTEGRAL: tuple[int, ...] = (
    0, 2, 5, 6, 678, 1728, 1966, 2577, 2578, 2812, 3053, 4098, 4127, 4171,
)


def extrair_trechos_do_acervo_integral(caminho_chunks_integral: Path) -> list[dict]:
    """Seleciona subconjunto fixo de trechos reais do acervo integral para compor a amostra."""
    conteudo = json.loads(caminho_chunks_integral.read_text(encoding="utf-8"))
    todos = conteudo["chunks"] if isinstance(conteudo, dict) else conteudo
    selecionados: list[dict] = []
    for nova_posicao, posicao_original in enumerate(POSICOES_SELECIONADAS_DO_ACERVO_INTEGRAL):
        trecho = dict(todos[posicao_original])
        selecionados.append(
            {
                "posicao_faiss": nova_posicao,
                "posicao_original_no_acervo": posicao_original,
                "span_id": trecho.get("span_id", f"amostra-{nova_posicao}"),
                "id_bula": trecho.get("id_bula", ""),
                "nome_arquivo": trecho["nome_arquivo"],
                "medicamento_normalizado": trecho["medicamento_normalizado"],
                "tipo_bula": trecho.get("tipo_bula", "profissional"),
                "texto": trecho["texto"],
            }
        )
    return selecionados


def gerar_indice_amostra_portatil(
    caminho_trechos_json: Path = TRECHOS_DE_AMOSTRA_PADRAO,
    diretorio_destino: Path = DIRETORIO_AMOSTRA_PADRAO,
    caminho_chunks_integral: Path | None = None,
) -> Path:
    """Gera `amostra_bulas.faiss`, `amostra_bulas_chunks.json` e `manifesto_amostra.json`."""
    if not caminho_trechos_json.is_file():
        if caminho_chunks_integral is None or not caminho_chunks_integral.is_file():
            raise FileNotFoundError(
                f"Arquivo de trechos da amostra ausente em '{caminho_trechos_json}'."
            )
        trechos = extrair_trechos_do_acervo_integral(caminho_chunks_integral)
        caminho_trechos_json.parent.mkdir(parents=True, exist_ok=True)
        caminho_trechos_json.write_text(
            json.dumps({"chunks": trechos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        conteudo = json.loads(caminho_trechos_json.read_text(encoding="utf-8"))
        trechos = conteudo["chunks"] if isinstance(conteudo, dict) else conteudo

    vetorizador = VetorizadorCompativelComBulas()
    matriz = vetorizador.gerar_matriz_de_vetores([item["texto"] for item in trechos])

    indice = faiss.IndexFlatIP(DIMENSAO_DO_VETOR)
    indice.add(matriz)

    diretorio_destino.mkdir(parents=True, exist_ok=True)
    caminho_faiss = diretorio_destino / "amostra_bulas.faiss"
    caminho_chunks = diretorio_destino / "amostra_bulas_chunks.json"
    caminho_manifesto = diretorio_destino / "manifesto_amostra.json"

    faiss.write_index(indice, str(caminho_faiss))
    if caminho_trechos_json.resolve() != caminho_chunks.resolve():
        caminho_chunks.write_text(
            json.dumps({"chunks": trechos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    hash_trechos = hashlib.sha256(caminho_trechos_json.read_bytes()).hexdigest()
    manifesto = {
        "origem": "Subconjunto deterministico de piloto_jev_chunks.json (lote_integral_v43)",
        "modelo_embeddings": NOME_DO_MODELO_DE_VETORES,
        "dimensao_vetorial": DIMENSAO_DO_VETOR,
        "metrica_faiss": "IndexFlatIP",
        "total_trechos": len(trechos),
        "posicoes_originais": list(POSICOES_SELECIONADAS_DO_ACERVO_INTEGRAL),
        "sha256_trechos_amostra": hash_trechos,
        "comando_de_geracao": "python scripts/gerar_amostra_portatil_faiss.py",
    }
    caminho_manifesto.write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return diretorio_destino


def main() -> None:
    caminho_integral = Path(
        r"c:\workspace\python\projeto-1-modulo-3-pos\data\validacao_v4\lote_integral_v43\754dbc7fbde6ad2c0407\indice\piloto_jev_chunks.json"
    )
    destino = gerar_indice_amostra_portatil(
        caminho_chunks_integral=caminho_integral if caminho_integral.is_file() else None
    )
    print(f"Amostra portatil FAISS gerada com sucesso em: {destino}")


if __name__ == "__main__":
    main()
