"""Recuperacao vetorial sobre indice FAISS existente (integral ou amostra portatil)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Literal

import faiss
import numpy as np
from langchain_core.tools import BaseTool, tool

from fonte.adaptadores.vetorizador_compativel import (
    DIMENSAO_DO_VETOR,
    VetorizadorCompativelComBulas,
)
from fonte.cache.manifesto_indice_faiss import (
    ManifestoDeIndiceFaiss,
    validar_manifesto_faiss,
)
from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import BuscadorVetorialDeBulas
from fonte.ferramentas.transformador_de_consulta import buscar_com_transformacao_de_consulta


class ErroDeIndiceVetorial(RuntimeError):
    """Erro explicito quando o indice FAISS solicitado esta ausente ou incompativel."""


class ErroDeManifestoDeIndiceFaiss(ErroDeIndiceVetorial):
    """Erro explicito quando o manifesto verificavel do indice FAISS esta invalido ou ausente."""


def resolver_arquivos_do_indice(
    diretorio_do_indice: Path,
    modo_do_indice: Literal["amostra", "integral"],
) -> tuple[Path, Path]:
    """Resolve os caminhos do arquivo `.faiss` e do JSON de trechos conforme o modo."""
    if modo_do_indice == "integral":
        return (
            diretorio_do_indice / "piloto_jev.faiss",
            diretorio_do_indice / "piloto_jev_chunks.json",
        )
    return (
        diretorio_do_indice / "amostra_bulas.faiss",
        diretorio_do_indice / "amostra_bulas_chunks.json",
    )


def carregar_trechos_do_indice(caminho_json: Path) -> list[dict[str, Any]]:
    """Carrega e valida a lista de trechos associada ao indice FAISS."""
    if not caminho_json.is_file():
        raise ErroDeIndiceVetorial(f"Arquivo de metadados FAISS ausente: '{caminho_json}'.")
    try:
        conteudo = json.loads(caminho_json.read_text(encoding="utf-8"))
    except ValueError as erro:
        raise ErroDeIndiceVetorial(
            f"Arquivo de metadados FAISS invalido em '{caminho_json}'."
        ) from erro

    trechos = conteudo.get("chunks") if isinstance(conteudo, dict) else conteudo
    if not isinstance(trechos, list) or not trechos:
        raise ErroDeIndiceVetorial("Metadados FAISS nao contem lista valida de trechos.")
    return trechos


class BuscadorVetorialFaiss:
    """Implementa `BuscadorVetorialDeBulas` conectando-se a um indice FAISS ja existente."""

    def __init__(
        self,
        diretorio_do_indice: Path,
        modo_do_indice: Literal["amostra", "integral"] = "amostra",
        vetorizador: VetorizadorCompativelComBulas | None = None,
        limiar_minimo_de_similaridade: float = 0.05,
        validar_manifesto: bool = True,
        exigir_manifesto: bool = False,
        ao_consultar_cache: Callable[[str, str], None] | None = None,
    ) -> None:
        self._diretorio_do_indice = Path(diretorio_do_indice)
        self._modo_do_indice = modo_do_indice
        self._vetorizador = vetorizador or VetorizadorCompativelComBulas()
        self._limiar_minimo = limiar_minimo_de_similaridade
        self._validar_manifesto = validar_manifesto
        self._exigir_manifesto = exigir_manifesto
        self._ao_consultar_cache = ao_consultar_cache
        self.manifesto_validado: ManifestoDeIndiceFaiss | None = None
        self._origem = (
            OrigemDaEvidencia.ACERVO_INTEGRAL
            if modo_do_indice == "integral"
            else OrigemDaEvidencia.AMOSTRA_PORTATIL
        )
        self._indice, self._trechos = self._carregar_e_validar()

    @property
    def total_de_vetores(self) -> int:
        return int(self._indice.ntotal)

    @property
    def modo_do_indice(self) -> Literal["amostra", "integral"]:
        return self._modo_do_indice

    def _carregar_e_validar(self) -> tuple[faiss.Index, list[dict[str, Any]]]:
        caminho_faiss, caminho_json = resolver_arquivos_do_indice(
            self._diretorio_do_indice, self._modo_do_indice
        )
        if not caminho_faiss.is_file():
            raise ErroDeIndiceVetorial(
                f"Indice FAISS ({self._modo_do_indice}) ausente em '{caminho_faiss}'. "
                "Nenhum fallback silencioso foi aplicado."
            )

        manifesto: ManifestoDeIndiceFaiss | None = None
        if self._validar_manifesto:
            resultado_manifesto = validar_manifesto_faiss(
                self._diretorio_do_indice,
                self._modo_do_indice,
                caminho_faiss=caminho_faiss,
                caminho_metadados=caminho_json,
            )
            if resultado_manifesto.estado == "invalido":
                if self._ao_consultar_cache is not None:
                    self._ao_consultar_cache("nivel_2_indice", "invalidado")
                raise ErroDeManifestoDeIndiceFaiss(
                    f"{resultado_manifesto.motivo} Execute scripts/preparar_recursos_locais.py "
                    "para revalidar e atualizar o manifesto do indice."
                )
            if resultado_manifesto.estado == "ausente":
                if self._ao_consultar_cache is not None:
                    self._ao_consultar_cache("nivel_2_indice", "miss")
                if self._exigir_manifesto:
                    raise ErroDeManifestoDeIndiceFaiss(
                        f"{resultado_manifesto.motivo} Execute scripts/preparar_recursos_locais.py "
                        "para gerar o manifesto verificavel do indice."
                    )
            else:
                manifesto = resultado_manifesto.manifesto
                if self._ao_consultar_cache is not None:
                    self._ao_consultar_cache("nivel_2_indice", "hit")

        try:
            indice = faiss.read_index(str(caminho_faiss))
        except Exception as erro:
            raise ErroDeIndiceVetorial(
                f"Falha ao ler indice FAISS '{caminho_faiss}': {type(erro).__name__}."
            ) from erro

        if not isinstance(indice, faiss.IndexFlatIP):
            raise ErroDeIndiceVetorial(
                f"Tipo de indice FAISS incompativel: esperado IndexFlatIP, obtido {type(indice).__name__}."
            )
        if indice.d != DIMENSAO_DO_VETOR:
            raise ErroDeIndiceVetorial(
                f"Dimensao FAISS incompativel: esperada {DIMENSAO_DO_VETOR}, obtida {indice.d}."
            )

        trechos = carregar_trechos_do_indice(caminho_json)
        if indice.ntotal != len(trechos):
            raise ErroDeIndiceVetorial(
                f"Inconsistencia entre vetores ({indice.ntotal}) e metadados ({len(trechos)})."
            )
        if manifesto is not None and manifesto.quantidade_de_vetores != indice.ntotal:
            if self._ao_consultar_cache is not None:
                self._ao_consultar_cache("nivel_2_indice", "invalidado")
            raise ErroDeManifestoDeIndiceFaiss(
                f"Manifesto FAISS diverge na quantidade de vetores "
                f"({manifesto.quantidade_de_vetores} != {indice.ntotal})."
            )
        self.manifesto_validado = manifesto
        for posicao, trecho in enumerate(trechos):
            if not isinstance(trecho, dict):
                raise ErroDeIndiceVetorial(f"Metadados FAISS invalidos na posicao {posicao}.")
            for campo in ("texto", "nome_arquivo", "medicamento_normalizado"):
                valor = trecho.get(campo)
                if not isinstance(valor, str) or not valor.strip():
                    raise ErroDeIndiceVetorial(
                        f"Metadados FAISS sem '{campo}' valido na posicao {posicao}."
                    )
            posicao_registrada = trecho.get("posicao_faiss")
            if type(posicao_registrada) is not int or posicao_registrada != posicao:
                raise ErroDeIndiceVetorial(
                    f"Metadados FAISS fora da ordem dos vetores na posicao {posicao}."
                )
        return indice, trechos

    def buscar_trechos_com_pontuacao(
        self,
        consulta: str,
        quantidade_de_resultados: int = 4,
    ) -> list[tuple[float, dict[str, Any]]]:
        """Executa busca vetorial retornando pares `(pontuacao, metadados_do_trecho)`."""
        if not consulta.strip() or quantidade_de_resultados <= 0:
            return []
        vetor_consulta = np.asarray(
            [self._vetorizador.embed_query(consulta)], dtype=np.float32
        )
        quantidade_efetiva = min(quantidade_de_resultados, self._indice.ntotal)
        pontuacoes, posicoes = self._indice.search(vetor_consulta, quantidade_efetiva)

        resultados: list[tuple[float, dict[str, Any]]] = []
        for pontuacao, posicao in zip(pontuacoes[0], posicoes[0]):
            if posicao < 0:
                continue
            valor_pontuacao = float(pontuacao)
            if valor_pontuacao < self._limiar_minimo:
                continue
            resultados.append((valor_pontuacao, self._trechos[int(posicao)]))
        return resultados

    def buscar_trechos(
        self,
        consulta: str,
        quantidade_de_resultados: int = 4,
    ) -> ResultadoDeConsultaDeFonte:
        """Implementa `BuscadorVetorialDeBulas` identificando a origem em cada evidencia."""
        itens = self.buscar_trechos_com_pontuacao(consulta, quantidade_de_resultados)
        if not itens:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=self._origem,
                evidencias=[],
                mensagem_de_diagnostico=(
                    f"Nenhum trecho acima do limiar encontrado ({self._modo_do_indice}) "
                    f"para '{consulta}'."
                ),
            )

        etiqueta_origem = (
            "acervo integral" if self._modo_do_indice == "integral" else "amostra portatil"
        )
        evidencias: list[EvidenciaDocumental] = []
        for indice, (pontuacao, trecho) in enumerate(itens, start=1):
            identificador = str(
                trecho.get("span_id") or f"trecho-{trecho.get('posicao_faiss', indice)}"
            )
            arquivo = str(trecho["nome_arquivo"])
            medicamento = str(trecho["medicamento_normalizado"])
            evidencias.append(
                EvidenciaDocumental(
                    identificador=identificador,
                    referencia=(
                        f"FAISS ({etiqueta_origem}) | {arquivo} | "
                        f"medicamento={medicamento} | similaridade={pontuacao:.3f}"
                    ),
                    trecho_ou_dado=str(trecho["texto"]),
                    origem=self._origem,
                )
            )
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=self._origem,
            evidencias=evidencias,
        )


def construir_ferramenta_busca_vetorial(buscador: BuscadorVetorialDeBulas) -> BaseTool:
    """Constroi ferramenta `@tool` ligada ao buscador vetorial recebido por parametro."""

    @tool
    def buscar_trechos_de_bulas(
        consulta: str,
        quantidade_de_resultados: int = 4,
    ) -> str:
        """[Busca Vetorial FAISS] Recupera trechos de bulas com origem e similaridade."""
        resultado, _ = buscar_com_transformacao_de_consulta(
            buscador, consulta, quantidade_de_resultados
        )
        return resultado.model_dump_json()

    return buscar_trechos_de_bulas
