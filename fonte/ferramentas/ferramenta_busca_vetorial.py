"""Recuperacao vetorial sobre indice FAISS existente (integral ou amostra portatil)."""

from __future__ import annotations

import json
import re
import unicodedata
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
    resolver_caminho_do_manifesto,
    validar_manifesto_faiss,
)
from fonte.configuracao.contratos_de_dominio import (
    DiagnosticoDaConsulta,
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


def _normalizar_nome_exato(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.sub(r"[^a-z0-9+\-]+", " ", texto).split())


_PREFIXO_DE_SAL = re.compile(
    r"^(?:cloridrato|hemifumarato|maleato|tartarato|besilato|mesilato|succinato|"
    r"fumarato|sulfato|fosfato|nitrato|bromidrato|acetato|oxalato) de "
)
_SUFIXO_DE_SAL = re.compile(
    r" (?:sodic[oa]|potassic[oa]|monoidratad[oa]|(?:di|tri)-?hidratad[oa]|"
    r"anidr[oa]|magnesic[oa]|calcic[oa])$"
)
_BASES_MONOCOMPONENTES_COM_ESPACOS = {
    "acido acetilsalicilico", "polimixina b", "tenofovir desoproxila",
}
_TERMOS_GERAIS = {"sangramento", "interacoes", "interacao", "alergia", "dor", "febre"}
_NOMES_DE_FERRAMENTAS = re.compile(
    r"\b(?:buscar_trechos_de_bulas|consultar_bula_openfda|"
    r"consultar_dados_estruturados_de_medicamentos|consultar_protocolo_clinico_interno)\b",
    re.IGNORECASE,
)


def normalizar_consulta_de_bula(consulta: str) -> str:
    return _normalizar_nome_exato(_NOMES_DE_FERRAMENTAS.sub(" ", consulta))


def _extrair_principio_base_sem_sal(nome_normalizado: str) -> str:
    """Remove formas farmacêuticas conhecidas nas extremidades do nome."""
    base = _PREFIXO_DE_SAL.sub("", nome_normalizado)
    while sufixo := _SUFIXO_DE_SAL.search(base):
        base = base[:sufixo.start()]
    return base


def _base_monocomponente(nome: str) -> str | None:
    base = _extrair_principio_base_sem_sal(nome)
    # O índice não distingue associações sem separador de nomes com várias palavras.
    if re.fullmatch(r"[a-z]+(?:-[a-z]+)*", base) or base in _BASES_MONOCOMPONENTES_COM_ESPACOS:
        return base
    return None


_INDICATIVO_DE_ADVERTENCIA = re.compile(
    r"\b(?:evit(?:ar|e|ad[oa]s?)|contraindicad[oa]s?|desaconselhad[oa]s?|"
    r"nao (?:e )?recomendad[oa]s?|nao se recomenda)\b"
)


def _padrao_de_mencao(nome: str) -> re.Pattern[str]:
    base = _base_monocomponente(nome)
    termos = sorted({nome, base} if base else {nome})
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, termos)) + r")(?!\w)")


def _extrair_advertencia_do_par(texto: str, nomes_do_par: tuple[re.Pattern[str], ...]) -> str | None:
    for frase in re.split(r"(?<=[.!?])\s+", texto):
        normalizada = _normalizar_nome_exato(frase)
        if _INDICATIVO_DE_ADVERTENCIA.search(normalizada) and all(nome.search(normalizada) for nome in nomes_do_par):
            return " ".join(frase.split())
    return None


_PADROES_DE_PEDIDO_EXPLICITO = (
    re.compile(r"\bsobre\s+(.+)$"),
    re.compile(r"\bbulas?\s+(?:de|do|da)\s+(.+)$"),
    re.compile(r"\bbulas?\s+(?!sobre\b)(.+)$"),
    re.compile(
        r"\bmedicamentos?\s+(?!(?:cadastrad[oa]s?|registrad[oa]s?|no cadastro|do perfil|no perfil)\b)(.+)$"
    ),
)


def extrair_nomes_solicitados(consulta: str) -> list[str] | None:
    """Extrai os nomes em pedidos explícitos, incluindo instruções de ferramenta."""
    for segmento in re.split(r"[?!.;]", consulta):
        normalizado = normalizar_consulta_de_bula(segmento)
        termo = ""
        for padrao in _PADROES_DE_PEDIDO_EXPLICITO:
            if pedido := padrao.search(normalizado):
                termo = pedido.group(1)
                break
        if not termo and (ferramenta := _NOMES_DE_FERRAMENTAS.search(segmento)):
            termo = _normalizar_nome_exato(segmento[ferramenta.end():])
            termo = re.sub(r"^(?:para )?(?:consultar |buscar |consulte |busque )?", "", termo)
        if not termo:
            continue
        termo = re.sub(r"^(?:o |a |os |as )?(?:medicamentos? |remedios? )?", "", termo)
        partes = []
        for parte in termo.split(" e "):
            parte = re.sub(r"^(?:o |a |os |as )", "", parte)
            parte = re.sub(
                r"^(?:interacao|interacoes|alertas|advertencias|efeitos|informacoes|bula) (?:de|do|da|sobre) ",
                "", parte,
            )
            partes.append(parte)
        return partes
    return None


def extrair_interacao_explicita(texto: str) -> tuple[str, str] | None:
    """Extrai produto principal e termo mencionado, sem inferir equivalencia."""
    for segmento in re.split(r"[?!.;]", texto):
        normalizado = _normalizar_nome_exato(segmento)
        if not normalizado:
            continue
        encontro = re.search(r"\bsobre (?:a )?interacao (?:de|entre) (.+?) (?:com|e) (.+)$", normalizado)
        if encontro:
            return encontro.group(1).strip(), encontro.group(2).strip()
    return None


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


class BuscaVetorialComEscopo:
    """Regras de escopo e proveniência comuns à busca local e ao PGVector."""

    _rotulo_do_backend = "FAISS"

    def _indexar_nomes(self, nomes) -> None:
        self._nomes_do_indice = {
            _normalizar_nome_exato(nome) for nome in nomes
        }
        self._nomes_por_base: dict[str, set[str]] = {}
        for nome in self._nomes_do_indice:
            if base := _base_monocomponente(nome):
                self._nomes_por_base.setdefault(base, set()).add(nome)

    def buscar_trechos_com_pontuacao(
        self, consulta: str, quantidade_de_resultados: int = 4, *,
        nomes_permitidos: set[str] | None = None, termo_no_trecho: str | None = None,
        par_para_advertencia: tuple[str, str] | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        raise NotImplementedError

    def _resolver_nome_solicitado(self, nome: str) -> set[str]:
        if nome in self._nomes_do_indice:
            return {nome}
        base = _base_monocomponente(nome)
        return self._nomes_por_base.get(base, set()) if base else set()

    def _escopo_da_consulta(self, consulta: str) -> tuple[set[str], bool]:
        """Retorna nomes exatos e se o escopo explicito nao pode ser resolvido."""
        texto = normalizar_consulta_de_bula(consulta)
        interacao = extrair_interacao_explicita(consulta)
        if interacao:
            nomes = self._resolver_nome_solicitado(interacao[0])
            return nomes, not nomes
        if nomes := self._resolver_nome_solicitado(texto):
            return nomes, False
        palavras_gerais = {
            "a", "as", "o", "os", "um", "uma", "de", "do", "da", "dos", "das", "e", "em", "no", "na", "para", "com",
            "qual", "quais", "como", "ha", "existe", "existem", "informacoes", "remedio", "remedios", "medicamento", "medicamentos",
            "bula", "bulas", "interacao", "interacoes", "sangramento", "alergia", "dor", "dores", "febre", "risco", "riscos",
            "afinar", "sangue", "joelho", "cabeca", "estomago", "pressao", "alta", "alerta", "alertas", "advertencia", "advertencias",
            "uso", "usar", "tomar", "posso", "tenho", "diz", "que", "efeitos", "cyp2c19", "consulte", "buscar", "busque", "trechos",
            "use", "ferramenta", "consultar", "sobre",
        }
        partes = extrair_nomes_solicitados(consulta)
        if partes is not None:
            if len(partes) == 1 and partes[0] in _TERMOS_GERAIS:
                return set(), False
            resolvidos = [self._resolver_nome_solicitado(parte) for parte in partes]
            return (set().union(*resolvidos), False) if all(resolvidos) else (set(), True)
        encontrados = {nome for nome in self._nomes_do_indice | self._nomes_por_base.keys()
                       if nome and re.search(r"(?<!\w)" + re.escape(nome) + r"(?!\w)", texto)}
        # Nomes longos prevalecem sobre nomes inteiros contidos neles; nao fazem alias.
        encontrados = {nome for nome in encontrados if not any(
            nome != outro and re.search(r"(?<!\w)" + re.escape(nome) + r"(?!\w)", outro)
            for outro in encontrados
        )}
        if re.fullmatch(r"[a-z0-9 ]+ e [a-z0-9 ]+", texto) and (encontrados or len(texto.split()) <= 5):
            partes = texto.split(" e ")
            if all(parte in _TERMOS_GERAIS for parte in partes):
                return set(), False
            resolvidos = [self._resolver_nome_solicitado(parte) for parte in partes]
            return (set().union(*resolvidos), False) if all(resolvidos) else (set(), True)
        restante = texto
        for nome in sorted(encontrados, key=len, reverse=True):
            restante = re.sub(r"(?<!\w)" + re.escape(nome) + r"(?!\w)", " ", restante)
        if not texto or any(palavra not in palavras_gerais for palavra in restante.split()):
            return set(), True
        return set().union(*(self._resolver_nome_solicitado(nome) for nome in encontrados)), False

    def buscar_trechos(
        self,
        consulta: str,
        quantidade_de_resultados: int = 4,
    ) -> ResultadoDeConsultaDeFonte:
        """Implementa `BuscadorVetorialDeBulas` identificando a origem em cada evidencia."""
        return self.buscar_trechos_com_escopo(consulta, consulta, quantidade_de_resultados)

    def buscar_trechos_com_escopo(
        self, consulta: str, consulta_original: str, quantidade_de_resultados: int = 4,
    ) -> ResultadoDeConsultaDeFonte:
        nomes, nao_resolvido = self._escopo_da_consulta(consulta_original)
        interacao = extrair_interacao_explicita(consulta_original)
        if interacao and nao_resolvido:
            nomes = self._resolver_nome_solicitado(interacao[1])
            if nomes:
                interacao = (interacao[1], interacao[0])
                nao_resolvido = False
        if nao_resolvido:
            pedido = [interacao[0], interacao[1]] if interacao else extrair_nomes_solicitados(consulta_original)
            texto = normalizar_consulta_de_bula(consulta_original)
            medicamento_explicito = (pedido and all(_base_monocomponente(nome) for nome in pedido)) or (
                pedido is None and _base_monocomponente(texto) is not None
            )
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=self._origem,
                codigo_de_diagnostico=(
                    DiagnosticoDaConsulta.MEDICAMENTO_AUSENTE if medicamento_explicito
                    else DiagnosticoDaConsulta.ESCOPO_NAO_RESOLVIDO
                ),
                mensagem_de_diagnostico="Não foi possível identificar com segurança o medicamento solicitado no índice. Confira o nome ou esclareça a consulta.",
            )
        if consulta == consulta_original and not interacao and _NOMES_DE_FERRAMENTAS.search(consulta):
            pedido = extrair_nomes_solicitados(consulta)
            if pedido and len(pedido) == 1 and nomes == self._resolver_nome_solicitado(pedido[0]):
                # A instrução para chamar a ferramenta define o escopo, não o tema do ranking.
                consulta = pedido[0]
        itens = self.buscar_trechos_com_pontuacao(
            consulta, quantidade_de_resultados, nomes_permitidos=nomes or None,
            termo_no_trecho=interacao[1] if interacao else None, par_para_advertencia=interacao,
        )
        if not itens and interacao:
            nomes_do_outro = self._resolver_nome_solicitado(interacao[1])
            if nomes_do_outro:
                itens = self.buscar_trechos_com_pontuacao(
                    consulta, quantidade_de_resultados, nomes_permitidos=nomes_do_outro, termo_no_trecho=interacao[0],
                    par_para_advertencia=interacao,
                )
        if not itens:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=self._origem,
                evidencias=[],
                codigo_de_diagnostico=(
                    DiagnosticoDaConsulta.SEM_TRECHO_DO_PAR if interacao
                    else DiagnosticoDaConsulta.SEM_TRECHO_PERTINENTE
                ),
                mensagem_de_diagnostico=(
                    f"Nenhum trecho pertinente foi encontrado no índice ({self._modo_do_indice})."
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
            id_bula = trecho.get("id_bula")
            referencia_bula = f" | id_bula={id_bula}" if id_bula is not None and str(id_bula).strip() else ""
            evidencias.append(
                EvidenciaDocumental(
                    identificador=identificador,
                    referencia=(
                        f"{self._rotulo_do_backend} ({etiqueta_origem}) | {arquivo} | "
                        f"medicamento={medicamento}{referencia_bula} | similaridade={pontuacao:.3f}"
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


class BuscadorVetorialFaiss(BuscaVetorialComEscopo):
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
        self._indexar_nomes(trecho["medicamento_normalizado"] for trecho in self._trechos)

    def iterar_trechos_com_vetores(self):
        """Exporta vetores e metadados na ordem validada do índice."""
        for posicao, trecho in enumerate(self._trechos):
            yield trecho, self._indice.reconstruct(posicao).tolist()

    def manifesto_ainda_vigente(self) -> bool:
        """Confere se o manifesto em disco ainda descreve o índice carregado."""
        if self.manifesto_validado is None:
            return False
        caminho = resolver_caminho_do_manifesto(self._diretorio_do_indice, self._modo_do_indice)
        try:
            atual = ManifestoDeIndiceFaiss.model_validate_json(caminho.read_bytes())
        except (OSError, ValueError):
            return False
        return atual == self.manifesto_validado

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
        *, nomes_permitidos: set[str] | None = None,
        termo_no_trecho: str | None = None,
        par_para_advertencia: tuple[str, str] | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        """Executa busca vetorial retornando pares `(pontuacao, metadados_do_trecho)`."""
        if not consulta.strip() or quantidade_de_resultados <= 0:
            return []
        vetor_consulta = np.asarray(
            [self._vetorizador.embed_query(consulta)], dtype=np.float32
        )
        nomes_do_par = (
            tuple(_padrao_de_mencao(nome) for nome in par_para_advertencia)
            if par_para_advertencia and quantidade_de_resultados > 1 else ()
        )
        padrao_do_termo = _padrao_de_mencao(termo_no_trecho) if termo_no_trecho else None
        quantidade_efetiva = (
            self._indice.ntotal if nomes_permitidos or nomes_do_par
            else min(quantidade_de_resultados, self._indice.ntotal)
        )
        pontuacoes, posicoes = self._indice.search(vetor_consulta, quantidade_efetiva)

        resultados: list[tuple[float, dict[str, Any]]] = []
        advertencia = None
        for pontuacao, posicao in zip(pontuacoes[0], posicoes[0]):
            if posicao < 0:
                continue
            valor_pontuacao = float(pontuacao)
            if valor_pontuacao < self._limiar_minimo:
                continue
            trecho = self._trechos[int(posicao)]
            if nomes_permitidos and _normalizar_nome_exato(trecho["medicamento_normalizado"]) not in nomes_permitidos:
                continue
            if padrao_do_termo and not padrao_do_termo.search(_normalizar_nome_exato(trecho["texto"])):
                continue
            item = (valor_pontuacao, trecho)
            if len(resultados) < quantidade_de_resultados:
                resultados.append(item)
            if nomes_do_par and advertencia is None:
                excerto = _extrair_advertencia_do_par(trecho["texto"], nomes_do_par)
                if excerto:
                    advertencia = (item, excerto)
            if len(resultados) == quantidade_de_resultados and (not nomes_do_par or advertencia is not None):
                break
        if advertencia is not None and len(resultados) > 1:
            item, excerto = advertencia
            posicao = resultados.index(item) if item in resultados else -1
            pontuacao, trecho = item
            resultados[posicao] = (pontuacao, {**trecho, "texto": excerto})
        return resultados



def construir_ferramenta_busca_vetorial(buscador: BuscadorVetorialDeBulas) -> BaseTool:
    """Constroi ferramenta `@tool` ligada ao buscador vetorial recebido por parametro."""

    @tool
    def buscar_trechos_de_bulas(
        consulta: str,
        quantidade_de_resultados: int = 4,
    ) -> str:
        """[Busca vetorial] Recupera trechos de bulas com origem e similaridade."""
        resultado, _ = buscar_com_transformacao_de_consulta(
            buscador, consulta, quantidade_de_resultados
        )
        return resultado.model_dump_json()

    return buscar_trechos_de_bulas
