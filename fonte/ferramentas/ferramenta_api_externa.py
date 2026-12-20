"""Cliente para a API publica openFDA Drug Label e ferramenta `@tool` correspondente."""

from __future__ import annotations

import re
from typing import Any, Literal

import httpx
from langchain_core.tools import BaseTool, tool

from fonte.configuracao.contratos_de_dominio import (
    DiagnosticoDaConsulta,
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import ClienteApiExternaDeBulas
from fonte.ferramentas.ferramenta_busca_vetorial import (
    _extrair_principio_base_sem_sal,
    _normalizar_nome_exato,
)
from fonte.ferramentas.ferramentas_fixas import normalizar_texto_de_medicamento

URL_PADRAO_OPENFDA_DRUG_LABEL = "https://api.fda.gov/drug/label.json"

MAPEAMENTO_PARA_TERMO_OPENFDA: dict[str, str] = {
    "varfarina": "warfarin",
    "ibuprofeno": "ibuprofen",
    "acido acetilsalicilico": "aspirin",
    "omeprazol": "omeprazole",
    "clopidogrel": "clopidogrel",
    "dipirona": "metamizole",
    "paracetamol": "acetaminophen",
    "etoricoxibe": "etoricoxib",
    "desloratadina": "desloratadine",
    "losartana": "losartan",
    "buspirona": "buspirone",
    "quetiapina": "quetiapine",
    "sertralina": "sertraline",
    "fluoxetina": "fluoxetine",
    "clonazepam": "clonazepam",
    "alprazolam": "alprazolam",
    "metformina": "metformin",
    "atorvastatina": "atorvastatin",
    "amoxicilina": "amoxicillin",
    "captopril": "captopril",
    "enalapril": "enalapril",
}

SECOES_PRIORITARIAS_OPENFDA: tuple[str, ...] = (
    "boxed_warning",
    "warnings_and_cautions",
    "warnings",
    "contraindications",
    "drug_interactions",
    "adverse_reactions",
)

DADOS_SIMULADOS_OPENFDA: dict[str, tuple[str, str, str, str]] = {
    "warfarin": (
        "simulado-openfda-warfarin-01",
        "2026-01-15",
        "boxed_warning",
        "WARNING: BLEEDING RISK. Warfarin sodium can cause major or fatal bleeding; concomitant NSAIDs increase gastrointestinal bleeding risk.",
    ),
    "ibuprofen": (
        "simulado-openfda-ibuprofen-01",
        "2026-01-10",
        "warnings",
        "NSAIDs may cause an increased risk of serious gastrointestinal bleeding and may interact with anticoagulants such as warfarin.",
    ),
    "omeprazole": (
        "simulado-openfda-omeprazole-01",
        "2026-01-08",
        "drug_interactions",
        "Avoid concomitant use of omeprazole with clopidogrel due to reduction in active metabolite formation via CYP2C19.",
    ),
}


def traduzir_medicamento_para_openfda(nome_do_medicamento: str) -> str:
    """Converte nome normalizado em portugues para termo em ingles/INN aceito pela openFDA."""
    base = _extrair_principio_base_sem_sal(_normalizar_nome_exato(nome_do_medicamento))
    normalizado = normalizar_texto_de_medicamento(base)
    return MAPEAMENTO_PARA_TERMO_OPENFDA.get(normalizado, normalizado)


def extrair_secao_relevante_da_bula(
    registro: dict[str, Any], outro_termo: str | None = None,
) -> tuple[str, str]:
    """Extrai o nome da secao prioritaria e o primeiro trecho textual da resposta openFDA."""
    secoes = SECOES_PRIORITARIAS_OPENFDA
    if outro_termo:
        secoes = ("drug_interactions", "contraindications", "warnings_and_cautions", "warnings", "boxed_warning")
    for secao in secoes:
        conteudo = registro.get(secao)
        if conteudo is None:
            continue
        if not isinstance(conteudo, list) or any(not isinstance(item, str) for item in conteudo):
            raise ValueError("Secao da bula em formato inesperado.")
        texto = " ".join(item.strip() for item in conteudo if item.strip())
        if outro_termo:
            mencao = re.search(r"(?<!\w)" + re.escape(outro_termo) + r"(?!\w)", texto, re.I)
            if mencao:
                inicio = max(0, mencao.start() - 250)
                return secao, texto[inicio : max(inicio + 700, mencao.end())].strip()
            continue
        if texto:
            return secao, texto[:700]
    return "indisponivel", ""


class ClienteOpenFdaDrugLabel:
    """Implementa `ClienteApiExternaDeBulas` consultando apenas openFDA Drug Label."""

    def __init__(
        self,
        modo_de_execucao: Literal["simulado", "real"] = "simulado",
        endereco_base: str = URL_PADRAO_OPENFDA_DRUG_LABEL,
        tempo_limite_em_segundos: float = 15.0,
        cliente_http: httpx.Client | None = None,
    ) -> None:
        self._modo_de_execucao = modo_de_execucao
        self._endereco_base = endereco_base
        self._tempo_limite_em_segundos = tempo_limite_em_segundos
        self._cliente_http = cliente_http

    def _consultar_simulado(self, termo_em_ingles: str) -> ResultadoDeConsultaDeFonte:
        registro = DADOS_SIMULADOS_OPENFDA.get(termo_em_ingles)
        if registro is None:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico=(
                    f"Nenhum rotulo simulado da openFDA encontrado para '{termo_em_ingles}'."
                ),
            )
        identificador, data_da_bula, secao, texto = registro
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
            evidencias=[
                EvidenciaDocumental(
                    identificador=identificador,
                    referencia=(
                        f"openFDA Drug Label (simulado) | termo={termo_em_ingles} | "
                        f"id={identificador} | data={data_da_bula} | secao={secao}"
                    ),
                    trecho_ou_dado=texto,
                    origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                )
            ],
        )

    def _interpretar_resposta_http(
        self, resposta: httpx.Response, termo_em_ingles: str, outro_termo: str | None = None,
    ) -> ResultadoDeConsultaDeFonte:
        if resposta.status_code == 404:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico=f"Medicamento '{termo_em_ingles}' nao encontrado na openFDA.",
            )
        if resposta.status_code == 429:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico="openFDA indisponivel por limitacao de taxa (HTTP 429).",
            )
        if resposta.status_code >= 500:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico=f"Erro do servidor openFDA (HTTP {resposta.status_code}).",
            )
        if resposta.status_code != 200:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico=f"Resposta inesperada da openFDA (HTTP {resposta.status_code}).",
            )

        try:
            corpo = resposta.json()
        except ValueError:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico="Resposta da openFDA nao e JSON valido.",
            )

        resultados = corpo.get("results") if isinstance(corpo, dict) else None
        if not isinstance(resultados, list) or any(
            not isinstance(registro, dict) or not registro for registro in resultados
        ):
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                mensagem_de_diagnostico="Resposta da openFDA com resultados em formato inesperado.",
            )
        if not resultados:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                mensagem_de_diagnostico=f"openFDA retornou lista vazia para '{termo_em_ingles}'.",
            )

        primeiro = resultados[0]
        identificador = str(primeiro.get("id") or primeiro.get("set_id") or "sem-id")
        data_da_bula = str(primeiro.get("effective_time") or "data-nao-informada")
        try:
            secao, trecho = extrair_secao_relevante_da_bula(primeiro, outro_termo)
        except ValueError:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                mensagem_de_diagnostico="Resposta da openFDA com secao da bula em formato inesperado.",
            )
        if not trecho:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[],
                codigo_de_diagnostico=DiagnosticoDaConsulta.SEM_TRECHO_DO_PAR if outro_termo else None,
                mensagem_de_diagnostico=(
                    "Rótulo encontrado sem trecho específico para o par." if outro_termo
                    else f"Registro '{identificador}' encontrado na openFDA sem secoes clinicas preenchidas."
                ),
            )

        campos_de_identidade = []
        metadados = primeiro.get("openfda")
        if isinstance(metadados, dict):
            for campo in ("generic_name", "substance_name"):
                nomes = metadados.get(campo)
                if isinstance(nomes, list):
                    campos_de_identidade.extend(
                        f" | {campo}={nome.strip().replace('|', ' ')}"
                        for nome in nomes if isinstance(nome, str) and nome.strip()
                    )
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
            evidencias=[
                EvidenciaDocumental(
                    identificador=identificador,
                    referencia=(
                        f"openFDA Drug Label | termo={termo_em_ingles} | id={identificador} | "
                        f"data={data_da_bula} | secao={secao}" + "".join(campos_de_identidade)
                    ),
                    trecho_ou_dado=trecho,
                    origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                )
            ],
        )

    def consultar_bula(self, nome_do_medicamento: str) -> ResultadoDeConsultaDeFonte:
        """Consulta apenas o nome do medicamento na openFDA Drug Label."""
        return self._consultar(nome_do_medicamento)

    def consultar_interacao(self, medicamento: str, outro_medicamento: str) -> ResultadoDeConsultaDeFonte:
        return self._consultar(medicamento, traduzir_medicamento_para_openfda(outro_medicamento))

    def _consultar(self, nome_do_medicamento: str, outro_termo: str | None = None) -> ResultadoDeConsultaDeFonte:
        termo = traduzir_medicamento_para_openfda(nome_do_medicamento)
        if not termo:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                mensagem_de_diagnostico="Nome do medicamento nao informado.",
            )
        if self._modo_de_execucao == "simulado":
            resultado = self._consultar_simulado(termo)
            if not outro_termo or any(
                re.search(r"(?<!\w)" + re.escape(outro_termo) + r"(?!\w)", item.trecho_ou_dado, re.I)
                for item in resultado.evidencias
            ):
                return resultado
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                codigo_de_diagnostico=DiagnosticoDaConsulta.SEM_TRECHO_DO_PAR,
            )

        parametros = {
            "search": f'openfda.generic_name:"{termo}"+openfda.substance_name:"{termo}"',
            "limit": 1,
        }
        cliente = self._cliente_http or httpx.Client(timeout=self._tempo_limite_em_segundos)
        try:
            resposta = cliente.get(self._endereco_base, params=parametros)
        except httpx.TimeoutException:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                mensagem_de_diagnostico="Tempo limite excedido ao consultar openFDA Drug Label.",
            )
        except httpx.HTTPError as erro:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                mensagem_de_diagnostico=f"Falha de transporte ao consultar openFDA ({type(erro).__name__}).",
            )
        finally:
            if self._cliente_http is None:
                cliente.close()

        return self._interpretar_resposta_http(resposta, termo, outro_termo)


def criar_cliente_openfda_real(
    *,
    endereco_base: str = URL_PADRAO_OPENFDA_DRUG_LABEL,
    tempo_limite_em_segundos: float = 15.0,
    cliente_http: httpx.Client | None = None,
    construtor: Any | None = None,
) -> ClienteOpenFdaDrugLabel:
    """Centraliza a criacao do cliente HTTP real da openFDA com suporte a injecao."""
    fabrica = construtor or ClienteOpenFdaDrugLabel
    if cliente_http is not None:
        return fabrica(
            modo_de_execucao="real",
            endereco_base=endereco_base,
            tempo_limite_em_segundos=tempo_limite_em_segundos,
            cliente_http=cliente_http,
        )
    return fabrica(
        modo_de_execucao="real",
        endereco_base=endereco_base,
        tempo_limite_em_segundos=tempo_limite_em_segundos,
    )


def construir_ferramenta_openfda(cliente: ClienteApiExternaDeBulas) -> BaseTool:
    """Constroi a ferramenta `@tool` ligada ao cliente de API externa recebido por parametro."""

    @tool
    def consultar_bula_openfda(nome_do_medicamento: str, outro_medicamento: str | None = None) -> str:
        """[API Externa] Consulta advertencias, contraindicacoes e interacoes na openFDA Drug Label."""
        consultar_par = getattr(cliente, "consultar_interacao", None)
        resultado = (
            consultar_par(nome_do_medicamento, outro_medicamento) if outro_medicamento and callable(consultar_par)
            else cliente.consultar_bula(nome_do_medicamento)
        )
        return resultado.model_dump_json()

    return consultar_bula_openfda
