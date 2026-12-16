"""Text-to-Query seguro sobre SQLite somente leitura com `set_authorizer`."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal, Self

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from fonte.configuracao.contratos_de_dominio import (
    DiagnosticoDaConsulta,
    EstadoDaConsulta,
    EvidenciaDocumental,
    NivelDeGravidade,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import ConsultorSqlSeguro
from fonte.ferramentas.ferramentas_fixas import (
    gerar_chave_canonica_do_par,
    normalizar_texto_de_medicamento,
)

TABELAS_AUTORIZADAS_SQL: frozenset[str] = frozenset({"medicamentos", "interacoes_registradas"})
LIMITE_MAXIMO_DE_LINHAS_SQL = 20
MEDICAMENTOS_CONSULTAVEIS: tuple[str, ...] = (
    "varfarina",
    "ibuprofeno",
    "acido acetilsalicilico",
    "omeprazol",
    "clopidogrel",
    "dipirona",
    "paracetamol",
    "etoricoxibe",
    "desloratadina",
    "losartana",
)

SELECAO_DE_INTERACOES = (
    "SELECT chave_canonica_do_par, medicamento_origem, medicamento_destino, "
    "nivel_de_gravidade, resumo_clinico, referencia_da_fonte, trecho_de_sustentacao "
    "FROM interacoes_registradas"
)
SELECAO_DE_MEDICAMENTOS = (
    "SELECT nome_padronizado, principio_ativo, classe_terapeutica, via_de_administracao, "
    "referencia_da_bula FROM medicamentos"
)


class FiltrosDaConsultaEstruturada(BaseModel):
    """Filtros do catalogo que o modelo pode preencher, sem acesso a expressoes SQL."""

    model_config = ConfigDict(extra="forbid")

    tabela: Literal["medicamentos", "interacoes_registradas"]
    medicamento: str | None = Field(default=None, min_length=1)
    outro_medicamento: str | None = Field(default=None, min_length=1)
    nivel_de_gravidade: NivelDeGravidade | None = None

    @model_validator(mode="after")
    def validar_combinacoes(self) -> Self:
        if self.tabela == "medicamentos" and (
            self.outro_medicamento is not None or self.nivel_de_gravidade is not None
        ):
            raise ValueError("Par de medicamentos e gravidade se aplicam apenas a interacoes.")
        if self.outro_medicamento is not None and self.medicamento is None:
            raise ValueError("O segundo medicamento exige o primeiro.")
        return self


def montar_consulta_parametrizada(
    filtros: FiltrosDaConsultaEstruturada,
) -> tuple[str, tuple[Any, ...]]:
    """Monta um SELECT fixo com os valores dos filtros vinculados por parametros."""
    condicoes: list[str] = []
    valores: list[str] = []
    if filtros.tabela == "medicamentos":
        selecao = SELECAO_DE_MEDICAMENTOS
        if filtros.medicamento is not None:
            condicoes.append("nome_padronizado = ?")
            valores.append(normalizar_texto_de_medicamento(filtros.medicamento))
    else:
        selecao = SELECAO_DE_INTERACOES
        if filtros.medicamento is not None and filtros.outro_medicamento is not None:
            condicoes.append("chave_canonica_do_par = ?")
            valores.append(
                gerar_chave_canonica_do_par(filtros.medicamento, filtros.outro_medicamento)
            )
        elif filtros.medicamento is not None:
            farmaco = normalizar_texto_de_medicamento(filtros.medicamento)
            condicoes.append("(medicamento_origem = ? OR medicamento_destino = ?)")
            valores.extend((farmaco, farmaco))
        if filtros.nivel_de_gravidade is not None:
            condicoes.append("nivel_de_gravidade = ?")
            valores.append(filtros.nivel_de_gravidade.value)

    clausula_where = " WHERE " + " AND ".join(condicoes) if condicoes else ""
    return f"{selecao}{clausula_where} LIMIT 10", tuple(valores)


class ErroDeConsultaSqlNaoAutorizada(ValueError):
    """Consulta SQL violou as regras de seguranca ou tabelas autorizadas."""


def validar_consulta_sql_somente_leitura(consulta_sql: str) -> str:
    """Valida que a consulta e um unico SELECT simples sem operacoes proibidas."""
    consulta_limpa = consulta_sql.strip().rstrip(";").strip()
    if not consulta_limpa:
        raise ErroDeConsultaSqlNaoAutorizada("Consulta SQL vazia nao e permitida.")
    if ";" in consulta_limpa or "--" in consulta_limpa or "/*" in consulta_limpa:
        raise ErroDeConsultaSqlNaoAutorizada(
            "Multiplas instrucoes ou comentarios SQL nao sao permitidos."
        )
    if not re.match(r"^\s*SELECT\b", consulta_limpa, flags=re.IGNORECASE):
        raise ErroDeConsultaSqlNaoAutorizada("Apenas instrucoes SELECT sao autorizadas.")
    palavras_proibidas = re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
        flags=re.IGNORECASE,
    )
    if palavras_proibidas.search(consulta_limpa):
        raise ErroDeConsultaSqlNaoAutorizada("Operacao de escrita ou administracao bloqueada.")
    if not re.search(r"\bLIMIT\b", consulta_limpa, flags=re.IGNORECASE):
        consulta_limpa = f"{consulta_limpa} LIMIT {LIMITE_MAXIMO_DE_LINHAS_SQL}"
    return consulta_limpa


def criar_autorizador_sqlite(
    tabelas_permitidas: frozenset[str] = TABELAS_AUTORIZADAS_SQL,
    registro_de_bloqueio: list[str] | None = None,
):
    """Retorna funcao de autorizacao SQLite permitindo leitura apenas das tabelas autorizadas."""

    def autorizador(
        acao: int,
        arg1: str | None,
        arg2: str | None,
        nome_do_banco: str | None,
        gatilho_ou_visao: str | None,
    ) -> int:
        if acao == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if acao == sqlite3.SQLITE_READ:
            if arg1 in tabelas_permitidas:
                return sqlite3.SQLITE_OK
            if registro_de_bloqueio is not None:
                registro_de_bloqueio.append(f"leitura_proibida:{arg1}")
            return sqlite3.SQLITE_DENY
        if acao == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK
        if registro_de_bloqueio is not None:
            registro_de_bloqueio.append(f"acao_proibida:{acao}")
        return sqlite3.SQLITE_DENY

    return autorizador


def traduzir_pergunta_para_sql_seguro(
    pergunta: str,
    modelo_de_linguagem: BaseChatModel | None = None,
) -> tuple[str, tuple[Any, ...]]:
    """Traduz pergunta em linguagem natural para SQL parametrizado seguro."""
    pergunta_normalizada = normalizar_texto_de_medicamento(pergunta)
    farmacos_citados = [
        nome for nome in MEDICAMENTOS_CONSULTAVEIS if nome in pergunta_normalizada
    ]

    if len(farmacos_citados) >= 2:
        return montar_consulta_parametrizada(FiltrosDaConsultaEstruturada(
            tabela="interacoes_registradas",
            medicamento=farmacos_citados[0],
            outro_medicamento=farmacos_citados[1],
        ))

    if len(farmacos_citados) == 1:
        tabela = (
            "interacoes_registradas"
            if any(p in pergunta_normalizada for p in ("interac", "risco", "combina"))
            else "medicamentos"
        )
        return montar_consulta_parametrizada(
            FiltrosDaConsultaEstruturada(tabela=tabela, medicamento=farmacos_citados[0])
        )

    if modelo_de_linguagem is not None:
        esquema = json.dumps(FiltrosDaConsultaEstruturada.model_json_schema(), ensure_ascii=False)
        mensagens = [
            SystemMessage(
                content=(
                    "Converta a pergunta em filtros JSON para o catalogo somente leitura. "
                    "Use apenas o esquema abaixo e devolva somente o objeto JSON. "
                    "Nao produza SQL. Use campos opcionais apenas se solicitados.\n"
                    f"{esquema}"
                )
            ),
            HumanMessage(content=f"Pergunta: {pergunta}"),
        ]
        resposta = modelo_de_linguagem.invoke(mensagens)
        try:
            filtros = FiltrosDaConsultaEstruturada.model_validate_json(resposta.text)
        except ValidationError:
            pass
        else:
            return montar_consulta_parametrizada(filtros)

    if "grave" in pergunta_normalizada or "interac" in pergunta_normalizada:
        return montar_consulta_parametrizada(FiltrosDaConsultaEstruturada(
            tabela="interacoes_registradas", nivel_de_gravidade=NivelDeGravidade.GRAVE
        ))

    return montar_consulta_parametrizada(FiltrosDaConsultaEstruturada(tabela="medicamentos"))


class ConsultorSqlSeguroEmSqlite:
    """Implementa `ConsultorSqlSeguro` com conexao somente leitura e `set_authorizer`."""

    def __init__(
        self,
        caminho_do_banco: Path,
        modelo_de_linguagem: BaseChatModel | None = None,
        tempo_limite_em_segundos: float = 1.0,
        passos_por_verificacao: int = 1000,
    ) -> None:
        self._caminho_do_banco = Path(caminho_do_banco)
        self._modelo_de_linguagem = modelo_de_linguagem
        self._tempo_limite_em_segundos = tempo_limite_em_segundos
        self._passos_por_verificacao = passos_por_verificacao

    def executar_consulta_sql_autorizada(
        self,
        consulta_sql: str,
        parametros: tuple[Any, ...] = (),
    ) -> ResultadoDeConsultaDeFonte:
        """Executa consulta SELECT validada sobre o banco SQLite em modo somente leitura."""
        if not self._caminho_do_banco.is_file():
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.CATALOGO_SQLITE,
                mensagem_de_diagnostico=(
                    f"Banco SQLite nao encontrado em '{self._caminho_do_banco}'."
                ),
            )

        consulta_validada = validar_consulta_sql_somente_leitura(consulta_sql)
        uri_somente_leitura = f"{self._caminho_do_banco.resolve().as_uri()}?mode=ro"
        conexao = sqlite3.connect(uri_somente_leitura, uri=True)
        try:
            conexao.row_factory = sqlite3.Row
            conexao.execute("PRAGMA query_only = ON;")
            bloqueios_registrados: list[str] = []
            conexao.set_authorizer(
                criar_autorizador_sqlite(registro_de_bloqueio=bloqueios_registrados)
            )
            inicio = time.monotonic()

            def verificar_orcamento() -> int:
                if (time.monotonic() - inicio) > self._tempo_limite_em_segundos:
                    return 1
                return 0

            conexao.set_progress_handler(verificar_orcamento, self._passos_por_verificacao)
            cursor = conexao.execute(consulta_validada, parametros)
            linhas = cursor.fetchmany(LIMITE_MAXIMO_DE_LINHAS_SQL)
        except sqlite3.DatabaseError as erro:
            mensagem_erro = str(erro)
            if bloqueios_registrados or "not authorized" in mensagem_erro.lower():
                raise ErroDeConsultaSqlNaoAutorizada(
                    f"Acesso SQL bloqueado pelo autorizador do SQLite: {mensagem_erro}"
                ) from erro
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.CATALOGO_SQLITE,
                mensagem_de_diagnostico=f"Consulta SQL interrompida ou invalida: {mensagem_erro}",
            )
        finally:
            conexao.close()

        if not linhas:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.CATALOGO_SQLITE,
                mensagem_de_diagnostico="Consulta executada sem registros correspondentes.",
            )

        evidencias = [
            EvidenciaDocumental(
                identificador=f"sqlite-linha-{indice}",
                referencia=f"SQLite ({self._caminho_do_banco.name}) | consulta autorizada",
                trecho_ou_dado=json.dumps(dict(linha), ensure_ascii=False),
                origem=OrigemDaEvidencia.CATALOGO_SQLITE,
            )
            for indice, linha in enumerate(linhas, start=1)
        ]
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=OrigemDaEvidencia.CATALOGO_SQLITE,
            evidencias=evidencias,
        )

    def consultar_dados_estruturados(self, pergunta: str) -> ResultadoDeConsultaDeFonte:
        """Traduz pergunta em linguagem natural e executa SQL seguro somente leitura."""
        consulta_sql, parametros = traduzir_pergunta_para_sql_seguro(
            pergunta, self._modelo_de_linguagem
        )
        return self.executar_consulta_sql_autorizada(consulta_sql, parametros)

    def consultar_interacao(self, medicamento: str, outro_medicamento: str) -> ResultadoDeConsultaDeFonte:
        consulta, parametros = montar_consulta_parametrizada(FiltrosDaConsultaEstruturada(
            tabela="interacoes_registradas", medicamento=medicamento, outro_medicamento=outro_medicamento,
        ))
        resultado = self.executar_consulta_sql_autorizada(consulta, parametros)
        if resultado.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS:
            resultado.codigo_de_diagnostico = DiagnosticoDaConsulta.SEM_TRECHO_DO_PAR
        return resultado


def construir_ferramenta_consulta_sql(consultor: ConsultorSqlSeguro) -> BaseTool:
    """Constroi ferramenta `@tool` ligada ao consultor SQL recebido por parametro."""

    @tool
    def consultar_dados_estruturados_de_medicamentos(
        pergunta: str, medicamento: str | None = None, outro_medicamento: str | None = None,
    ) -> str:
        """[Text-to-Query] Consulta dados estruturados de medicamentos e interacoes no SQLite."""
        consultar_par = getattr(consultor, "consultar_interacao", None)
        resultado = (
            consultar_par(medicamento, outro_medicamento)
            if medicamento and outro_medicamento and callable(consultar_par)
            else consultor.consultar_dados_estruturados(pergunta)
        )
        return resultado.model_dump_json()

    return consultar_dados_estruturados_de_medicamentos
