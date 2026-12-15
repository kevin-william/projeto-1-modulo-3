"""Protocolos neutros que definem as fronteiras entre os blocos do sistema.

Este modulo usa apenas a biblioteca padrao e os contratos de dominio. Nenhum tipo de
LangChain, FAISS, SQLite ou HTTP aparece nas assinaturas: os adaptadores implementam
estes protocolos e os consumidores recebem as dependencias por parametro.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from fonte.configuracao.contratos_de_dominio import (
    EvidenciaDocumental,
    MensagemDaConversa,
    RegistroDeMemoria,
    ResultadoDeCoerenciaLogica,
    ResultadoDeConsultaDeFonte,
    ResultadoDeLeituraDePerfil,
    ResultadoDeVerificacaoFactual,
    ResumoDeSessao,
)


@runtime_checkable
class ClienteApiExternaDeBulas(Protocol):
    """Consulta bulas em uma API publica externa (openFDA Drug Label)."""

    def consultar_bula(self, nome_do_medicamento: str) -> ResultadoDeConsultaDeFonte: ...


@runtime_checkable
class ClienteProtocoloInterno(Protocol):
    """Consulta o servico interno de protocolo clinico de severidade."""

    def consultar_severidade(
        self, medicamento_origem: str, medicamento_destino: str
    ) -> ResultadoDeConsultaDeFonte: ...


@runtime_checkable
class BuscadorVetorialDeBulas(Protocol):
    """Recupera trechos de bulas por similaridade semantica."""

    def buscar_trechos(
        self, consulta: str, quantidade_de_resultados: int
    ) -> ResultadoDeConsultaDeFonte: ...


@runtime_checkable
class ConsultorSqlSeguro(Protocol):
    """Executa consultas estruturadas somente leitura sobre tabelas autorizadas."""

    def consultar_dados_estruturados(self, pergunta: str) -> ResultadoDeConsultaDeFonte: ...


@runtime_checkable
class GerenciadorDeJanelaDeContexto(Protocol):
    """Reduz o historico para caber no orcamento de contexto do modelo."""

    def reduzir_historico(
        self, mensagens: Sequence[MensagemDaConversa]
    ) -> list[MensagemDaConversa]: ...


@runtime_checkable
class RepositorioDeSessoes(Protocol):
    """Persiste e recupera turnos confirmados por perfil e sessao."""

    def registrar_turno(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        mensagens: Sequence[MensagemDaConversa],
        memorias_pendentes: Sequence[RegistroDeMemoria] = (),
    ) -> None: ...

    def buscar_turno(
        self, identificador_do_perfil: str, identificador_da_sessao: str, identificador_do_turno: str
    ) -> list[MensagemDaConversa]: ...

    def listar_memorias_pendentes(
        self, identificador_do_perfil: str, identificador_da_sessao: str, identificador_do_turno: str
    ) -> list[RegistroDeMemoria]: ...

    def confirmar_memoria(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        identificador_da_memoria: str,
    ) -> None: ...

    def listar_mensagens(
        self, identificador_do_perfil: str, identificador_da_sessao: str
    ) -> list[MensagemDaConversa]: ...

    def listar_sessoes(
        self, identificador_do_perfil: str, modo: str
    ) -> list[ResumoDeSessao]: ...


@runtime_checkable
class RepositorioDeMemoriaDeLongoPrazo(Protocol):
    """Guarda e recupera memorias de longo prazo isoladas por perfil."""

    def registrar_memoria(self, registro: RegistroDeMemoria) -> None: ...

    def recuperar_memorias(
        self, identificador_do_perfil: str, consulta: str, quantidade_de_resultados: int
    ) -> list[RegistroDeMemoria]: ...


@runtime_checkable
class VerificadorFactual(Protocol):
    """Classifica afirmacoes da resposta frente as evidencias recuperadas."""

    def verificar(
        self, resposta: str, evidencias: Sequence[EvidenciaDocumental]
    ) -> ResultadoDeVerificacaoFactual: ...


@runtime_checkable
class ValidadorDeCoerencia(Protocol):
    """Valida a coerencia logica interna da resposta."""

    def validar(
        self, resposta: str, evidencias: Sequence[EvidenciaDocumental]
    ) -> ResultadoDeCoerenciaLogica: ...


@runtime_checkable
class RepositorioDePerfis(Protocol):
    """Consulta o contexto declarado de perfis sinteticos de forma consistente."""

    def obter_contexto_do_perfil(
        self, identificador_do_perfil: str
    ) -> ResultadoDeLeituraDePerfil: ...
