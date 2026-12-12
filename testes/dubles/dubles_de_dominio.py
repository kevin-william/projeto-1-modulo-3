"""Dubles tipados em memoria para os nove protocolos de dominio.

Cada Duble implementa o mesmo contrato usado em producao, registra as chamadas recebidas
e devolve respostas fixas, permitindo testar um bloco sem os demais.
"""

from __future__ import annotations

from collections.abc import Sequence

from fonte.configuracao.contratos_de_dominio import (
    AfirmacaoVerificada,
    ClassificacaoFactual,
    EstadoDaConsulta,
    EvidenciaDocumental,
    MensagemDaConversa,
    OrigemDaEvidencia,
    RegistroDeMemoria,
    ResultadoDeCoerenciaLogica,
    ResultadoDeConsultaDeFonte,
    ResultadoDeVerificacaoFactual,
)


def criar_resultado_com_uma_evidencia(
    origem: OrigemDaEvidencia, trecho: str
) -> ResultadoDeConsultaDeFonte:
    """Monta um resultado de consulta com uma unica evidencia sintetica."""
    evidencia = EvidenciaDocumental(
        identificador="evidencia-Duble-01",
        referencia="referencia-Duble",
        trecho_ou_dado=trecho,
        origem=origem,
    )
    return ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=origem, evidencias=[evidencia]
    )


class DubleDeClienteApiExternaDeBulas:
    def __init__(self) -> None:
        self.medicamentos_consultados: list[str] = []

    def consultar_bula(self, nome_do_medicamento: str) -> ResultadoDeConsultaDeFonte:
        self.medicamentos_consultados.append(nome_do_medicamento)
        return criar_resultado_com_uma_evidencia(
            OrigemDaEvidencia.API_EXTERNA_OPENFDA, f"Advertencia sintetica de {nome_do_medicamento}."
        )


class DubleDeClienteProtocoloInterno:
    def consultar_severidade(
        self, medicamento_origem: str, medicamento_destino: str
    ) -> ResultadoDeConsultaDeFonte:
        return criar_resultado_com_uma_evidencia(
            OrigemDaEvidencia.REGRA_INTERNA,
            f"Severidade sintetica entre {medicamento_origem} e {medicamento_destino}.",
        )


class DubleDeBuscadorVetorialDeBulas:
    def __init__(self) -> None:
        self.consultas_recebidas: list[tuple[str, int]] = []

    def buscar_trechos(
        self, consulta: str, quantidade_de_resultados: int
    ) -> ResultadoDeConsultaDeFonte:
        self.consultas_recebidas.append((consulta, quantidade_de_resultados))
        return criar_resultado_com_uma_evidencia(
            OrigemDaEvidencia.AMOSTRA_PORTATIL, "Trecho sintetico de bula."
        )


class DubleDeConsultorSqlSeguro:
    def consultar_dados_estruturados(self, pergunta: str) -> ResultadoDeConsultaDeFonte:
        return criar_resultado_com_uma_evidencia(
            OrigemDaEvidencia.CATALOGO_SQLITE, f"Linha sintetica para: {pergunta}"
        )


class DubleDeGerenciadorDeJanelaDeContexto:
    def __init__(self, limite_de_mensagens: int = 4) -> None:
        self.limite_de_mensagens = limite_de_mensagens

    def reduzir_historico(
        self, mensagens: Sequence[MensagemDaConversa]
    ) -> list[MensagemDaConversa]:
        return list(mensagens)[-self.limite_de_mensagens :]


class DubleDeRepositorioDeSessoes:
    def __init__(self) -> None:
        self.turnos: dict[tuple[str, str, str], list[MensagemDaConversa]] = {}

    def registrar_turno(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        mensagens: Sequence[MensagemDaConversa],
    ) -> None:
        chave = (identificador_do_perfil, identificador_da_sessao, identificador_do_turno)
        self.turnos.setdefault(chave, list(mensagens))

    def listar_mensagens(
        self, identificador_do_perfil: str, identificador_da_sessao: str
    ) -> list[MensagemDaConversa]:
        mensagens: list[MensagemDaConversa] = []
        for (perfil, sessao, _), conteudo in self.turnos.items():
            if perfil == identificador_do_perfil and sessao == identificador_da_sessao:
                mensagens.extend(conteudo)
        return mensagens


class DubleDeRepositorioDeMemoriaDeLongoPrazo:
    def __init__(self) -> None:
        self.registros: list[RegistroDeMemoria] = []

    def registrar_memoria(self, registro: RegistroDeMemoria) -> None:
        self.registros.append(registro)

    def recuperar_memorias(
        self, identificador_do_perfil: str, consulta: str, quantidade_de_resultados: int
    ) -> list[RegistroDeMemoria]:
        do_perfil = [r for r in self.registros if r.identificador_do_perfil == identificador_do_perfil]
        return do_perfil[:quantidade_de_resultados]


class DubleDeVerificadorFactual:
    def __init__(self, classificacao: ClassificacaoFactual = ClassificacaoFactual.SUSTENTACAO):
        self.classificacao = classificacao

    def verificar(
        self, resposta: str, evidencias: Sequence[EvidenciaDocumental]
    ) -> ResultadoDeVerificacaoFactual:
        aprovado = self.classificacao == ClassificacaoFactual.SUSTENTACAO
        return ResultadoDeVerificacaoFactual(
            aprovado=aprovado,
            classificacao_geral=self.classificacao,
            afirmacoes=[
                AfirmacaoVerificada(
                    afirmacao=resposta, classificacao=self.classificacao, confianca=0.9
                )
            ],
            modelo_utilizado="Duble-de-verificador",
        )


class DubleDeValidadorDeCoerencia:
    def validar(
        self, resposta: str, evidencias: Sequence[EvidenciaDocumental]
    ) -> ResultadoDeCoerenciaLogica:
        return ResultadoDeCoerenciaLogica(coerente=True, justificativa="Duble sempre coerente.")

