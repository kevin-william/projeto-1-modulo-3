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
    ResumoDeSessao,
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
        self.memoria_pendente: dict[tuple[str, str, str], dict[str, RegistroDeMemoria]] = {}

    def registrar_turno(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        mensagens: Sequence[MensagemDaConversa],
        memorias_pendentes: Sequence[RegistroDeMemoria] = (),
    ) -> None:
        chave = (identificador_do_perfil, identificador_da_sessao, identificador_do_turno)
        if chave in self.turnos:
            if self.turnos[chave] != list(mensagens):
                raise ValueError("Identificador de turno ja utilizado com outro conteudo.")
            return
        self.turnos[chave] = list(mensagens)
        self.memoria_pendente[chave] = {
            memoria.identificador: memoria.model_copy(
                update={"ordem_de_confirmacao": len(self.turnos)}
            )
            for memoria in memorias_pendentes
        }

    def buscar_turno(self, perfil: str, sessao: str, turno: str) -> list[MensagemDaConversa]:
        return list(self.turnos.get((perfil, sessao, turno), []))

    def listar_memorias_pendentes(
        self, perfil: str, sessao: str, turno: str
    ) -> list[RegistroDeMemoria]:
        return list(self.memoria_pendente.get((perfil, sessao, turno), {}).values())

    def confirmar_memoria(self, perfil: str, sessao: str, turno: str, identificador: str) -> None:
        self.memoria_pendente.get((perfil, sessao, turno), {}).pop(identificador, None)

    def listar_mensagens(
        self, identificador_do_perfil: str, identificador_da_sessao: str
    ) -> list[MensagemDaConversa]:
        mensagens: list[MensagemDaConversa] = []
        for (perfil, sessao, _), conteudo in self.turnos.items():
            if perfil == identificador_do_perfil and sessao == identificador_da_sessao:
                mensagens.extend(conteudo)
        return mensagens

    def listar_sessoes(
        self, identificador_do_perfil: str, modo: str
    ) -> list[ResumoDeSessao]:
        if not identificador_do_perfil or not modo:
            return []
        prefixo = f"streamlit:{modo}:"
        agregado: dict[str, tuple[int, int, int]] = {}
        for ordem, ((perfil, sessao, _), conteudo) in enumerate(self.turnos.items(), start=1):
            if perfil != identificador_do_perfil or not sessao.startswith(prefixo):
                continue
            curto = sessao[len(prefixo) :]
            if not curto:
                continue
            msgs_ant, turnos_ant, _ = agregado.get(sessao, (0, 0, 0))
            agregado[sessao] = (msgs_ant + len(conteudo), turnos_ant + 1, ordem)
        ordenado = sorted(agregado.items(), key=lambda item: (-item[1][2], item[0]))
        return [
            ResumoDeSessao(
                identificador_completo=sessao,
                identificador_da_sessao=sessao[len(prefixo) :],
                identificador_do_perfil=identificador_do_perfil,
                modo=modo,
                quantidade_de_mensagens=total_msgs,
                quantidade_de_turnos=total_turnos,
                ultima_atividade_em=f"ordem:{ultima_ordem}",
            )
            for sessao, (total_msgs, total_turnos, ultima_ordem) in ordenado
        ]


class DubleDeRepositorioDeMemoriaDeLongoPrazo:
    def __init__(self) -> None:
        self.registros: list[RegistroDeMemoria] = []

    def registrar_memoria(self, registro: RegistroDeMemoria) -> None:
        for indice, anterior in enumerate(self.registros):
            if (
                anterior.identificador_do_perfil == registro.identificador_do_perfil
                and anterior.identificador == registro.identificador
            ):
                if registro.ordem_de_confirmacao >= anterior.ordem_de_confirmacao:
                    self.registros[indice] = registro
                return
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

