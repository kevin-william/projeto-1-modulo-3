"""Interface Streamlit conectada exclusivamente ao OrquestradorDeConversa."""

from __future__ import annotations

import atexit
import hashlib
import json
import queue
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from fonte.adaptadores import ErroDoProvedorDeModelo
from fonte.adaptadores.adaptador_modelo_simulado import (
    AdaptadorModeloSimulado,
    identificar_medicamentos_no_texto,
    normalizar_para_comparacao,
)
from fonte.adaptadores.fabrica_de_modelos import FabricaDeModelos
from fonte.agente.construtor_do_agente import (
    construir_agente_react,
    construir_conjunto_de_ferramentas_do_agente,
)
from fonte.agente.orquestrador_de_conversa import (
    ErroDeContextoDePerfil,
    OrquestradorDeConversa,
)
from fonte.cache import RepositorioDeCacheNliSqlite
from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    carregar_configuracao_do_sistema,
)
from fonte.configuracao.contratos_de_dominio import (
    ComparacaoFactualComEvidencia,
    DiagnosticoDaConsulta,
    DecisaoDeRevisao,
    EstadoDaConsulta,
    EstadoDaLeituraDePerfil,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    PapelDaMensagem,
    RegistroDeMemoria,
    ResultadoDeCoerenciaLogica,
    ResultadoDeConsultaDeFonte,
    RespostaDaConsulta,
    ResultadoDeVerificacaoFactual,
    ResumoDeSessao,
    StatusDeIdentificacaoDeMedicamento,
)
from fonte.configuracao.protocolos_de_dominio import (
    ClienteApiExternaDeBulas,
    ClienteProtocoloInterno,
)
from fonte.ferramentas.ferramenta_api_externa import (
    ClienteOpenFdaDrugLabel,
    criar_cliente_openfda_real,
)
from fonte.ferramentas.buscador_pgvector import construir_buscador_pgvector
from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss
from fonte.ferramentas.ferramenta_consulta_sql import ConsultorSqlSeguroEmSqlite
from fonte.ferramentas.servico_interno_protocolo import (
    ClienteHttpProtocoloInterno,
    ServidorDeProtocoloClinicoInterno,
)
from fonte.memoria.catalogo_medicamentos_faiss import (
    ResultadoDaSincronizacaoDoCatalogo,
    sincronizar_catalogo_com_tolerancia_a_falha,
)
from fonte.memoria.checkpoints_do_grafo import AdmissaoDeTurnos, ExecucaoEmAndamento, criar_checkpointer_local
from fonte.memoria.reconhecedor_de_intencao import consulta_exclusiva_de_medicamentos_cadastrados
from fonte.memoria.gerenciador_de_janela import GerenciadorDeJanelaComPoda
from fonte.memoria.memoria_de_longo_prazo import MemoriaDeLongoPrazoSqlite
from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.observabilidade.registrador_de_execucao import (
    EstadoDeProgresso,
    EtapaDeProgresso,
    EventoDeProgresso,
    RastreadorDeCache,
    sanitizar_texto_de_evento,
)
from fonte.verificacao.validador_de_coerencia import ValidadorDeCoerenciaLogica
from fonte.verificacao.verificador_factual import construir_verificador_factual
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados

ROTULOS_DE_ORIGEM: dict[str, str] = {
    OrigemDaEvidencia.ACERVO_INTEGRAL.value: "Acervo integral de bulas (FAISS)",
    OrigemDaEvidencia.AMOSTRA_PORTATIL.value: "Amostra portátil de bulas (FAISS)",
    OrigemDaEvidencia.CATALOGO_SQLITE.value: "Catálogo estruturado (SQLite)",
    OrigemDaEvidencia.API_EXTERNA_OPENFDA.value: "API pública openFDA Drug Label",
    OrigemDaEvidencia.REGRA_INTERNA.value: "Protocolo clínico interno",
}

ROTULOS_DE_FERRAMENTA_NO_PROGRESSO: dict[str, str] = {
    "buscar_trechos_de_bulas": "busca em bulas (FAISS)",
    "consultar_dados_estruturados_de_medicamentos": "catálogo estruturado (SQLite)",
    "consultar_bula_openfda": "API openFDA",
    "consultar_protocolo_clinico_interno": "protocolo clínico interno",
}


def formatar_mensagem_de_progresso(evento: EventoDeProgresso) -> str:
    """Converte um EventoDeProgresso em texto curto e seguro, sem dados pessoais."""
    if evento.etapa in (EtapaDeProgresso.COORDENACAO, EtapaDeProgresso.REVISAO, EtapaDeProgresso.GUARDRAIL):
        return evento.mensagem_curta
    if evento.etapa == EtapaDeProgresso.CONSULTA_FONTE:
        nome_fonte = ROTULOS_DE_FERRAMENTA_NO_PROGRESSO.get(
            evento.componente, evento.componente or "fonte auxiliar"
        )
        if evento.estado == EstadoDeProgresso.INICIO:
            return f"Consultando {nome_fonte}..."
        if evento.estado == EstadoDeProgresso.CONCLUSAO:
            return f"Consulta concluída: {nome_fonte}."
        return f"Falha ao consultar {nome_fonte}."

    mapa = {
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.INICIO): "Preparando contexto da conversa...",
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.CONCLUSAO): "Contexto preparado.",
        (EtapaDeProgresso.PREPARACAO_CONTEXTO, EstadoDeProgresso.FALHA): "Falha ao preparar o contexto.",
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.INICIO): "Consultando modelo e ferramentas...",
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.CONCLUSAO): "Resposta preliminar recebida.",
        (EtapaDeProgresso.EXECUCAO_AGENTE, EstadoDeProgresso.FALHA): "Falha durante a execução do agente.",
        (EtapaDeProgresso.VERIFICACAO, EstadoDeProgresso.INICIO): "Verificando evidências e coerência lógica...",
        (EtapaDeProgresso.VERIFICACAO, EstadoDeProgresso.CONCLUSAO): "Verificação concluída.",
        (EtapaDeProgresso.VERIFICACAO, EstadoDeProgresso.FALHA): "Falha na verificação factual ou lógica.",
        (EtapaDeProgresso.PERSISTENCIA, EstadoDeProgresso.INICIO): "Salvando turno no histórico...",
        (EtapaDeProgresso.PERSISTENCIA, EstadoDeProgresso.CONCLUSAO): "Turno salvo no histórico.",
        (EtapaDeProgresso.PERSISTENCIA, EstadoDeProgresso.FALHA): "Falha ao salvar o turno.",
    }
    return mapa.get((evento.etapa, evento.estado), "Processando consulta...")


def executar_turno_com_progresso(
    orquestrador: OrquestradorDeConversa,
    *,
    identificador_do_perfil: str,
    identificador_da_sessao: str,
    identificador_do_turno: str,
    consulta: str,
    solicitar_revisao: bool = False,
) -> tuple[RespostaDaConsulta, list[EventoDeProgresso]]:
    """Executa o turno em thread dedicada e consome eventos de progresso na thread Streamlit."""
    fila_de_eventos: queue.Queue[EventoDeProgresso] = queue.Queue()
    resultado_do_turno: dict[str, Any] = {}
    eventos_do_turno: list[EventoDeProgresso] = []

    def enfileirar_evento(evento: EventoDeProgresso) -> None:
        if (
            evento.identificador_do_perfil != identificador_do_perfil
            or evento.identificador_da_sessao != identificador_da_sessao
            or evento.identificador_do_turno != identificador_do_turno
        ):
            return
        fila_de_eventos.put(evento)

    def executar_em_segundo_plano() -> None:
        try:
            conversar = getattr(orquestrador, "conversar_estruturado", orquestrador.conversar)
            resposta = conversar(
                identificador_do_perfil=identificador_do_perfil,
                identificador_da_sessao=identificador_da_sessao,
                identificador_do_turno=identificador_do_turno,
                consulta=consulta,
                observador_de_progresso=enfileirar_evento,
                **({"solicitar_revisao": True} if solicitar_revisao else {}),
            )
            resultado_do_turno["resposta"] = (
                resposta if isinstance(resposta, RespostaDaConsulta) else RespostaDaConsulta(texto=resposta)
            )
        except BaseException as erro:  # noqa: BLE001
            resultado_do_turno["erro"] = erro

    trabalhador = threading.Thread(target=executar_em_segundo_plano, daemon=True)
    trabalhador.start()

    with st.status("Iniciando processamento da consulta...", expanded=True) as indicador:
        while trabalhador.is_alive() or not fila_de_eventos.empty():
            try:
                evento = fila_de_eventos.get(timeout=0.05)
            except queue.Empty:
                continue
            eventos_do_turno.append(evento)
            mensagem = formatar_mensagem_de_progresso(evento)
            indicador.update(label=mensagem, state="running")
            st.write(f"- {mensagem}")

        trabalhador.join()
        while not fila_de_eventos.empty():
            evento = fila_de_eventos.get_nowait()
            eventos_do_turno.append(evento)
            mensagem = formatar_mensagem_de_progresso(evento)
            st.write(f"- {mensagem}")

        if "erro" in resultado_do_turno:
            indicador.update(
                label="Não foi possível concluir a consulta.",
                state="error",
                expanded=True,
            )
            raise resultado_do_turno["erro"]

        aguardando = resultado_do_turno["resposta"].revisao_pendente is not None
        indicador.update(
            label="Aguardando revisão humana." if aguardando else "Consulta concluída.",
            state="complete",
            expanded=False,
        )

    return resultado_do_turno["resposta"], eventos_do_turno


def renderizar_revisao_pendente(orquestrador: OrquestradorDeConversa, perfil: str, sessao: str) -> None:
    pendente = orquestrador.revisao_pendente(perfil, sessao)
    if pendente is None:
        return
    st.warning(pendente.motivo)
    st.text(pendente.proposta)
    for referencia in pendente.referencias:
        st.text(sanitizar_texto_de_evento(referencia, limite_de_caracteres=320))
    with st.form(f"revisao_{pendente.identificador}"):
        revisor = st.text_input("Nome ou identificador do revisor")
        justificativa = st.text_area("Justificativa")
        texto_editado = st.text_area("Texto revisado", value=pendente.proposta)
        acoes = {
            "aprovar": st.form_submit_button("Aprovar publicação"),
            "rejeitar": st.form_submit_button("Rejeitar proposta"),
            "editar": st.form_submit_button("Reverificar e publicar edição"),
        }
    for acao, escolhida in acoes.items():
        if not escolhida:
            continue
        try:
            orquestrador.revisar_turno(
                perfil, sessao, pendente.identificador,
                DecisaoDeRevisao(
                    acao=acao, revisor=revisor, justificativa=justificativa,
                    texto_editado=texto_editado if acao == "editar" else "",
                ),
            )
        except (ValueError, ExecucaoEmAndamento) as erro:
            st.error(sanitizar_texto_de_evento(str(erro)))
        else:
            st.rerun()


@dataclass
class RegistroDeChamadaDeFerramenta:
    """Evento observável e sanitizado de uma chamada de ferramenta no turno."""

    nome: str
    argumentos_sanitizados: str
    retorno_sanitizado: str
    estado_da_consulta: str = ""
    origem_da_evidencia: str = ""
    referencias: list[str] = field(default_factory=list)
    justificativa_curta: str = ""
    diagnostico: str = ""
    quantidade_recuperada: int = 0
    quantidade_selecionada: int = 0
    triagem: list[str] = field(default_factory=list)
    identificadores_de_evidencias: list[str] = field(default_factory=list)
    escopo_documental: str = ""


@dataclass
class RegistroDeInspecaoDoTurno:
    """Resumo observável de ferramentas, evidências e verificação de um turno."""

    chamadas_de_ferramentas: list[RegistroDeChamadaDeFerramenta] = field(default_factory=list)
    origens_das_evidencias: list[str] = field(default_factory=list)
    referencias_citadas: list[str] = field(default_factory=list)
    verificacao_factual: ResultadoDeVerificacaoFactual | None = None
    coerencia_logica: ResultadoDeCoerenciaLogica | None = None
    aprovado: bool = False
    resumo_da_verificacao: str = ""


class ObservadorDeTurnoDaInterface:
    """Captura eventos observáveis do agente e dos verificadores durante um turno."""

    def __init__(self, segredos_a_ocultar: tuple[str, ...] = ()) -> None:
        self._segredos_a_ocultar = segredos_a_ocultar
        self.mensagens_do_ultimo_turno: list[BaseMessage] = []
        self.verificacao_factual_atual: ResultadoDeVerificacaoFactual | None = None
        self.coerencia_logica_atual: ResultadoDeCoerenciaLogica | None = None
        self.fontes_e_referencias_da_verificacao: list[tuple[str, str]] = []
        self.chaves_das_evidencias_selecionadas: set[str] = set()
        self.chaves_das_evidencias_fora_do_escopo: set[str] = set()

    def reiniciar_turno(self) -> None:
        """Limpa o estado temporário antes de executar uma nova consulta."""
        self.mensagens_do_ultimo_turno = []
        self.verificacao_factual_atual = None
        self.coerencia_logica_atual = None
        self.fontes_e_referencias_da_verificacao = []
        self.chaves_das_evidencias_selecionadas = set()
        self.chaves_das_evidencias_fora_do_escopo = set()

    def registrar_mensagens(self, mensagens: Sequence[BaseMessage]) -> None:
        """Registra as mensagens produzidas pela invocação do agente."""
        self.mensagens_do_ultimo_turno = list(mensagens)

    def registrar_evidencias_da_verificacao(self, evidencias: Sequence[EvidenciaDocumental]) -> None:
        self.chaves_das_evidencias_selecionadas = {
            self._chave_da_evidencia(item) for item in evidencias
        }
        self.fontes_e_referencias_da_verificacao = [
            (item.origem.value, sanitizar_texto_de_evento(
                item.referencia, self._segredos_a_ocultar, limite_de_caracteres=320,
            ))
            for item in evidencias
        ]

    def registrar_evidencias_fora_do_escopo(self, evidencias: Sequence[EvidenciaDocumental]) -> None:
        self.chaves_das_evidencias_fora_do_escopo.update(
            self._chave_da_evidencia(item) for item in evidencias
        )

    @staticmethod
    def _chave_da_evidencia(item: EvidenciaDocumental) -> str:
        return hashlib.sha256(json.dumps([
            item.origem.value, item.identificador, item.referencia, item.trecho_ou_dado,
        ]).encode()).hexdigest()

    def registrar_verificacao_factual(self, resultado: ResultadoDeVerificacaoFactual) -> None:
        """Registra o resultado emitido pelo verificador factual."""
        def sanitizar(texto: str) -> str:
            return sanitizar_texto_de_evento(texto, self._segredos_a_ocultar, limite_de_caracteres=None)

        def sanitizar_comparacao(comparacao: ComparacaoFactualComEvidencia) -> ComparacaoFactualComEvidencia:
            evidencia = comparacao.evidencia
            return comparacao.model_copy(update={
                "evidencia": evidencia.model_copy(update={
                    "identificador": sanitizar(evidencia.identificador),
                    "referencia": sanitizar(evidencia.referencia),
                    "trecho_ou_dado": sanitizar(evidencia.trecho_ou_dado),
                }),
            })

        afirmacoes = []
        for afirmacao in resultado.afirmacoes:
            melhor = afirmacao.melhor_comparacao_sem_sustentacao
            afirmacoes.append(afirmacao.model_copy(update={
                "afirmacao": sanitizar(afirmacao.afirmacao),
                "comparacoes_relevantes": [sanitizar_comparacao(item) for item in afirmacao.comparacoes_relevantes],
                "melhor_comparacao_sem_sustentacao": sanitizar_comparacao(melhor) if melhor else None,
                "identificadores_de_evidencia": [
                    sanitizar(identificador) for identificador in afirmacao.identificadores_de_evidencia
                ],
                "justificativa": sanitizar(afirmacao.justificativa),
            }))
        self.verificacao_factual_atual = resultado.model_copy(update={"afirmacoes": afirmacoes})

    def registrar_coerencia_logica(self, resultado: ResultadoDeCoerenciaLogica) -> None:
        """Registra o resultado emitido pelo validador de coerência lógica."""
        self.coerencia_logica_atual = resultado

    def consolidar_inspecao(self, resposta_exibida: str) -> RegistroDeInspecaoDoTurno:
        """Monta o registro de inspeção sanitizado a partir dos eventos do turno."""
        argumentos_por_identificador: dict[str, tuple[str, str]] = {}
        chamadas: list[RegistroDeChamadaDeFerramenta] = []

        for mensagem in self.mensagens_do_ultimo_turno:
            if mensagem.type == "ai":
                for chamada in getattr(mensagem, "tool_calls", []) or []:
                    identificador = str(chamada.get("id") or "")
                    nome = str(chamada.get("name") or "ferramenta")
                    # Argumentos podem conter dados declarados no perfil ou no chat;
                    # ocultar o conteúdo, mesmo quando nao parecem credenciais.
                    argumentos_limpos = "[Argumentos ocultados para proteger dados declarados]"
                    argumentos_por_identificador[identificador] = (nome, argumentos_limpos)
            elif mensagem.type == "tool":
                identificador = str(getattr(mensagem, "tool_call_id", "") or "")
                nome_registrado, argumentos_limpos = argumentos_por_identificador.get(
                    identificador,
                    (str(getattr(mensagem, "name", "") or "ferramenta"), "[Argumentos ocultados]"),
                )
                conteudo_bruto = (
                    mensagem.content if isinstance(mensagem.content, str) else str(mensagem.content)
                )
                registro = self._construir_registro_de_ferramenta(
                    nome=nome_registrado,
                    argumentos_sanitizados=argumentos_limpos,
                    conteudo_bruto=conteudo_bruto,
                    artefato=mensagem.artifact if isinstance(mensagem, ToolMessage) else None,
                )
                chamadas.append(registro)

        resposta_limitada = resposta_exibida.startswith("Limitação:")
        aprovado = (
            not resposta_limitada
            and self.verificacao_factual_atual is not None
            and self.verificacao_factual_atual.aprovado
            and self.coerencia_logica_atual is not None
            and self.coerencia_logica_atual.coerente
        )
        resumo = self._descrever_estado_de_verificacao(resposta_exibida, aprovado)
        return RegistroDeInspecaoDoTurno(
            chamadas_de_ferramentas=chamadas,
            origens_das_evidencias=list(dict.fromkeys(
                origem for origem, _ in self.fontes_e_referencias_da_verificacao
            )),
            referencias_citadas=list(dict.fromkeys(
                referencia for _, referencia in self.fontes_e_referencias_da_verificacao
            )),
            verificacao_factual=self.verificacao_factual_atual,
            coerencia_logica=self.coerencia_logica_atual,
            aprovado=aprovado,
            resumo_da_verificacao=resumo,
        )

    def _construir_registro_de_ferramenta(
        self, nome: str, argumentos_sanitizados: str, conteudo_bruto: str, artefato: Any = None,
    ) -> RegistroDeChamadaDeFerramenta:
        retorno_limpo = "[Conteúdo bruto omitido; consulte o estado e as referências abaixo]"
        try:
            consulta = ResultadoDeConsultaDeFonte.model_validate_json(conteudo_bruto)
        except (ValueError, TypeError):
            codigo = artefato.get("codigo_de_diagnostico") if isinstance(artefato, dict) else None
            diagnostico = codigo if isinstance(codigo, str) and codigo in {item.value for item in DiagnosticoDaConsulta} else ""
            return RegistroDeChamadaDeFerramenta(
                nome=nome,
                argumentos_sanitizados=argumentos_sanitizados,
                retorno_sanitizado=retorno_limpo,
                diagnostico=diagnostico,
                justificativa_curta=(
                    "Consulta dispensada pelo controle do turno." if diagnostico
                    else f"Ferramenta `{nome}` executada com retorno auxiliar."
                ),
            )

        referencias = [
            sanitizar_texto_de_evento(evidencia.referencia, self._segredos_a_ocultar, limite_de_caracteres=320)
            for evidencia in consulta.evidencias
        ]
        origem = consulta.origem.value
        rotulo_origem = ROTULOS_DE_ORIGEM.get(origem, origem)
        chaves = [self._chave_da_evidencia(item) for item in consulta.evidencias]
        selecionadas = [chave in self.chaves_das_evidencias_selecionadas for chave in chaves]
        diagnostico = consulta.codigo_de_diagnostico
        escopo = artefato.get("escopo_documental") if isinstance(artefato, dict) else ""
        justificativa = (
            f"Consulta em {rotulo_origem} retornou estado `{consulta.estado.value}` "
            f"com {len(consulta.evidencias)} evidência(s)."
        )
        return RegistroDeChamadaDeFerramenta(
            nome=nome,
            argumentos_sanitizados=argumentos_sanitizados,
            retorno_sanitizado=retorno_limpo,
            estado_da_consulta=consulta.estado.value,
            origem_da_evidencia=origem,
            referencias=referencias,
            justificativa_curta=justificativa,
            diagnostico=diagnostico.value if diagnostico else consulta.estado.value,
            quantidade_recuperada=len(selecionadas),
            quantidade_selecionada=sum(selecionadas),
            identificadores_de_evidencias=[
                sanitizar_texto_de_evento(item.identificador, self._segredos_a_ocultar, limite_de_caracteres=120)
                for item in consulta.evidencias
            ],
            escopo_documental=escopo if escopo in ("par", "medicamento") else "",
            triagem=[
                "enviada ao verificador" if selecionada else (
                    "fora do escopo solicitado" if chave in self.chaves_das_evidencias_fora_do_escopo
                    else "não selecionada para a verificação"
                )
                for chave, selecionada in zip(chaves, selecionadas)
            ],
        )

    def _descrever_estado_de_verificacao(self, resposta_exibida: str, aprovado: bool) -> str:
        if aprovado and self.verificacao_factual_atual is not None:
            return (
                f"Verificação automática concluída (resultado factual: {self.verificacao_factual_atual.classificacao_geral.value}; "
                f"coerência: aprovada; modelo: {self.verificacao_factual_atual.modelo_utilizado})"
            )
        if resposta_exibida.startswith("Limitação:"):
            limitacao = resposta_exibida.split("\n\n", 1)[0]
            return f"Bloqueada por verificação — {limitacao}"
        return "Verificação não confirmada para este turno."


class AgenteObservavel:
    """`Proxy` leve para capturar mensagens de ferramentas sem alterar o agente."""

    def __init__(self, agente: Any, observador: ObservadorDeTurnoDaInterface) -> None:
        self._agente = agente
        self._observador = observador

    def invoke(self, entrada: Any, config: Any = None) -> Any:
        resultado = self._agente.invoke(entrada, config=config)
        mensagens = resultado.get("messages", []) if isinstance(resultado, dict) else []
        self._observador.registrar_mensagens(mensagens)
        return resultado

    def registrar_evidencias_fora_do_escopo(self, evidencias: Sequence[EvidenciaDocumental]) -> None:
        self._observador.registrar_evidencias_fora_do_escopo(evidencias)


class VerificadorFactualObservavel:
    """`Proxy` leve para capturar o veredito factual sem alterar o orquestrador."""

    def __init__(self, verificador: Any, observador: ObservadorDeTurnoDaInterface) -> None:
        self._verificador = verificador
        self._observador = observador

    def verificar(
        self,
        resposta: str,
        evidencias: Sequence[EvidenciaDocumental],
        **kwargs: Any,
    ) -> ResultadoDeVerificacaoFactual:
        self._observador.registrar_evidencias_da_verificacao(evidencias)
        resultado = self._verificador.verificar(resposta, evidencias, **kwargs)
        self._observador.registrar_verificacao_factual(resultado)
        return resultado


class ValidadorDeCoerenciaObservavel:
    """`Proxy` leve para capturar o veredito lógico sem alterar o orquestrador."""

    def __init__(self, validador: Any, observador: ObservadorDeTurnoDaInterface) -> None:
        self._validador = validador
        self._observador = observador

    def validar(
        self, resposta: str, evidencias: Sequence[EvidenciaDocumental]
    ) -> ResultadoDeCoerenciaLogica:
        resultado = self._validador.validar(resposta, evidencias)
        self._observador.registrar_coerencia_logica(resultado)
        return resultado


class ClienteOpenFdaSimuladoLocal:
    """Cliente offline determinístico para demonstração da interface em modo simulado."""

    def consultar_bula(self, nome_do_medicamento: str) -> ResultadoDeConsultaDeFonte:
        nome_limpo = normalizar_para_comparacao(nome_do_medicamento).strip()
        if "varfarina" in nome_limpo or "warfarin" in nome_limpo:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
                origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                evidencias=[
                    EvidenciaDocumental(
                        identificador="openfda-simulado-varfarina",
                        referencia="openFDA Drug Label (modo simulado offline) - Warfarin",
                        trecho_ou_dado=(
                            "A varfarina apresenta advertência de risco aumentado de sangramento "
                            "quando associada a anti-inflamatórios não esteroidais."
                        ),
                        origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
                    )
                ],
                mensagem_de_diagnostico="Resposta simulada offline da API openFDA.",
            )
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
            origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
            mensagem_de_diagnostico="Nenhum registro simulado encontrado para o medicamento informado.",
        )


class _DonoDoServidorDeProtocoloLocal:
    """Dono unico por processo para o servidor HTTP de protocolo interno em loopback."""

    def __init__(self) -> None:
        self._trava = threading.Lock()
        self._servidor: ServidorDeProtocoloClinicoInterno | None = None
        self._endereco_base: str | None = None
        self._porta_ativa: int | None = None
        self._atexit_registrado = False

    def obter_endereco(self, porta: int = 0) -> str:
        with self._trava:
            if self._servidor is not None and self._servidor.em_execucao and self._endereco_base:
                return self._endereco_base
            servidor = ServidorDeProtocoloClinicoInterno(porta=porta)
            endereco = servidor.iniciar()
            self._servidor = servidor
            self._endereco_base = endereco
            self._porta_ativa = servidor.porta_ativa
            if not self._atexit_registrado:
                atexit.register(self.encerrar)
                self._atexit_registrado = True
            return endereco

    def encerrar(self) -> None:
        with self._trava:
            servidor = self._servidor
            self._servidor = None
            self._endereco_base = None
            self._porta_ativa = None
        if servidor is not None:
            servidor.encerrar()


_DONO_SERVIDOR_PROTOCOLO = _DonoDoServidorDeProtocoloLocal()


def obter_endereco_do_protocolo_interno(porta: int = 0) -> str:
    """Garante e retorna o endereco loopback do servidor compartilhado do processo."""
    return _DONO_SERVIDOR_PROTOCOLO.obter_endereco(porta=porta)


def encerrar_servidor_de_protocolo_compartilhado() -> None:
    """Encerra o servidor HTTP compartilhado do processo (util em encerramento e testes)."""
    _DONO_SERVIDOR_PROTOCOLO.encerrar()


class ModeloSimuladoParaInterface(AdaptadorModeloSimulado):
    """Modelo simulado que ancora a resposta final diretamente na evidência retornada."""

    def _responder_com_chamada_de_ferramenta(
        self, ferramentas: list[dict[str, Any]], pergunta: str
    ) -> AIMessage:
        pergunta_normalizada = normalizar_para_comparacao(pergunta)
        if "sem evidencia" in pergunta_normalizada or "medicamento inexistente" in pergunta_normalizada:
            return AIMessage(
                content="Não encontrei evidência documental para o medicamento inexistente informado."
            )
        return super()._responder_com_chamada_de_ferramenta(ferramentas, pergunta)

    def _responder_apos_ferramenta(self, mensagens: Sequence[BaseMessage]) -> AIMessage:
        ultima = mensagens[-1]
        conteudo = ultima.content if isinstance(ultima.content, str) else str(ultima.content)
        try:
            consulta = ResultadoDeConsultaDeFonte.model_validate_json(conteudo)
        except (ValueError, TypeError):
            return super()._responder_apos_ferramenta(mensagens)

        if consulta.estado == EstadoDaConsulta.DADOS_ENCONTRADOS and consulta.evidencias:
            trecho = consulta.evidencias[0].trecho_ou_dado
            if consulta.origem in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL):
                # O simulador devolve uma afirmação do trecho, com a mesma
                # delimitação usada pelo verificador factual determinístico.
                frase = next(
                    (parte.strip() for parte in re.split(r"[.!?;\n]+", trecho) if parte.strip()),
                    "",
                )
                if frase:
                    return AIMessage(content=f"{frase}.")
            return AIMessage(content=trecho)
        medicamentos = identificar_medicamentos_no_texto(conteudo)
        referencia = ", ".join(medicamentos) if medicamentos else "a consulta solicitada"
        return AIMessage(
            content=f"Não foram encontradas evidências suficientes para {referencia}."
        )


@dataclass
class ContextoDaInterface:
    """Agrupa o orquestrador montado explicitamente e os metadados de exibição."""

    orquestrador: OrquestradorDeConversa
    observador: ObservadorDeTurnoDaInterface
    nomes_das_ferramentas: list[str]
    modo_ativo: str
    origem_do_indice_vetorial: str
    rastreador_de_cache: RastreadorDeCache | None = None
    _pilha_de_recursos: ExitStack | None = field(default=None, repr=False, compare=False)

    def fechar(self) -> None:
        """Fecha recursos pertencentes a este contexto (sem fechar recursos compartilhados)."""
        pilha = self._pilha_de_recursos
        self._pilha_de_recursos = None
        if pilha is not None:
            pilha.close()

    def __enter__(self) -> ContextoDaInterface:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()


def extrair_segredos_da_configuracao(configuracao: ConfiguracaoDoSistema) -> tuple[str, ...]:
    """Coleta segredos configurados para ocultação em eventos exibidos na interface."""
    segredos: list[str] = []
    if configuracao.chave_de_api_opencode_go is not None:
        segredos.append(configuracao.chave_de_api_opencode_go.get_secret_value())
    if configuracao.chave_de_api_langsmith is not None:
        segredos.append(configuracao.chave_de_api_langsmith.get_secret_value())
    if configuracao.supabase_chave is not None:
        segredos.append(configuracao.supabase_chave.get_secret_value())
    return tuple(segredos)


def montar_contexto_da_interface(
    configuracao: ConfiguracaoDoSistema,
    *,
    persistencia_local_do_grafo: bool = True,
    cliente_protocolo_interno: ClienteProtocoloInterno | None = None,
    cliente_openfda: ClienteApiExternaDeBulas | None = None,
    cliente_http_openfda: Any | None = None,
    cliente_http_opencode_go: Any | None = None,
) -> ContextoDaInterface:
    """Monta explicitamente todas as dependências do `OrquestradorDeConversa`.

    O servidor HTTP do protocolo interno usa um dono compartilhado por processo
    (``PORTA_DO_SERVICO_INTERNO`` ou ``0`` para porta efemera) quando nenhum
    ``cliente_protocolo_interno`` e injetado pelo chamador.
    """
    caminho_banco = inicializar_banco_de_dados(
        configuracao.caminho_do_banco_de_dados_sqlite, reutilizar_se_inicializado=True,
    )
    configuracao_efetiva = configuracao.model_copy(
        update={
            "caminho_do_banco_de_dados_sqlite": caminho_banco,
        }
    )

    pilha = ExitStack()
    try:
        rastreador_de_cache = RastreadorDeCache() if configuracao_efetiva.cache_habilitado else None
        limite_bytes_cache = int(configuracao_efetiva.cache_limite_mb * 1024 * 1024)
        repositorio_cache_nli = (
            RepositorioDeCacheNliSqlite(
                caminho_banco,
                retencao_horas=configuracao_efetiva.cache_retencao_nli_horas,
                limite_bytes=limite_bytes_cache,
            )
            if configuracao_efetiva.cache_habilitado
            else None
        )
        ao_consultar_cache = (
            (lambda nivel, status: rastreador_de_cache.registrar(nivel, status, modo=configuracao_efetiva.modo_de_execucao_do_modelo))
            if rastreador_de_cache is not None
            else None
        )

        if configuracao_efetiva.modo_de_execucao_do_modelo == "simulado":
            modelo_de_linguagem = ModeloSimuladoParaInterface()
            verificador_base = construir_verificador_factual(
                configuracao_efetiva.model_copy(update={"modo_de_verificacao_factual": "simulado"}),
                repositorio_cache_nli=repositorio_cache_nli,
                ao_consultar_cache=ao_consultar_cache,
            )
        else:
            if cliente_http_opencode_go is not None:
                modelo_de_linguagem = FabricaDeModelos().criar_modelo_de_linguagem(
                    configuracao_efetiva, cliente_http=cliente_http_opencode_go
                )
            else:
                modelo_de_linguagem = FabricaDeModelos().criar_modelo_de_linguagem(
                    configuracao_efetiva
                )
            verificador_base = construir_verificador_factual(
                configuracao_efetiva,
                repositorio_cache_nli=repositorio_cache_nli,
                ao_consultar_cache=ao_consultar_cache,
            )

        if cliente_openfda is not None:
            cliente_openfda_resolvido: ClienteApiExternaDeBulas = cliente_openfda
        elif configuracao_efetiva.modo_da_api_externa == "real":
            cliente_openfda_resolvido = criar_cliente_openfda_real(
                endereco_base=configuracao_efetiva.endereco_base_openfda,
                cliente_http=cliente_http_openfda,
                construtor=ClienteOpenFdaDrugLabel,
            )
        else:
            cliente_openfda_resolvido = ClienteOpenFdaSimuladoLocal()

        if cliente_protocolo_interno is not None:
            cliente_protocolo = cliente_protocolo_interno
        else:
            endereco_protocolo = obter_endereco_do_protocolo_interno(
                porta=configuracao_efetiva.porta_do_servico_interno
            )
            cliente_protocolo = ClienteHttpProtocoloInterno(endereco_base=endereco_protocolo)

        modo_do_indice = configuracao_efetiva.modo_do_indice_vetorial
        usar_pgvector = configuracao_efetiva.backend_do_indice_vetorial == "pgvector"
        if modo_do_indice == "integral":
            if not usar_pgvector and configuracao_efetiva.caminho_do_indice_vetorial_integral is None:
                raise ValueError(
                    "CAMINHO_DO_INDICE_FAISS_INTEGRAL deve estar definido quando "
                    "MODO_DO_INDICE_VETORIAL=integral."
                )
            diretorio_do_indice = configuracao_efetiva.caminho_do_indice_vetorial_integral
            origem_do_indice = OrigemDaEvidencia.ACERVO_INTEGRAL.value
        else:
            diretorio_do_indice = configuracao_efetiva.caminho_do_indice_vetorial_amostra
            origem_do_indice = OrigemDaEvidencia.AMOSTRA_PORTATIL.value

        if usar_pgvector:
            buscador_vetorial = construir_buscador_pgvector(configuracao_efetiva)
            pilha.callback(buscador_vetorial.fechar)
        else:
            buscador_vetorial = BuscadorVetorialFaiss(
                diretorio_do_indice=diretorio_do_indice,
                modo_do_indice=modo_do_indice,
                exigir_manifesto=True,
                ao_consultar_cache=ao_consultar_cache,
            )
        consultor_sql = ConsultorSqlSeguroEmSqlite(caminho_banco)
        gerenciador_de_janela = GerenciadorDeJanelaComPoda()
        repositorio_de_sessoes = RepositorioDeSessoesSqlite(caminho_banco)
        repositorio_de_memoria = MemoriaDeLongoPrazoSqlite(caminho_banco)
        repositorio_de_perfis = RepositorioDePerfisSqlite(caminho_banco)

        ferramentas = construir_conjunto_de_ferramentas_do_agente(
            modelo_de_linguagem=modelo_de_linguagem,
            cliente_api_externa=cliente_openfda_resolvido,
            cliente_protocolo_interno=cliente_protocolo,
            buscador_vetorial=buscador_vetorial,
            consultor_sql=consultor_sql,
        )
        checkpointer_local = None
        if persistencia_local_do_grafo:
            checkpointer_local = criar_checkpointer_local(caminho_banco)
            pilha.callback(checkpointer_local.conn.close)
        agente_react = construir_agente_react(
            modelo_de_linguagem=modelo_de_linguagem,
            ferramentas=ferramentas,
            gerenciador_de_janela=gerenciador_de_janela,
            checkpointer=checkpointer_local,
        )

        observador = ObservadorDeTurnoDaInterface(
            segredos_a_ocultar=extrair_segredos_da_configuracao(configuracao_efetiva)
        )
        modo_cache: str = (
            "real" if configuracao_efetiva.modo_de_execucao_do_modelo != "simulado" else "simulado"
        )
        orquestrador = OrquestradorDeConversa(
            repositorio_de_sessoes=repositorio_de_sessoes,
            repositorio_de_memoria=repositorio_de_memoria,
            gerenciador_de_janela=gerenciador_de_janela,
            agente=AgenteObservavel(agente_react, observador),
            verificador_factual=VerificadorFactualObservavel(verificador_base, observador),
            validador_de_coerencia=ValidadorDeCoerenciaObservavel(
                ValidadorDeCoerenciaLogica(), observador
            ),
            rastreador_de_cache=rastreador_de_cache,
            modo_de_execucao=modo_cache,  # type: ignore[arg-type]
            repositorio_de_perfis=repositorio_de_perfis,
            usar_a2a=True,
            checkpointer_da_coordenacao=checkpointer_local,
            admissao_de_turnos=AdmissaoDeTurnos(caminho_banco) if persistencia_local_do_grafo else None,
        )

        return ContextoDaInterface(
            orquestrador=orquestrador,
            observador=observador,
            nomes_das_ferramentas=[ferramenta.name for ferramenta in ferramentas],
            modo_ativo=configuracao_efetiva.modo_de_execucao_do_modelo,
            origem_do_indice_vetorial=origem_do_indice,
            rastreador_de_cache=rastreador_de_cache,
            _pilha_de_recursos=pilha,
        )
    except BaseException:
        pilha.close()
        raise


def obter_ou_criar_contexto_da_interface(configuracao: ConfiguracaoDoSistema) -> ContextoDaInterface:
    """Obtém o contexto em cache por modo, respeitando fábrica injetada em testes."""
    modo_selecionado = configuracao.modo_de_execucao_do_modelo
    cache_de_contextos: dict[str, ContextoDaInterface] = st.session_state.setdefault(
        "contextos_por_modo", {}
    )
    if modo_selecionado in cache_de_contextos:
        return cache_de_contextos[modo_selecionado]

    fabrica_customizada: Callable[[str], ContextoDaInterface] | None = st.session_state.get(
        "fabrica_de_contexto_da_interface"
    )
    if fabrica_customizada is not None:
        contexto = fabrica_customizada(modo_selecionado)
    else:
        contexto = montar_contexto_da_interface(configuracao)
    cache_de_contextos[modo_selecionado] = contexto
    return contexto


def montar_rotulos_de_perfis(perfis: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Mapeia cada ID para o nome do perfil, desambiguando homônimos pelo prefixo do ID."""
    contagem_por_nome: dict[str, int] = {}
    for _, nome in perfis:
        contagem_por_nome[nome] = contagem_por_nome.get(nome, 0) + 1

    rotulos: dict[str, str] = {}
    for identificador, nome in perfis:
        if contagem_por_nome[nome] > 1:
            rotulos[identificador] = f"{nome} ({identificador[:6]})"
        else:
            rotulos[identificador] = nome
    return rotulos


def inicializar_estado_da_sessao() -> None:
    """Garante chaves iniciais de estado em `st.session_state`."""
    st.session_state.setdefault("identificador_da_sessao", "sessao_principal")
    st.session_state.setdefault("inspecoes_da_visualizacao", {})
    st.session_state.setdefault("inspecoes_por_contexto", {})
    st.session_state.setdefault("progresso_por_contexto", {})
    st.session_state.setdefault("progresso_da_visualizacao", [])
    st.session_state.setdefault("cadastro_perfil_nome", "")
    st.session_state.setdefault("cadastro_perfil_alergias", "")
    st.session_state.setdefault("cadastro_perfil_condicoes", "")
    st.session_state.setdefault("cadastro_perfil_linhas_ids", [])
    st.session_state.setdefault("cadastro_perfil_proximo_id_linha", 0)


def validar_e_preparar_linhas_de_medicamentos(
    linhas_brutas: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Descarta linhas inteiramente vazias e valida posologia isolada ou duplicatas."""
    medicamentos_preparados: list[tuple[str, str]] = []
    nomes_vistos: set[str] = set()
    for nome_medicamento, posologia in linhas_brutas:
        medicamento_limpo = nome_medicamento.strip()
        posologia_limpa = posologia.strip()
        if not medicamento_limpo and not posologia_limpa:
            continue
        if not medicamento_limpo:
            raise ValueError(
                "Selecione um medicamento do catálogo para cada posologia informada."
            )
        if medicamento_limpo in nomes_vistos:
            raise ValueError("Não é permitido repetir o mesmo medicamento no perfil.")
        nomes_vistos.add(medicamento_limpo)
        medicamentos_preparados.append((medicamento_limpo, posologia_limpa))
    return medicamentos_preparados


def adicionar_linha_de_medicamento_no_cadastro() -> None:
    """Adiciona uma nova linha de medicamento preservando os demais campos do cadastro."""
    proximo_id = int(st.session_state.get("cadastro_perfil_proximo_id_linha", 0))
    linhas_ids = list(st.session_state.get("cadastro_perfil_linhas_ids", []))
    linhas_ids.append(proximo_id)
    st.session_state["cadastro_perfil_linhas_ids"] = linhas_ids
    st.session_state["cadastro_perfil_proximo_id_linha"] = proximo_id + 1


def remover_linha_de_medicamento_no_cadastro(identificador_da_linha: int) -> None:
    """Remove uma linha específica de medicamento preservando as demais entradas."""
    linhas_ids = [
        linha_id
        for linha_id in st.session_state.get("cadastro_perfil_linhas_ids", [])
        if linha_id != identificador_da_linha
    ]
    st.session_state["cadastro_perfil_linhas_ids"] = linhas_ids
    st.session_state.pop(f"cadastro_perfil_med_{identificador_da_linha}", None)
    st.session_state.pop(f"cadastro_perfil_pos_{identificador_da_linha}", None)


def limpar_campos_de_cadastro_de_perfil() -> None:
    """Limpa os campos do cadastro após gravação confirmada."""
    for linha_id in st.session_state.get("cadastro_perfil_linhas_ids", []):
        st.session_state.pop(f"cadastro_perfil_med_{linha_id}", None)
        st.session_state.pop(f"cadastro_perfil_pos_{linha_id}", None)
    st.session_state["cadastro_perfil_linhas_ids"] = []
    st.session_state["cadastro_perfil_nome"] = ""
    st.session_state["cadastro_perfil_alergias"] = ""
    st.session_state["cadastro_perfil_condicoes"] = ""


ROTULOS_DE_STATUS_IDENTIFICACAO: dict[str, str] = {
    StatusDeIdentificacaoDeMedicamento.IDENTIFICADO.value: "identificação regulatória",
    StatusDeIdentificacaoDeMedicamento.PENDENTE.value: "pendente",
    StatusDeIdentificacaoDeMedicamento.AMBIGUO.value: "ambíguo",
    StatusDeIdentificacaoDeMedicamento.SEM_CORRESPONDENCIA.value: "sem correspondência",
    StatusDeIdentificacaoDeMedicamento.DESATUALIZADO.value: "desatualizado",
}


def formatar_rotulo_identificacao_medicamento(
    nome: str,
    info_identificacao: dict[str, str] | None,
) -> str:
    """Formata o nome do medicamento com seu estado de identificacao e fonte/data sem alegar validacao clinica."""
    if not info_identificacao:
        return f"{nome} [pendente · sem conciliação regulatória]"
    status = info_identificacao.get("status") or StatusDeIdentificacaoDeMedicamento.PENDENTE.value
    rotulo_status = ROTULOS_DE_STATUS_IDENTIFICACAO.get(status, status)
    fonte = (info_identificacao.get("fonte") or "").strip()
    data_ref = (info_identificacao.get("data_referencia") or "").strip()
    if fonte and data_ref:
        detalhe_fonte = f"{fonte}, {data_ref}"
    elif fonte:
        detalhe_fonte = fonte
    else:
        detalhe_fonte = "sem conciliação regulatória"
    return f"{nome} [{rotulo_status} · {detalhe_fonte}]"


def renderizar_cadastro_de_perfil_na_barra_lateral(
    repositorio_de_perfis: RepositorioDePerfisSqlite,
    catalogo_de_medicamentos: Sequence[str],
    *,
    expandido: bool = False,
    resultado_sincronizacao: ResultadoDaSincronizacaoDoCatalogo | None = None,
    estados_identificacao: dict[str, dict[str, str]] | None = None,
) -> None:
    """Renderiza o cadastro de perfis sintéticos com lista dinâmica de medicamentos."""
    if st.session_state.pop("cadastro_perfil_limpar_campos", False):
        limpar_campos_de_cadastro_de_perfil()

    if st.session_state.pop("cadastro_perfil_sucesso", False):
        st.success("Perfil sintético cadastrado e selecionado.")

    with st.expander("Novo usuário / perfil", expanded=expandido):
        st.caption(
            "Cadastre apenas perfis sintéticos para demonstração acadêmica. "
            "Não utilize dados reais de saúde."
        )
        st.text_input("Nome do perfil *", key="cadastro_perfil_nome")
        st.text_input("Alergias declaradas (opcional)", key="cadastro_perfil_alergias")
        st.text_input("Condições clínicas declaradas (opcional)", key="cadastro_perfil_condicoes")

        st.markdown("**Medicamentos contínuos (opcional)**")
        st.caption(
            "Digite para buscar e selecione medicamentos do catálogo, informando a posologia "
            "própria quando desejar. Os dados declarados do perfil sintético ativo são considerados "
            "em cada novo turno como contexto declarado (não como evidência clínica); se houver "
            "conflito com o chat, o agente deve apontar a divergência e pedir esclarecimento. "
            "Nomes importados do catálogo FAISS não são clinicamente validados."
        )

        if resultado_sincronizacao is not None:
            if resultado_sincronizacao.status == "falha_com_catalogo_anterior":
                st.warning(
                    "Não foi possível atualizar o catálogo com o índice FAISS configurado. "
                    f"Lista limitada à versão sincronizada anteriormente "
                    f"({resultado_sincronizacao.quantidade_total_catalogo} opções; modo "
                    f"`{resultado_sincronizacao.modo_do_indice}`). Execute "
                    "`scripts/preparar_recursos_locais.py` para revalidar o índice."
                )
            elif resultado_sincronizacao.status == "falha_com_catalogo_legado":
                st.warning(
                    "Não foi possível sincronizar o índice FAISS configurado. "
                    f"Lista limitada ao catálogo legado ({resultado_sincronizacao.quantidade_total_catalogo} opções). "
                    "Execute `scripts/preparar_recursos_locais.py` para validar o índice."
                )
            else:
                st.caption(
                    f"Catálogo disponível: {len(catalogo_de_medicamentos)} opções "
                    f"(índice FAISS `{resultado_sincronizacao.modo_do_indice}` + catálogo legado)."
                )

        linhas_ids = list(st.session_state.get("cadastro_perfil_linhas_ids", []))
        opcoes_medicamentos = ["", *catalogo_de_medicamentos]
        opcoes_medicamentos_set = set(opcoes_medicamentos)
        for posicao, linha_id in enumerate(linhas_ids, start=1):
            chave_med = f"cadastro_perfil_med_{linha_id}"
            if (
                chave_med in st.session_state
                and st.session_state[chave_med] not in opcoes_medicamentos_set
            ):
                st.session_state[chave_med] = ""
            selecionado_linha = st.selectbox(
                f"Medicamento #{posicao}",
                options=opcoes_medicamentos,
                format_func=lambda valor: "Selecione um medicamento..." if valor == "" else valor,
                key=chave_med,
            )
            if selecionado_linha:
                st.caption(
                    "Estado de identificação: "
                    + formatar_rotulo_identificacao_medicamento(
                        selecionado_linha,
                        (estados_identificacao or {}).get(selecionado_linha),
                    )
                )
            st.text_input(
                f"Posologia #{posicao} (opcional)",
                key=f"cadastro_perfil_pos_{linha_id}",
            )
            st.button(
                f"Remover medicamento #{posicao}",
                key=f"cadastro_perfil_remover_{linha_id}",
                on_click=remover_linha_de_medicamento_no_cadastro,
                args=(linha_id,),
            )

        st.button(
            "Adicionar medicamento",
            key="cadastro_perfil_adicionar_medicamento",
            on_click=adicionar_linha_de_medicamento_no_cadastro,
            use_container_width=True,
        )

        if st.button(
            "Salvar perfil",
            key="cadastro_perfil_salvar",
            type="primary",
            use_container_width=True,
        ):
            nome = str(st.session_state.get("cadastro_perfil_nome", ""))
            alergias = str(st.session_state.get("cadastro_perfil_alergias", ""))
            condicoes = str(st.session_state.get("cadastro_perfil_condicoes", ""))
            linhas_brutas = [
                (
                    str(st.session_state.get(f"cadastro_perfil_med_{linha_id}", "")),
                    str(st.session_state.get(f"cadastro_perfil_pos_{linha_id}", "")),
                )
                for linha_id in st.session_state.get("cadastro_perfil_linhas_ids", [])
            ]
            try:
                if not nome.strip():
                    raise ValueError("Informe um nome para o perfil sintético.")
                medicamentos_preparados = validar_e_preparar_linhas_de_medicamentos(linhas_brutas)
                novo_identificador = repositorio_de_perfis.criar_perfil(
                    nome=nome,
                    alergias=alergias,
                    condicoes=condicoes,
                    medicamentos=medicamentos_preparados,
                )
            except ValueError as erro_validacao:
                st.error(str(erro_validacao))
            except Exception:
                st.error("Não foi possível salvar o perfil no momento. Tente novamente.")
            else:
                st.session_state["perfil_pendente_de_selecao"] = novo_identificador
                st.session_state["cadastro_perfil_limpar_campos"] = True
                st.session_state["cadastro_perfil_sucesso"] = True
                st.rerun()


def selecionar_inspecoes_do_contexto(perfil: str, sessao: str, modo: str) -> None:
    """Exibe apenas as inspeções e eventos de progresso do perfil, sessão e modo ativos."""
    chave = (perfil, sessao, modo)
    inspecoes = st.session_state["inspecoes_por_contexto"].setdefault(chave, {})
    st.session_state["inspecoes_da_visualizacao"] = inspecoes
    progresso = st.session_state["progresso_por_contexto"].setdefault(chave, [])
    st.session_state["progresso_da_visualizacao"] = progresso


def formatar_origens_de_evidencia(origens: Sequence[str]) -> str:
    """Formata as origens das evidências selecionadas para o verificador."""
    if not origens:
        return "Nenhuma evidência documental selecionada para a verificação"
    return ", ".join(ROTULOS_DE_ORIGEM.get(origem, origem) for origem in origens)


def renderizar_identificacao_do_perfil_na_barra_lateral(
    repositorio_de_perfis: RepositorioDePerfisSqlite,
    identificador_do_perfil: str,
) -> None:
    """Exibe o estado de identificacao regulatoria dos medicamentos do perfil ativo."""
    leitura = repositorio_de_perfis.obter_contexto_do_perfil(identificador_do_perfil)
    if leitura.estado != EstadoDaLeituraDePerfil.ENCONTRADO or leitura.perfil is None:
        return
    medicamentos = leitura.perfil.medicamentos
    with st.expander("Identificação dos medicamentos do perfil", expanded=False):
        st.caption(
            "O estado abaixo indica apenas conciliação regulatória com snapshot offline "
            "(não constitui validação clínica). Itens pendentes ou ambíguos continuam "
            "utilizáveis como declaração sintética, sem inferência de ingredientes."
        )
        st.caption(
            "Pendente: aguarda identificação. Ambíguo: há mais de uma possibilidade. "
            "Sem correspondência: nenhum registro foi encontrado na fonte consultada. "
            "Desatualizado: a identificação precisa ser revista. Identificação regulatória "
            "indica vínculo com um registro, não adequação para uma pessoa."
        )
        if not medicamentos:
            st.caption("Nenhum medicamento contínuo declarado neste perfil.")
            return
        possui_desatualizado = False
        for med in medicamentos:
            rotulo = formatar_rotulo_identificacao_medicamento(
                med.nome_do_medicamento,
                {
                    "status": med.status_identificacao.value,
                    "fonte": med.fonte_identificacao,
                    "data_referencia": med.data_referencia_identificacao,
                },
            )
            st.markdown(f"- {rotulo}")
            if med.status_identificacao == StatusDeIdentificacaoDeMedicamento.DESATUALIZADO:
                possui_desatualizado = True
        if possui_desatualizado:
            st.warning(
                "Há medicamento(s) com registro desatualizado ou alterado em relação ao snapshot "
                "oficial vigente. Revise a conciliação offline antes de confiar no registro."
            )


def renderizar_memorias_na_barra_lateral(memorias: Sequence[RegistroDeMemoria]) -> None:
    """Exibe as memórias de longo prazo recuperadas para o perfil selecionado."""
    st.subheader("Memórias de longo prazo")
    if not memorias:
        st.caption("Nenhuma memória de longo prazo registrada para este perfil.")
        return
    for memoria in memorias:
        rotulo_tipo = "Fato declarado" if memoria.tipo.value == "semantica" else "Episódio verificado"
        st.markdown(f"- **[{rotulo_tipo}]** {memoria.conteudo}")


def renderizar_inspecao_do_turno(
    resposta: str, inspecao: RegistroDeInspecaoDoTurno | None, *, consulta_cadastral: bool = False
) -> None:
    """Renderiza o selo de verificação, origens e painel de ferramentas do turno."""
    if consulta_cadastral and resposta.startswith("Dados declarados no cadastro do perfil sintético:"):
        st.caption("Fonte: cadastro do perfil sintético. Esta listagem não é uma verificação clínica.")
        return
    if inspecao is None:
        if resposta.startswith("Limitação:"):
            st.warning("Verificação automática: limitada ou não confirmada na conversa salva.")
        else:
            st.info("Conversa salva: os detalhes da verificação deste turno não estão disponíveis.")
        return

    if inspecao.aprovado:
        st.success(f"{inspecao.resumo_da_verificacao}")
    else:
        st.warning(f"{inspecao.resumo_da_verificacao}")

    st.caption("A verificação é automática e não garante a segurança do uso nem substitui orientação profissional.")

    st.caption(
        f"Origem das evidências avaliadas: {formatar_origens_de_evidencia(inspecao.origens_das_evidencias)}"
    )

    with st.expander("Inspeção de ferramentas, fontes e verificação", expanded=False):
        for referencia in inspecao.referencias_citadas:
            st.text(f"Evidência selecionada · {referencia}")
        if not inspecao.chamadas_de_ferramentas:
            st.write("Nenhuma ferramenta foi acionada neste turno.")
        else:
            for indice, chamada in enumerate(inspecao.chamadas_de_ferramentas, start=1):
                st.markdown(f"**{indice}. Ferramenta `{chamada.nome}`**")
                st.write(f"Justificativa: {chamada.justificativa_curta}")
                diagnostico = getattr(chamada, "diagnostico", "")
                if diagnostico:
                    escopo_documental = getattr(chamada, "escopo_documental", "")
                    escopo = f" · escopo: {escopo_documental}" if escopo_documental else ""
                    st.caption(
                        f"Diagnóstico: {diagnostico}{escopo} · "
                        f"{chamada.quantidade_recuperada} recuperada(s) · "
                        f"{chamada.quantidade_selecionada} selecionada(s)"
                    )
                st.code(f"Argumentos: {chamada.argumentos_sanitizados}", language="text")
                st.code(f"Retorno sanitizado: {chamada.retorno_sanitizado}", language="text")
                if chamada.referencias:
                    identificadores = getattr(chamada, "identificadores_de_evidencias", [])
                    triagens = getattr(chamada, "triagem", [])
                    for indice_ref, referencia in enumerate(chamada.referencias):
                        identificador = f" ({identificadores[indice_ref]})" if indice_ref < len(identificadores) else ""
                        triagem = f" · {triagens[indice_ref]}" if indice_ref < len(triagens) else ""
                        st.write(f"Referência: {referencia}{identificador}{triagem}")

        if inspecao.verificacao_factual is not None:
            st.write(
                f"Verificação factual: {inspecao.verificacao_factual.classificacao_geral.value} "
                f"(modelo: {inspecao.verificacao_factual.modelo_utilizado})"
            )
            if inspecao.verificacao_factual.afirmacoes:
                st.markdown("**Diagnóstico por frase**")
                st.caption(
                    "As frases avaliadas são candidatas do modelo. A confiança é a "
                    "pontuação do verificador para a classificação exibida."
                )
                for afirmacao in inspecao.verificacao_factual.afirmacoes:
                    st.text(afirmacao.afirmacao)
                    melhor_comparacao = getattr(afirmacao, "melhor_comparacao_sem_sustentacao", None)
                    if melhor_comparacao is not None:
                        st.write(f"{afirmacao.classificacao.value} · nenhuma comparação sustentou esta frase")
                    else:
                        st.write(f"{afirmacao.classificacao.value} · confiança {afirmacao.confianca:.2%}")
                    if afirmacao.justificativa:
                        st.caption(afirmacao.justificativa)
                    comparacoes = afirmacao.comparacoes_relevantes
                    if melhor_comparacao is not None:
                        st.caption(f"Melhor comparação disponível · limiar de {afirmacao.limiar_de_verificacao:.2%}")
                        comparacoes = [melhor_comparacao]
                    for comparacao in comparacoes:
                        evidencia = comparacao.evidencia
                        st.text(
                            f"{comparacao.classificacao.value} · {comparacao.confianca:.2%} · "
                            f"{evidencia.referencia} ({evidencia.identificador})"
                        )
                        st.code(evidencia.trecho_ou_dado, language="text")
        if inspecao.coerencia_logica is not None:
            estado_coerencia = "aprovada" if inspecao.coerencia_logica.coerente else "reprovada"
            st.write(f"Coerência lógica: {estado_coerencia}")


def iniciar_nova_conversa() -> None:
    """Atribui um novo identificador de sessão e limpa a visualização anterior."""
    novo_identificador = f"sessao_{uuid.uuid4().hex[:8]}"
    st.session_state["identificador_da_sessao"] = novo_identificador
    st.session_state["seletor_de_sessao_salva"] = None


def ao_selecionar_sessao_salva() -> None:
    """Atualiza o identificador ativo ao escolher uma sessão persistida na barra lateral."""
    selecionada = st.session_state.get("seletor_de_sessao_salva")
    if isinstance(selecionada, str) and selecionada.strip():
        st.session_state["identificador_da_sessao"] = selecionada


def formatar_rotulo_de_sessao(resumo: ResumoDeSessao) -> str:
    """Formata rótulo seguro da sessão sem usar conteúdo sensível do histórico."""
    sufixo_turnos = "turno" if resumo.quantidade_de_turnos == 1 else "turnos"
    base = f"{resumo.identificador_da_sessao} ({resumo.quantidade_de_turnos} {sufixo_turnos})"
    if resumo.ultima_atividade_em:
        return f"{base} · {resumo.ultima_atividade_em}"
    return base


def renderizar_sessoes_salvas_na_barra_lateral(
    repositorio_de_sessoes: Any,
    identificador_do_perfil: str,
    modo_selecionado: str,
    sessao_ativa: str,
) -> None:
    """Lista sessões persistidas para o perfil e modo ativos e permite retomá-las."""
    st.subheader("Sessões salvas")
    try:
        sessoes_salvas = repositorio_de_sessoes.listar_sessoes(
            identificador_do_perfil, modo_selecionado
        )
    except Exception:
        st.warning("Não foi possível carregar a lista de sessões salvas no momento.")
        return

    if not sessoes_salvas:
        st.caption("Nenhuma conversa salva para este perfil e modo.")
        return

    opcoes = [resumo.identificador_da_sessao for resumo in sessoes_salvas]
    resumos_por_id = {resumo.identificador_da_sessao: resumo for resumo in sessoes_salvas}
    valor_sincronizado = sessao_ativa if sessao_ativa in resumos_por_id else None
    st.session_state["seletor_de_sessao_salva"] = valor_sincronizado
    indice_atual = opcoes.index(valor_sincronizado) if valor_sincronizado is not None else None
    st.radio(
        "Retomar conversa",
        options=opcoes,
        index=indice_atual,
        format_func=lambda identificador: formatar_rotulo_de_sessao(resumos_por_id[identificador]),
        key="seletor_de_sessao_salva",
        on_change=ao_selecionar_sessao_salva,
    )


def executar_aplicacao_streamlit() -> None:
    """Ponto de entrada principal da aplicação Streamlit."""
    st.set_page_config(
        page_title="Agente Cognitivo de Bulas Médicas",
        layout="wide",
    )
    inicializar_estado_da_sessao()

    try:
        if "configuracao_da_interface" not in st.session_state:
            st.session_state["configuracao_da_interface"] = carregar_configuracao_do_sistema()
        configuracao = st.session_state["configuracao_da_interface"]
        modo_selecionado = configuracao.modo_de_execucao_do_modelo
    except Exception:
        st.error("Não foi possível carregar a configuração do sistema.")
        return

    try:
        caminho_banco = inicializar_banco_de_dados(
            configuracao.caminho_do_banco_de_dados_sqlite, reutilizar_se_inicializado=True,
        )
        resultado_sincronizacao_catalogo = sincronizar_catalogo_com_tolerancia_a_falha(
            configuracao,
            caminho_banco=caminho_banco,
        )
        repositorio_de_perfis = RepositorioDePerfisSqlite(caminho_banco)
        perfis_persistidos = repositorio_de_perfis.listar_perfis()
        catalogo_de_medicamentos = repositorio_de_perfis.listar_medicamentos()
        estados_identificacao_catalogo = (
            repositorio_de_perfis.obter_estados_de_identificacao_do_catalogo()
        )
    except Exception:
        st.error("Não foi possível inicializar ou consultar o banco de dados de perfis.")
        return

    st.title("Consulta de bulas e interações medicamentosas")
    st.caption(
        "Demonstração acadêmica para consultar informações sobre medicamentos. "
        "Use apenas dados sintéticos. As respostas não substituem orientação médica ou farmacêutica."
    )

    perfil_selecionado: str | None = None
    identificador_da_sessao = "sessao_principal"
    with st.sidebar:
        st.header("Controles da conversa")
        if perfis_persistidos:
            ids_perfis = [identificador for identificador, _ in perfis_persistidos]
            rotulos_por_id = montar_rotulos_de_perfis(perfis_persistidos)
            identificador_pendente = st.session_state.pop("perfil_pendente_de_selecao", None)
            if identificador_pendente in rotulos_por_id:
                st.session_state["perfil_selecionado"] = identificador_pendente
            elif st.session_state.get("perfil_selecionado") not in rotulos_por_id:
                st.session_state["perfil_selecionado"] = ids_perfis[0]

            perfil_selecionado = st.selectbox(
                "Perfil sintético",
                options=ids_perfis,
                format_func=lambda identificador: rotulos_por_id[identificador],
                key="perfil_selecionado",
            )

            identificador_da_sessao = st.text_input(
                "Nome da conversa",
                key="identificador_da_sessao",
            ).strip() or "sessao_principal"

            st.button(
                "Nova conversa",
                use_container_width=True,
                on_click=iniciar_nova_conversa,
            )
        else:
            st.session_state.pop("perfil_selecionado", None)
            st.info("Nenhum perfil cadastrado. Crie um perfil sintético abaixo para iniciar.")

        renderizar_cadastro_de_perfil_na_barra_lateral(
            repositorio_de_perfis,
            catalogo_de_medicamentos,
            expandido=perfil_selecionado is None,
            resultado_sincronizacao=resultado_sincronizacao_catalogo,
            estados_identificacao=estados_identificacao_catalogo,
        )

    if perfil_selecionado is None:
        st.info("Cadastre um perfil sintético na barra lateral para iniciar uma conversa.")
        return

    selecionar_inspecoes_do_contexto(
        perfil_selecionado, identificador_da_sessao, modo_selecionado
    )
    sessao_do_historico = f"streamlit:{modo_selecionado}:{identificador_da_sessao}"

    try:
        contexto = obter_ou_criar_contexto_da_interface(configuracao)
    except Exception:
        st.error("Não foi possível iniciar a conversa. Verifique a configuração e os recursos locais.")
        return

    pendente = contexto.orquestrador.revisao_pendente(perfil_selecionado, sessao_do_historico)
    solicitar_revisao = st.checkbox("Revisar antes de publicar", disabled=pendente is not None)
    consulta_do_usuario = st.chat_input(
        "Pergunte sobre bulas, interações medicamentosas, alertas openFDA ou informe uma alergia...",
        disabled=pendente is not None,
    )

    if consulta_do_usuario and consulta_do_usuario.strip():
        historico_atual = contexto.orquestrador.sessoes.listar_mensagens(
            perfil_selecionado, sessao_do_historico
        )
        indice_do_turno = len(historico_atual) // 2 + 1
        identificador_do_turno = f"turno_{indice_do_turno}_{uuid.uuid4().hex[:6]}"
        contexto.observador.reiniciar_turno()
        try:
            resposta_do_agente, eventos_de_progresso = executar_turno_com_progresso(
                contexto.orquestrador,
                identificador_do_perfil=perfil_selecionado,
                identificador_da_sessao=sessao_do_historico,
                identificador_do_turno=identificador_do_turno,
                consulta=consulta_do_usuario.strip(),
                solicitar_revisao=solicitar_revisao,
            )
        except ErroDeContextoDePerfil as erro_perfil:
            st.error(erro_perfil.mensagem_para_usuario)
        except ExecucaoEmAndamento as erro:
            st.warning(str(erro))
        except ErroDoProvedorDeModelo:
            st.error("O provedor do modelo não concluiu a consulta. Tente enviar a pergunta novamente.")
        except Exception:
            st.error(
                "Não foi possível concluir a consulta no momento. Verifique os recursos locais "
                "ou tente enviar a pergunta novamente."
            )
        else:
            chave_contexto = (perfil_selecionado, identificador_da_sessao, modo_selecionado)
            st.session_state["progresso_por_contexto"][chave_contexto] = eventos_de_progresso
            st.session_state["progresso_da_visualizacao"] = eventos_de_progresso
            inspecao_do_turno = contexto.observador.consolidar_inspecao(resposta_do_agente.texto)
            if resposta_do_agente.referencias:
                inspecao_do_turno.referencias_citadas = [
                    sanitizar_texto_de_evento(
                        referencia, extrair_segredos_da_configuracao(configuracao), limite_de_caracteres=320,
                    )
                    for referencia in resposta_do_agente.referencias
                ]
            historico_atualizado = contexto.orquestrador.sessoes.listar_mensagens(
                perfil_selecionado, sessao_do_historico
            )
            indice_da_resposta = len(historico_atualizado) - 1
            if resposta_do_agente.revisao_pendente is None:
                st.session_state["inspecoes_da_visualizacao"][indice_da_resposta] = inspecao_do_turno

    renderizar_revisao_pendente(contexto.orquestrador, perfil_selecionado, sessao_do_historico)

    historico = contexto.orquestrador.sessoes.listar_mensagens(
        perfil_selecionado, sessao_do_historico
    )
    consulta_para_memoria = (
        historico[-2].conteudo
        if len(historico) >= 2 and historico[-2].papel == PapelDaMensagem.USUARIO
        else "alergia medicamento interacao bula"
    )
    memorias_recuperadas = contexto.orquestrador.memoria.recuperar_memorias(
        perfil_selecionado, consulta_para_memoria, 5
    )

    with st.sidebar:
        st.divider()
        renderizar_identificacao_do_perfil_na_barra_lateral(
            repositorio_de_perfis,
            perfil_selecionado,
        )
        st.divider()
        renderizar_sessoes_salvas_na_barra_lateral(
            contexto.orquestrador.sessoes,
            perfil_selecionado,
            modo_selecionado,
            identificador_da_sessao,
        )
        st.divider()
        st.caption(f"Modo ativo: **{contexto.modo_ativo}**")
        st.caption(
            f"Índice vetorial: **{ROTULOS_DE_ORIGEM.get(contexto.origem_do_indice_vetorial, contexto.origem_do_indice_vetorial)}**"
        )
        st.subheader("Ferramentas ativas")
        for nome_da_ferramenta in contexto.nomes_das_ferramentas:
            st.markdown(f"- `{nome_da_ferramenta}`")
        st.divider()
        renderizar_memorias_na_barra_lateral(memorias_recuperadas)

    if not historico:
        st.info(
            "Faça uma pergunta para iniciar a conversa. O histórico fica associado "
            "ao perfil, à conversa e ao modo selecionados."
        )
    else:
        inspecoes = st.session_state.get("inspecoes_da_visualizacao", {})
        for indice, mensagem in enumerate(historico):
            papel_chat = "user" if mensagem.papel == PapelDaMensagem.USUARIO else "assistant"
            with st.chat_message(papel_chat):
                st.write(mensagem.conteudo)
                if mensagem.papel == PapelDaMensagem.ASSISTENTE:
                    pergunta_anterior = historico[indice - 1].conteudo if indice > 0 else ""
                    renderizar_inspecao_do_turno(
                        mensagem.conteudo, inspecoes.get(indice),
                        consulta_cadastral=consulta_exclusiva_de_medicamentos_cadastrados(pergunta_anterior),
                    )


if __name__ == "__main__":
    executar_aplicacao_streamlit()
