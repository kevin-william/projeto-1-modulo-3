"""Orquestracao de turnos confirmados e reconstituicao do checkpoint."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    MensagemDaConversa,
    PapelDaMensagem,
    RegistroDeMemoria,
    ResultadoDeConsultaDeFonte,
    TipoDeMemoria,
)
from fonte.configuracao.protocolos_de_dominio import (
    GerenciadorDeJanelaDeContexto,
    RepositorioDeMemoriaDeLongoPrazo,
    RepositorioDeSessoes,
    ValidadorDeCoerencia,
    VerificadorFactual,
)
from fonte.memoria.fatos_declarados import extrair_fatos_declarados
from fonte.memoria.gerenciador_de_janela import converter_para_mensagens_langchain
from fonte.memoria.reconhecedor_de_intencao import ReconhecedorDeIntencao
from fonte.observabilidade.registrador_de_execucao import (
    AdaptadorCallbackDeProgresso,
    EstadoDeProgresso,
    EtapaDeProgresso,
    EventoDeProgresso,
    ObservadorDeProgresso,
)


class OrquestradorDeConversa:
    def __init__(
        self,
        repositorio_de_sessoes: RepositorioDeSessoes,
        repositorio_de_memoria: RepositorioDeMemoriaDeLongoPrazo,
        gerenciador_de_janela: GerenciadorDeJanelaDeContexto,
        agente: Any,
        reconhecedor: ReconhecedorDeIntencao | None = None,
        verificador_factual: VerificadorFactual | None = None,
        validador_de_coerencia: ValidadorDeCoerencia | None = None,
        observador_de_progresso: ObservadorDeProgresso | None = None,
    ) -> None:
        self.sessoes = repositorio_de_sessoes
        self.memoria = repositorio_de_memoria
        self.janela = gerenciador_de_janela
        self.agente = agente
        self.reconhecedor = reconhecedor or ReconhecedorDeIntencao()
        self.verificador_factual = verificador_factual
        self.validador_de_coerencia = validador_de_coerencia
        self.observador_de_progresso = observador_de_progresso

    @staticmethod
    def _emitir_progresso(
        observador: ObservadorDeProgresso | None,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        etapa: EtapaDeProgresso,
        estado: EstadoDeProgresso,
        componente: str = "",
        mensagem_curta: str = "",
    ) -> None:
        if observador is None:
            return
        observador(
            EventoDeProgresso(
                identificador_do_perfil=identificador_do_perfil,
                identificador_da_sessao=identificador_da_sessao,
                identificador_do_turno=identificador_do_turno,
                etapa=etapa,
                estado=estado,
                componente=componente,
                mensagem_curta=mensagem_curta,
            )
        )

    def conversar(
        self,
        identificador_do_perfil: str,
        identificador_da_sessao: str,
        identificador_do_turno: str,
        consulta: str,
        observador_de_progresso: ObservadorDeProgresso | None = None,
    ) -> str:
        if not all((identificador_do_perfil, identificador_da_sessao, identificador_do_turno, consulta.strip())):
            raise ValueError("Perfil, sessao, turno e consulta sao obrigatorios.")

        observador = observador_de_progresso or self.observador_de_progresso
        chave_do_turno = (identificador_do_perfil, identificador_da_sessao, identificador_do_turno)

        def emitir(
            etapa: EtapaDeProgresso,
            estado: EstadoDeProgresso,
            componente: str = "",
            mensagem_curta: str = "",
        ) -> None:
            self._emitir_progresso(
                observador,
                identificador_do_perfil,
                identificador_da_sessao,
                identificador_do_turno,
                etapa,
                estado,
                componente=componente,
                mensagem_curta=mensagem_curta,
            )

        emitir(
            EtapaDeProgresso.PREPARACAO_CONTEXTO,
            EstadoDeProgresso.INICIO,
            mensagem_curta="Preparando contexto e histórico da conversa",
        )
        try:
            anterior = self.sessoes.buscar_turno(*chave_do_turno)
            if anterior:
                if len(anterior) != 2 or anterior[0].conteudo != consulta:
                    raise ValueError("Identificador de turno ja utilizado com outro conteudo.")
                emitir(
                    EtapaDeProgresso.PREPARACAO_CONTEXTO,
                    EstadoDeProgresso.CONCLUSAO,
                    mensagem_curta="Turno já confirmado localizado",
                )
                emitir(
                    EtapaDeProgresso.PERSISTENCIA,
                    EstadoDeProgresso.INICIO,
                    mensagem_curta="Sincronizando memórias pendentes do turno",
                )
                try:
                    self._promover_memorias_pendentes(*chave_do_turno)
                except Exception:
                    emitir(
                        EtapaDeProgresso.PERSISTENCIA,
                        EstadoDeProgresso.FALHA,
                        mensagem_curta="Falha ao sincronizar memórias do turno",
                    )
                    raise
                emitir(
                    EtapaDeProgresso.PERSISTENCIA,
                    EstadoDeProgresso.CONCLUSAO,
                    mensagem_curta="Turno sincronizado",
                )
                return anterior[1].conteudo

            entidades = self.reconhecedor.reconhecer(consulta)
            historico = self.sessoes.listar_mensagens(identificador_do_perfil, identificador_da_sessao)
            reduzir_incremental = getattr(self.janela, "reduzir_com_resumo_incremental", None)
            obter_resumo = getattr(self.sessoes, "obter_resumo", None)
            if reduzir_incremental and obter_resumo:
                resumo, quantidade = obter_resumo(identificador_do_perfil, identificador_da_sessao)
                contexto, resumo, quantidade = reduzir_incremental(historico, resumo, quantidade)
                self.sessoes.registrar_resumo(identificador_do_perfil, identificador_da_sessao, resumo, quantidade)
            else:
                reduzir = getattr(self.janela, "reduzir_com_resumo", self.janela.reduzir_historico)
                contexto = reduzir(historico)
            memorias = self.memoria.recuperar_memorias(identificador_do_perfil, consulta, 5)
            chave = hashlib.sha256(
                json.dumps([identificador_do_perfil, identificador_da_sessao], ensure_ascii=False).encode()
            ).hexdigest()
            configuracao: dict[str, Any] = {"configurable": {"thread_id": chave}}
            if observador is not None:
                configuracao["callbacks"] = [
                    AdaptadorCallbackDeProgresso(
                        identificador_do_perfil=identificador_do_perfil,
                        identificador_da_sessao=identificador_da_sessao,
                        identificador_do_turno=identificador_do_turno,
                        observador=observador,
                    )
                ]
            # O historico duravel prevalece mesmo se uma execucao anterior falhou apos atualizar o grafo.
            mensagens = converter_para_mensagens_langchain(contexto)
            if memorias:
                fatos = [memoria.conteudo for memoria in memorias if memoria.tipo == TipoDeMemoria.SEMANTICA]
                episodios = [memoria.conteudo for memoria in memorias if memoria.tipo == TipoDeMemoria.EPISODICA]
                if fatos:
                    mensagens.append(SystemMessage(content=(
                        "Declaracoes vigentes do usuario. Em caso de divergencia com o historico, "
                        "use a declaracao mais recente: " + " | ".join(fatos)
                    )))
                if episodios:
                    mensagens.append(SystemMessage(content="Episodios verificados: " + " | ".join(episodios)))
            if entidades.subperguntas_decompostas:
                mensagens.append(SystemMessage(content="Subperguntas identificadas: " + " | ".join(entidades.subperguntas_decompostas)))
            mensagens.append(HumanMessage(content=consulta))
        except Exception:
            emitir(
                EtapaDeProgresso.PREPARACAO_CONTEXTO,
                EstadoDeProgresso.FALHA,
                mensagem_curta="Falha ao preparar contexto da conversa",
            )
            raise
        emitir(
            EtapaDeProgresso.PREPARACAO_CONTEXTO,
            EstadoDeProgresso.CONCLUSAO,
            mensagem_curta="Contexto preparado",
        )

        emitir(
            EtapaDeProgresso.EXECUCAO_AGENTE,
            EstadoDeProgresso.INICIO,
            mensagem_curta="Executando agente e consultando fontes",
        )
        try:
            resultado = self.agente.invoke(
                {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *mensagens]},
                config=configuracao,
            )
            resposta = resultado["messages"][-1].content
            if not isinstance(resposta, str) or not resposta.strip():
                raise ValueError("O agente nao retornou resposta textual.")
        except Exception:
            emitir(
                EtapaDeProgresso.EXECUCAO_AGENTE,
                EstadoDeProgresso.FALHA,
                mensagem_curta="Falha durante a execução do agente",
            )
            raise
        emitir(
            EtapaDeProgresso.EXECUCAO_AGENTE,
            EstadoDeProgresso.CONCLUSAO,
            mensagem_curta="Resposta preliminar obtida",
        )

        emitir(
            EtapaDeProgresso.VERIFICACAO,
            EstadoDeProgresso.INICIO,
            mensagem_curta="Verificando evidências factuais e coerência lógica",
        )
        try:
            resposta, aprovado, origem = self._verificar_resposta(resposta, resultado["messages"])
        except Exception:
            emitir(
                EtapaDeProgresso.VERIFICACAO,
                EstadoDeProgresso.FALHA,
                mensagem_curta="Falha durante a verificação factual e lógica",
            )
            raise
        emitir(
            EtapaDeProgresso.VERIFICACAO,
            EstadoDeProgresso.CONCLUSAO,
            mensagem_curta=(
                "Verificação concluída: resposta confirmada"
                if aprovado
                else "Verificação concluída: limitação aplicada"
            ),
        )

        emitir(
            EtapaDeProgresso.PERSISTENCIA,
            EstadoDeProgresso.INICIO,
            mensagem_curta="Salvando turno e atualizando memórias",
        )
        try:
            turno = [
                MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo=consulta),
                MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo=resposta),
            ]
            memorias_pendentes = [
                RegistroDeMemoria(
                    identificador=identificador,
                    identificador_do_perfil=identificador_do_perfil,
                    tipo=TipoDeMemoria.SEMANTICA,
                    conteudo=conteudo,
                    origem=f"usuario:{identificador_da_sessao}:{identificador_do_turno}",
                )
                for identificador, conteudo in extrair_fatos_declarados(consulta).items()
            ]
            if aprovado:
                chave_do_episodio = hashlib.sha256(
                    json.dumps(chave_do_turno[1:], ensure_ascii=False).encode()
                ).hexdigest()
                memorias_pendentes.append(RegistroDeMemoria(
                    identificador="episodio:" + chave_do_episodio,
                    identificador_do_perfil=identificador_do_perfil,
                    tipo=TipoDeMemoria.EPISODICA,
                    conteudo=resposta,
                    origem=origem,
                ))

            self.sessoes.registrar_turno(*chave_do_turno, turno, memorias_pendentes)
            self._promover_memorias_pendentes(*chave_do_turno)
        except Exception:
            emitir(
                EtapaDeProgresso.PERSISTENCIA,
                EstadoDeProgresso.FALHA,
                mensagem_curta="Falha ao salvar o turno no histórico",
            )
            raise
        emitir(
            EtapaDeProgresso.PERSISTENCIA,
            EstadoDeProgresso.CONCLUSAO,
            mensagem_curta="Turno salvo no histórico",
        )
        return resposta

    def _promover_memorias_pendentes(
        self, identificador_do_perfil: str, identificador_da_sessao: str, identificador_do_turno: str
    ) -> None:
        chave = (identificador_do_perfil, identificador_da_sessao, identificador_do_turno)
        for memoria in self.sessoes.listar_memorias_pendentes(*chave):
            self.memoria.registrar_memoria(memoria)
            self.sessoes.confirmar_memoria(*chave, memoria.identificador)

    def _verificar_resposta(self, resposta, mensagens):
        evidencias = []
        nomes_permitidos = {"buscar_trechos_de_bulas", "consultar_dados_estruturados_de_medicamentos", "consultar_bula_openfda", "consultar_protocolo_clinico_interno"}
        for mensagem in mensagens:
            if getattr(mensagem, "type", None) != "tool" or getattr(mensagem, "name", None) not in nomes_permitidos:
                continue
            try:
                resultado = ResultadoDeConsultaDeFonte.model_validate_json(mensagem.content)
            except (ValueError, TypeError):
                continue
            if resultado.estado == EstadoDaConsulta.INDISPONIVEL:
                return "Limitação: uma fonte consultada está indisponível.", False, ""
            if resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS:
                evidencias.extend(resultado.evidencias)
        if not self.verificador_factual or not self.validador_de_coerencia:
            return "Limitação: verificação factual e de coerência indisponível.", False, ""
        if not evidencias:
            return "Limitação: não foram recuperadas evidências documentais para verificar a resposta.", False, ""
        try:
            factual = self.verificador_factual.verificar(resposta, evidencias)
            coerencia = self.validador_de_coerencia.validar(resposta, evidencias)
            if not factual.aprovado or factual.classificacao_geral.value != "sustentacao" or not coerencia.coerente:
                return f"Limitação: resposta não confirmada (verificação factual: {factual.classificacao_geral.value}; coerência: {'aprovada' if coerencia.coerente else 'reprovada'}).", False, ""
            origem = "verificacao:" + factual.modelo_utilizado + ":" + factual.revisao_do_modelo + ":" + ",".join(e.identificador for e in evidencias)
            return resposta, True, origem
        except Exception:
            return "Limitação: verificação factual ou de coerência indisponível.", False, ""
