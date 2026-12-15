"""Orquestracao de turnos confirmados, reconstituicao do checkpoint e roteamento de cache."""
from __future__ import annotations

import hashlib
import inspect
import json
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from fonte.cache.cache_analises_verificadas import (
    AnaliseDocumentalVerificada,
    EvidenciaDocumentalCacheada,
    RepositorioDeAnalisesVerificadasSqlite,
    VersoesDeProcessamento,
    extrair_escopo_documental_da_consulta,
)
from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    MensagemDaConversa,
    OrigemDaEvidencia,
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
from fonte.ferramentas.ferramenta_api_externa import traduzir_medicamento_para_openfda
from fonte.ferramentas.ferramenta_busca_vetorial import (
    _base_monocomponente,
    _extrair_principio_base_sem_sal,
    _normalizar_nome_exato,
    extrair_interacao_explicita,
    extrair_nomes_solicitados,
    normalizar_consulta_de_bula,
)
from fonte.observabilidade.registrador_de_execucao import (
    AdaptadorCallbackDeProgresso,
    EstadoDeProgresso,
    EtapaDeProgresso,
    EventoDeProgresso,
    ObservadorDeProgresso,
    RastreadorDeCache,
)


def _menciona_algum_nome(texto: str, nomes: set[str]) -> bool:
    normalizado = _normalizar_nome_exato(texto)
    return any(re.search(r"(?<!\w)" + re.escape(nome) + r"(?!\w)", normalizado) for nome in nomes)


def _corresponde_ao_pedido_openfda(evidencia: EvidenciaDocumental, termos: set[str]) -> bool:
    referencia = evidencia.referencia
    consulta = re.search(r"(?:^| \| )termo=([^|]+)", referencia)
    if consulta and _normalizar_nome_exato(consulta.group(1)) not in termos:
        return False
    identidade = re.findall(r"(?:^| \| )(?:generic_name|substance_name)=([^|]+)", referencia)
    if identidade:
        return any(_menciona_algum_nome(nome, termos) for nome in identidade)
    return _menciona_algum_nome(referencia + " " + evidencia.trecho_ou_dado, termos)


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
        repositorio_de_analises: RepositorioDeAnalisesVerificadasSqlite | None = None,
        rastreador_de_cache: RastreadorDeCache | None = None,
        modo_de_execucao: Literal["real", "simulado"] = "simulado",
        versoes_de_cache: VersoesDeProcessamento | None = None,
    ) -> None:
        self.sessoes = repositorio_de_sessoes
        self.memoria = repositorio_de_memoria
        self.janela = gerenciador_de_janela
        self.agente = agente
        self.reconhecedor = reconhecedor or ReconhecedorDeIntencao()
        self.verificador_factual = verificador_factual
        self.validador_de_coerencia = validador_de_coerencia
        self.observador_de_progresso = observador_de_progresso
        # Respostas livres nao comprovam independencia de contexto nem validade
        # das fontes. Suspender o N3 ate existir uma analise estruturada segura.
        self.repositorio_de_analises = None
        self.rastreador_de_cache = rastreador_de_cache
        self.modo_de_execucao: Literal["real", "simulado"] = modo_de_execucao
        self._versoes_de_cache = versoes_de_cache

    def _obter_versoes_de_cache(self) -> VersoesDeProcessamento:
        if self._versoes_de_cache is not None:
            return self._versoes_de_cache
        verificador_interno = getattr(self.verificador_factual, "_verificador", self.verificador_factual)
        estrategia = getattr(verificador_interno, "estrategia", None)
        return VersoesDeProcessamento(
            modo_de_execucao=self.modo_de_execucao,
            modelo_utilizado=str(getattr(estrategia, "nome", "") or ""),
            revisao_do_modelo=str(getattr(estrategia, "revisao", "") or ""),
        )

    def _registrar_evento_de_cache(
        self,
        nivel: Literal["nivel_1_nli", "nivel_2_indice", "nivel_3_analise"],
        resultado: Literal["hit", "miss", "invalidado", "expirado", "gravado", "ignorado"],
        proveniencia: str = "",
    ) -> None:
        if self.rastreador_de_cache is not None:
            self.rastreador_de_cache.registrar(
                nivel, resultado, proveniencia=proveniencia, modo=self.modo_de_execucao
            )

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
        fatos: list[str] = []
        escopo_documental = None
        analise_em_cache: AnaliseDocumentalVerificada | None = None
        versoes_ativas = self._obter_versoes_de_cache()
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

            # Roteamento Nivel 3: consulta analise documental estruturada e verificada antes do agente
            if self.repositorio_de_analises is not None:
                escopo_documental = extrair_escopo_documental_da_consulta(consulta, entidades)
                if escopo_documental is not None:
                    analise_em_cache = self.repositorio_de_analises.consultar(
                        escopo=escopo_documental.escopo,
                        medicamento_origem=escopo_documental.medicamento_origem,
                        medicamento_destino=escopo_documental.medicamento_destino,
                        simetrica=escopo_documental.simetrica,
                        versoes=versoes_ativas,
                    )
                    if analise_em_cache is not None:
                        self._registrar_evento_de_cache(
                            "nivel_3_analise", "hit", proveniencia="sqlite_cache_analise"
                        )
                    else:
                        self._registrar_evento_de_cache(
                            "nivel_3_analise", "miss", proveniencia="sqlite_cache_analise"
                        )

            if entidades.subperguntas_decompostas:
                mensagens.append(SystemMessage(content="Subperguntas identificadas: " + " | ".join(entidades.subperguntas_decompostas)))
            if analise_em_cache is not None and (fatos or historico):
                mensagens.append(
                    SystemMessage(
                        content=(
                            "Fatos documentais verificados em cache para referencia "
                            "(considerar sempre o contexto individual do perfil): "
                            + analise_em_cache.resumo_documental
                        )
                    )
                )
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

        evidencias_do_turno: list[EvidenciaDocumental] = []
        usou_atalho_nivel_3 = analise_em_cache is not None and not fatos and not historico
        if usou_atalho_nivel_3 and analise_em_cache is not None:
            resposta_preliminar = analise_em_cache.resumo_documental
            evidencias_do_turno = [
                EvidenciaDocumental(
                    identificador=ev.identificador,
                    referencia=ev.referencia,
                    trecho_ou_dado=ev.trecho_ou_dado,
                    origem=ev.origem,
                )
                for ev in analise_em_cache.evidencias
            ]
            mensagens_para_verificacao: list[Any] = []
        else:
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
                resposta_preliminar = resultado["messages"][-1].content
                if not isinstance(resposta_preliminar, str) or not resposta_preliminar.strip():
                    raise ValueError("O agente nao retornou resposta textual.")
                mensagens_para_verificacao = resultado["messages"]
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
            if usou_atalho_nivel_3:
                resposta, aprovado, origem = self._verificar_resposta_com_evidencias(
                    resposta_preliminar,
                    evidencias_do_turno,
                    identificador_do_perfil=identificador_do_perfil,
                )
            else:
                resposta, aprovado, origem, evidencias_do_turno = self._verificar_resposta_detalhada(
                    resposta_preliminar,
                    mensagens_para_verificacao,
                    identificador_do_perfil=identificador_do_perfil,
                    consulta_original=consulta,
                )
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

        # Persiste analise documental estruturada no Nivel 3 apenas quando aprovada e independente de perfil
        if (
            aprovado
            and self.repositorio_de_analises is not None
            and escopo_documental is not None
            and analise_em_cache is None
            and not fatos
            and not historico
            and evidencias_do_turno
        ):
            analise_nova = AnaliseDocumentalVerificada(
                escopo=escopo_documental.escopo,
                medicamento_origem=escopo_documental.medicamento_origem,
                medicamento_destino=escopo_documental.medicamento_destino,
                simetrica=escopo_documental.simetrica,
                resumo_documental=resposta,
                evidencias=[
                    EvidenciaDocumentalCacheada(
                        identificador=ev.identificador,
                        referencia=ev.referencia,
                        trecho_ou_dado=ev.trecho_ou_dado,
                        origem=ev.origem,
                        medicamento_origem=escopo_documental.medicamento_origem,
                        medicamento_destino=escopo_documental.medicamento_destino,
                    )
                    for ev in evidencias_do_turno
                ],
                versoes=versoes_ativas,
                verificacao_factual_aprovada=True,
                coerencia_aprovada=True,
                independente_de_perfil=True,
            )
            if self.repositorio_de_analises.registrar(analise_nova):
                self._registrar_evento_de_cache(
                    "nivel_3_analise", "gravado", proveniencia="sqlite_cache_analise"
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

    def _executar_verificador_factual(
        self,
        resposta: str,
        evidencias: list[EvidenciaDocumental],
        identificador_do_perfil: str | None = None,
    ):
        assert self.verificador_factual is not None
        if identificador_do_perfil is not None:
            assinatura = inspect.signature(self.verificador_factual.verificar)
            if "identificador_do_perfil" in assinatura.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in assinatura.parameters.values()
            ):
                return self.verificador_factual.verificar(
                    resposta, evidencias, identificador_do_perfil=identificador_do_perfil
                )
        return self.verificador_factual.verificar(resposta, evidencias)

    def _verificar_resposta_com_evidencias(
        self,
        resposta: str,
        evidencias: list[EvidenciaDocumental],
        *,
        identificador_do_perfil: str | None = None,
    ) -> tuple[str, bool, str]:
        if not self.verificador_factual or not self.validador_de_coerencia:
            return "Limitação: verificação factual e de coerência indisponível.", False, ""
        if not evidencias:
            return "Limitação: não foram recuperadas evidências documentais para verificar a resposta.", False, ""
        try:
            factual = self._executar_verificador_factual(
                resposta, evidencias, identificador_do_perfil=identificador_do_perfil
            )
            coerencia = self.validador_de_coerencia.validar(resposta, evidencias)
            if factual.classificacao_geral.value == "indisponivel":
                return ("Limitação: o verificador factual está indisponível; "
                        "não foi possível confirmar a resposta. Verifique os recursos locais e tente novamente."), False, ""
            if not factual.aprovado or factual.classificacao_geral.value != "sustentacao" or not coerencia.coerente:
                return f"Limitação: resposta não confirmada (verificação factual: {factual.classificacao_geral.value}; coerência: {'aprovada' if coerencia.coerente else 'reprovada'}).", False, ""
            origem = "verificacao:" + factual.modelo_utilizado + ":" + factual.revisao_do_modelo + ":" + ",".join(e.identificador for e in evidencias)
            return resposta, True, origem
        except Exception:
            return "Limitação: verificação factual ou de coerência indisponível.", False, ""

    def _verificar_resposta_detalhada(
        self,
        resposta: str,
        mensagens: list[Any],
        *,
        identificador_do_perfil: str | None = None,
        consulta_original: str = "",
    ) -> tuple[str, bool, str, list[EvidenciaDocumental]]:
        evidencias: list[EvidenciaDocumental] = []
        nomes_permitidos = {
            "buscar_trechos_de_bulas",
            "consultar_dados_estruturados_de_medicamentos",
            "consultar_bula_openfda",
            "consultar_protocolo_clinico_interno",
        }
        consulta_normalizada = normalizar_consulta_de_bula(consulta_original)
        pedido = next(
            (nomes for parte in re.split(r"[?!.,;]", consulta_original)
             if (nomes := extrair_nomes_solicitados(parte)) is not None),
            None,
        )
        if pedido is None and (
            _base_monocomponente(consulta_normalizada) not in (None, "pergunta", "consulta", "bula", "bulas")
            or re.fullmatch(r"[\w-]+(?: e [\w-]+)+", consulta_normalizada)
        ):
            pedido = consulta_normalizada.split(" e ")
        interacao = extrair_interacao_explicita(consulta_original)
        nomes_pedidos = {interacao[0]} if interacao else set(pedido or ())
        gerais = {"sangramento", "interacao", "interacoes", "alergia", "dor", "febre"}
        ausencia_faiss = None
        for mensagem in mensagens:
            if getattr(mensagem, "type", None) != "tool" or getattr(mensagem, "name", None) not in nomes_permitidos:
                continue
            try:
                resultado = ResultadoDeConsultaDeFonte.model_validate_json(mensagem.content)
            except (ValueError, TypeError):
                continue
            if resultado.estado == EstadoDaConsulta.INDISPONIVEL:
                return "Limitação: uma fonte consultada está indisponível.", False, "", []
            if (resultado.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
                and getattr(mensagem, "name", None) == "buscar_trechos_de_bulas"):
                ausencia_faiss = resultado
            if resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS:
                evidencias.extend(resultado.evidencias)
        # O modelo pode alterar argumentos de ferramenta. Para um produto explicitamente
        # pedido após "sobre", nao admitir bulas de outro nome como suporte clínico.
        if nomes_pedidos and not nomes_pedidos.issubset(gerais):
            bases_pedidas = {_base_monocomponente(nome) for nome in nomes_pedidos} - {None}
            termos_openfda = nomes_pedidos | {
                _extrair_principio_base_sem_sal(nome) for nome in nomes_pedidos
            } | {traduzir_medicamento_para_openfda(nome) for nome in nomes_pedidos}
            evidencias_filtradas: list[EvidenciaDocumental] = []
            for evidencia in evidencias:
                if evidencia.origem == OrigemDaEvidencia.CATALOGO_SQLITE:
                    try:
                        linha = json.loads(evidencia.trecho_ou_dado)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(linha, dict):
                        continue
                    nomes_sql = {_normalizar_nome_exato(str(linha.get(campo, ""))) for campo in
                                 ("nome_padronizado", "medicamento_origem", "medicamento_destino")}
                    if nomes_sql.intersection(nomes_pedidos):
                        evidencias_filtradas.append(evidencia)
                    continue
                if evidencia.origem in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL):
                    marcador = re.search(r"(?:^| \| )medicamento=([^|]+)", evidencia.referencia)
                    nome = _normalizar_nome_exato(marcador.group(1)) if marcador else ""
                    if nome not in nomes_pedidos and _base_monocomponente(nome) not in bases_pedidas:
                        return "Limitação: a bula recuperada não corresponde ao medicamento solicitado. Confira o nome ou consulte outra fonte.", False, "", []
                    if interacao and not _menciona_algum_nome(evidencia.trecho_ou_dado, {interacao[1]}):
                        return "Limitação: o trecho recuperado não menciona os dois medicamentos solicitados.", False, "", []
                    evidencias_filtradas.append(evidencia)
                    continue
                texto_fonte = evidencia.referencia + " " + evidencia.trecho_ou_dado
                if evidencia.origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA:
                    encontrou_nome = _corresponde_ao_pedido_openfda(evidencia, termos_openfda)
                else:
                    encontrou_nome = _menciona_algum_nome(texto_fonte, nomes_pedidos)
                if encontrou_nome and (not interacao or _menciona_algum_nome(texto_fonte, {interacao[1]})):
                    evidencias_filtradas.append(evidencia)
            evidencias = evidencias_filtradas
        elif ausencia_faiss is not None:
            evidencias = [item for item in evidencias if item.origem != OrigemDaEvidencia.CATALOGO_SQLITE]
        if ausencia_faiss is not None and not evidencias:
            if "mais de uma bula" in ausencia_faiss.mensagem_de_diagnostico.casefold():
                return "Limitação: o nome corresponde a mais de uma bula no índice. Não foi possível determinar qual produto consultar; peça orientação sobre a identificação.", False, "", []
            return "Limitação: não foi encontrada bula pertinente no índice configurado para a consulta. Confira o nome ou consulte outra fonte.", False, "", []
        texto_final, aprovado, origem = self._verificar_resposta_com_evidencias(
            resposta, evidencias, identificador_do_perfil=identificador_do_perfil
        )
        return texto_final, aprovado, origem, evidencias

    def _verificar_resposta(self, resposta, mensagens):
        texto, aprovado, origem, _ = self._verificar_resposta_detalhada(resposta, mensagens)
        return texto, aprovado, origem
