"""Orquestracao de turnos confirmados e reconstituicao do checkpoint."""
from __future__ import annotations
import hashlib
import json
from typing import Any
from langchain_core.messages import RemoveMessage, HumanMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from fonte.configuracao.contratos_de_dominio import MensagemDaConversa, PapelDaMensagem, RegistroDeMemoria, TipoDeMemoria, ResultadoDeConsultaDeFonte, EstadoDaConsulta
from fonte.memoria.gerenciador_de_janela import converter_para_mensagens_langchain
from fonte.memoria.reconhecedor_de_intencao import ReconhecedorDeIntencao


class OrquestradorDeConversa:
    def __init__(self, repositorio_de_sessoes, repositorio_de_memoria, gerenciador_de_janela, agente, reconhecedor=None, verificador_factual=None, validador_de_coerencia=None):
        self.sessoes = repositorio_de_sessoes
        self.memoria = repositorio_de_memoria
        self.janela = gerenciador_de_janela
        self.agente = agente
        self.reconhecedor = reconhecedor or ReconhecedorDeIntencao()
        self.verificador_factual = verificador_factual
        self.validador_de_coerencia = validador_de_coerencia

    def conversar(self, identificador_do_perfil: str, identificador_da_sessao: str, identificador_do_turno: str, consulta: str) -> str:
        if not all((identificador_do_perfil, identificador_da_sessao, identificador_do_turno, consulta.strip())):
            raise ValueError("Perfil, sessao, turno e consulta sao obrigatorios.")
        buscar = getattr(self.sessoes, "buscar_turno", None)
        anterior = buscar(identificador_do_perfil, identificador_da_sessao, identificador_do_turno) if buscar else getattr(self.sessoes, "turnos", {}).get((identificador_do_perfil, identificador_da_sessao, identificador_do_turno), [])
        if anterior:
            if len(anterior) != 2 or anterior[0].conteudo != consulta:
                raise ValueError("Identificador de turno ja utilizado com outro conteudo.")
            self._registrar_declaracao(identificador_do_perfil, identificador_da_sessao, identificador_do_turno, consulta)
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
        chave = hashlib.sha256(json.dumps([identificador_do_perfil, identificador_da_sessao], ensure_ascii=False).encode()).hexdigest()
        configuracao = {"configurable": {"thread_id": chave}}
        # O historico duravel prevalece mesmo se uma execucao anterior falhou apos atualizar o grafo.
        mensagens = converter_para_mensagens_langchain(contexto)
        if memorias:
            from langchain_core.messages import SystemMessage
            mensagens.append(SystemMessage(content="Memorias declaradas pelo usuario, sujeitas a correcoes posteriores: " + " | ".join(m.conteudo for m in memorias)))
        if entidades.subperguntas_decompostas:
            from langchain_core.messages import SystemMessage
            mensagens.append(SystemMessage(content="Subperguntas identificadas: " + " | ".join(entidades.subperguntas_decompostas)))
        mensagens.append(HumanMessage(content=consulta))
        resultado = self.agente.invoke({"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *mensagens]}, config=configuracao)
        resposta = resultado["messages"][-1].content
        if not isinstance(resposta, str) or not resposta.strip():
            raise ValueError("O agente nao retornou resposta textual.")
        resposta, aprovado, origem = self._verificar_resposta(resposta, resultado["messages"])
        turno = [MensagemDaConversa(papel=PapelDaMensagem.USUARIO, conteudo=consulta), MensagemDaConversa(papel=PapelDaMensagem.ASSISTENTE, conteudo=resposta)]
        self.sessoes.registrar_turno(identificador_do_perfil, identificador_da_sessao, identificador_do_turno, turno)
        self._registrar_declaracao(identificador_do_perfil, identificador_da_sessao, identificador_do_turno, consulta)
        if aprovado:
            self.memoria.registrar_memoria(RegistroDeMemoria(identificador="episodio:" + hashlib.sha256((identificador_da_sessao + "\0" + identificador_do_turno).encode()).hexdigest(), identificador_do_perfil=identificador_do_perfil, tipo=TipoDeMemoria.EPISODICA, conteudo=resposta, origem=origem))
        return resposta

    def _registrar_declaracao(self, identificador_do_perfil, identificador_da_sessao, identificador_do_turno, consulta):
        entidades = self.reconhecedor.reconhecer(consulta)
        texto = consulta.lower()
        if any(expressao in texto for expressao in ("eu ", "meu ", "minha ", "tenho ", "tomo ", "uso ", "alerg")) and (entidades.medicamentos or entidades.alergias or entidades.sintomas):
            self.memoria.registrar_memoria(RegistroDeMemoria(identificador=hashlib.sha256((identificador_da_sessao + "\0" + identificador_do_turno).encode()).hexdigest(), identificador_do_perfil=identificador_do_perfil, tipo=TipoDeMemoria.SEMANTICA, conteudo=consulta, origem=f"usuario:{identificador_da_sessao}:{identificador_do_turno}"))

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
