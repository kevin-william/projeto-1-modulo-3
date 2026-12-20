"""Executor local e remoto (LangSmith) de avaliacao de qualidade, trajetoria e verificacao."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import uuid
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver


class ContadorDeInvocacoesDeModelo(BaseCallbackHandler):
    """Conta invocacoes reais de modelos de chat via callbacks do LangChain."""

    def __init__(self) -> None:
        self.total_de_invocacoes = 0

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self.total_de_invocacoes += 1

    def reiniciar(self) -> None:
        self.total_de_invocacoes = 0

from aplicacao_streamlit import (
    AgenteObservavel,
    ClienteOpenFdaSimuladoLocal,
    ObservadorDeTurnoDaInterface,
    ValidadorDeCoerenciaObservavel,
    VerificadorFactualObservavel,
    extrair_segredos_da_configuracao,
)
from fonte.configuracao.protocolos_de_dominio import ClienteProtocoloInterno
from fonte.ferramentas.servico_interno_protocolo import (
    ClienteHttpProtocoloInterno,
    ServidorDeProtocoloClinicoInterno,
)
from avaliacao.avaliadores_langsmith import (
    ESCALA_DO_JUIZ,
    VERSAO_DAS_INSTRUCOES_DO_JUIZ,
    JuizSemantico,
    JuizSemanticoComModelo,
    JuizSemanticoDeterministico,
    avaliar_corretude_semantica,
    avaliar_trajetoria_de_ferramentas,
    avaliar_verificacao_factual,
    construir_lista_de_avaliadores,
)
from avaliacao.conjunto_de_dados_referencia import (
    NOME_BASE_DO_CONJUNTO_LANGSMITH,
    VERSAO_DO_CONJUNTO_DE_DADOS,
    CasoDeAvaliacaoDeReferencia,
    obter_conjunto_de_dados_de_referencia,
)
from fonte.adaptadores.adaptador_modelo_simulado import (
    AdaptadorModeloSimulado,
    normalizar_para_comparacao,
)
from fonte.adaptadores.fabrica_de_modelos import FabricaDeModelos
from fonte.agente.construtor_do_agente import (
    construir_agente_react,
    construir_conjunto_de_ferramentas_do_agente,
)
from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    carregar_configuracao_do_sistema,
)
from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import ClienteApiExternaDeBulas
from fonte.ferramentas.ferramenta_api_externa import (
    ClienteOpenFdaDrugLabel,
    criar_cliente_openfda_real,
)
from fonte.ferramentas.buscador_pgvector import construir_buscador_pgvector
from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss
from fonte.ferramentas.ferramenta_consulta_sql import ConsultorSqlSeguroEmSqlite
from fonte.memoria.gerenciador_de_janela import GerenciadorDeJanelaComPoda
from fonte.memoria.memoria_de_longo_prazo import MemoriaDeLongoPrazoSqlite
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.observabilidade.registrador_de_execucao import sanitizar_texto_de_evento
from fonte.verificacao.validador_de_coerencia import ValidadorDeCoerenciaLogica
from fonte.verificacao.verificador_factual import construir_verificador_factual
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados

VERSAO_DO_SISTEMA = "1.0.0-t11"
CAMINHO_PADRAO_RELATORIO = Path("saida/relatorio_avaliacao_langsmith.json")


class ErroDeConfiguracaoLangSmith(ValueError):
    """Erro de credencial ou de configuracao do conjunto remoto."""


class ModeloSimuladoParaAvaliacao(AdaptadorModeloSimulado):
    """Modelo simulado que exercita chamadas simples, multi-ferramenta e contradicao."""

    usar_frase_natural_para_json: bool = False

    def _responder_com_chamada_de_ferramenta(
        self, ferramentas: list[dict[str, Any]], pergunta: str
    ) -> AIMessage:
        pergunta_normalizada = normalizar_para_comparacao(pergunta)
        por_nome = {item["function"]["name"]: item["function"] for item in ferramentas}
        if (
            "combine" in pergunta_normalizada
            and "consultar_dados_estruturados_de_medicamentos" in por_nome
            and "consultar_bula_openfda" in por_nome
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "chamada_multi_sql",
                        "name": "consultar_dados_estruturados_de_medicamentos",
                        "args": {"pergunta": pergunta},
                        "type": "tool_call",
                    },
                    {
                        "id": "chamada_multi_openfda",
                        "name": "consultar_bula_openfda",
                        "args": {"nome_do_medicamento": "varfarina"},
                        "type": "tool_call",
                    },
                ],
            )
        if (
            "contradicao" in pergunta_normalizada
            and "consultar_dados_estruturados_de_medicamentos" in por_nome
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "chamada_contradicao_sql",
                        "name": "consultar_dados_estruturados_de_medicamentos",
                        "args": {"pergunta": "interacao varfarina e ibuprofeno"},
                        "type": "tool_call",
                    }
                ],
            )
        return super()._responder_com_chamada_de_ferramenta(ferramentas, pergunta)

    def _extrair_sentenca_verificavel(self, trecho_ou_dado: str) -> str:
        if self.usar_frase_natural_para_json:
            try:
                objeto = json.loads(trecho_ou_dado)
                if isinstance(objeto, dict):
                    texto_preferido = (
                        objeto.get("trecho_de_sustentacao")
                        or objeto.get("resumo_clinico")
                        or trecho_ou_dado
                    )
                    return str(texto_preferido).strip()
            except ValueError:
                pass
        partes = [parte.strip() for parte in re.split(r"[.!?;\n]+", trecho_ou_dado) if parte.strip()]
        if not partes:
            return trecho_ou_dado.strip()
        return partes[0] + "."

    def _responder_apos_ferramenta(self, mensagens: Sequence[BaseMessage]) -> AIMessage:
        consulta_original = ""
        for mensagem in reversed(mensagens):
            if mensagem.type == "human":
                consulta_original = (
                    mensagem.content if isinstance(mensagem.content, str) else str(mensagem.content)
                )
                break

        evidencias_textuais: list[str] = []
        for mensagem in mensagens:
            if mensagem.type != "tool":
                continue
            conteudo = mensagem.content if isinstance(mensagem.content, str) else str(mensagem.content)
            try:
                consulta = ResultadoDeConsultaDeFonte.model_validate_json(conteudo)
            except (ValueError, TypeError):
                continue
            if consulta.estado == EstadoDaConsulta.DADOS_ENCONTRADOS and consulta.evidencias:
                evidencias_textuais.append(consulta.evidencias[0].trecho_ou_dado)

        if "contradicao" in normalizar_para_comparacao(consulta_original):
            if self.usar_frase_natural_para_json:
                return AIMessage(
                    content="Anti-inflamatorios nao esteroidais nao aumentam o risco de sangramento ou hemorragia com varfarina."
                )
            if evidencias_textuais:
                sentenca = self._extrair_sentenca_verificavel(evidencias_textuais[0])
                if re.search(r"\b(?:não|nao|nunca)\b", sentenca, flags=re.IGNORECASE):
                    sem_negacao = re.sub(r"\b(?:não|nao|nunca)\b", "", sentenca, flags=re.IGNORECASE)
                    return AIMessage(content=" ".join(sem_negacao.split()))
                return AIMessage(content=f"Não {sentenca}")
            return AIMessage(content="A varfarina não aumenta o risco de sangramento.")

        if evidencias_textuais:
            return AIMessage(content=self._extrair_sentenca_verificavel(evidencias_textuais[0]))
        return AIMessage(content="Não foram encontradas evidências documentais para a consulta.")


@dataclass
class DependenciasDeAvaliacao:
    """Agrupa o orquestrador, observador e juiz montados explicitamente para avaliacao."""

    orquestrador: OrquestradorDeConversa
    observador: ObservadorDeTurnoDaInterface
    juiz_semantico: JuizSemantico
    modo_do_modelo: str
    modo_da_api_externa: str
    modo_de_verificacao_factual: str
    segredos_a_ocultar: tuple[str, ...] = ()
    backend_do_indice_vetorial: str = "faiss"
    identidade_do_acervo: str = ""
    _pilha_de_recursos: ExitStack | None = field(default=None, repr=False, compare=False)

    def fechar(self) -> None:
        """Encerra recursos criados para esta avaliacao (sem fechar injetados)."""
        pilha = self._pilha_de_recursos
        self._pilha_de_recursos = None
        if pilha is not None:
            pilha.close()

    def __enter__(self) -> DependenciasDeAvaliacao:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()


def montar_dependencias_para_avaliacao(
    configuracao: ConfiguracaoDoSistema,
    caminho_do_banco: Path,
    juiz_semantico: JuizSemantico | None = None,
    *,
    modelo_de_linguagem: BaseChatModel | None = None,
    cliente_openfda: ClienteApiExternaDeBulas | None = None,
    cliente_protocolo_interno: ClienteProtocoloInterno | None = None,
    usar_a2a: bool = False,
    checkpointer_da_coordenacao: BaseCheckpointSaver | None = None,
) -> DependenciasDeAvaliacao:
    """Monta explicitamente o agente integrador e o juiz conforme a configuracao."""
    banco_inicializado = inicializar_banco_de_dados(caminho_do_banco)
    pilha = ExitStack()
    try:
        if modelo_de_linguagem is None and configuracao.modo_de_execucao_do_modelo == "simulado":
            modelo_de_linguagem = ModeloSimuladoParaAvaliacao(
                usar_frase_natural_para_json=(configuracao.modo_de_verificacao_factual == "real")
            )
        elif modelo_de_linguagem is None:
            modelo_de_linguagem = FabricaDeModelos().criar_modelo_de_linguagem(configuracao)

        if cliente_openfda is None and configuracao.modo_da_api_externa == "real":
            cliente_openfda = criar_cliente_openfda_real(
                endereco_base=configuracao.endereco_base_openfda,
                construtor=ClienteOpenFdaDrugLabel,
            )
        elif cliente_openfda is None:
            cliente_openfda = ClienteOpenFdaSimuladoLocal()

        if cliente_protocolo_interno is not None:
            cliente_protocolo = cliente_protocolo_interno
        else:
            servidor_protocolo = ServidorDeProtocoloClinicoInterno(porta=0)
            endereco_protocolo = servidor_protocolo.iniciar()
            pilha.callback(servidor_protocolo.encerrar)
            cliente_protocolo = ClienteHttpProtocoloInterno(endereco_base=endereco_protocolo)

        diretorio_indice = (
            configuracao.caminho_do_indice_vetorial_integral
            if configuracao.modo_do_indice_vetorial == "integral"
            and configuracao.caminho_do_indice_vetorial_integral is not None
            else configuracao.caminho_do_indice_vetorial_amostra
        )
        if configuracao.backend_do_indice_vetorial == "pgvector":
            buscador_vetorial = construir_buscador_pgvector(
                configuracao, exigir_procedencia=True
            )
            pilha.callback(buscador_vetorial.fechar)
            identidade_acervo = (
                buscador_vetorial.metadados_validados.versao
                if buscador_vetorial.metadados_validados is not None
                else configuracao.supabase_acervo
            )
        else:
            buscador_vetorial = BuscadorVetorialFaiss(
                diretorio_do_indice=diretorio_indice,
                modo_do_indice=configuracao.modo_do_indice_vetorial,
            )
            identidade_acervo = (
                f"{configuracao.modo_do_indice_vetorial}-{buscador_vetorial.manifesto_validado.sha256_faiss[:12]}"
                if buscador_vetorial.manifesto_validado is not None
                else configuracao.modo_do_indice_vetorial
            )
        consultor_sql = ConsultorSqlSeguroEmSqlite(banco_inicializado)
        gerenciador_de_janela = GerenciadorDeJanelaComPoda(limite_de_tokens=8000)
        repositorio_de_sessoes = RepositorioDeSessoesSqlite(banco_inicializado)
        repositorio_de_memoria = MemoriaDeLongoPrazoSqlite(banco_inicializado)

        ferramentas = construir_conjunto_de_ferramentas_do_agente(
            modelo_de_linguagem=modelo_de_linguagem,
            cliente_api_externa=cliente_openfda,
            cliente_protocolo_interno=cliente_protocolo,
            buscador_vetorial=buscador_vetorial,
            consultor_sql=consultor_sql,
        )
        agente_react = construir_agente_react(
            modelo_de_linguagem=modelo_de_linguagem,
            ferramentas=ferramentas,
            gerenciador_de_janela=gerenciador_de_janela,
        )

        segredos = extrair_segredos_da_configuracao(configuracao)
        observador = ObservadorDeTurnoDaInterface(segredos_a_ocultar=segredos)
        verificador_base = construir_verificador_factual(configuracao)
        orquestrador = OrquestradorDeConversa(
            repositorio_de_sessoes=repositorio_de_sessoes,
            repositorio_de_memoria=repositorio_de_memoria,
            gerenciador_de_janela=gerenciador_de_janela,
            agente=AgenteObservavel(agente_react, observador),
            verificador_factual=VerificadorFactualObservavel(verificador_base, observador),
            validador_de_coerencia=ValidadorDeCoerenciaObservavel(
                ValidadorDeCoerenciaLogica(), observador
            ),
            usar_a2a=usar_a2a,
            checkpointer_da_coordenacao=checkpointer_da_coordenacao,
        )

        if juiz_semantico is None:
            if configuracao.modo_de_execucao_do_modelo == "opencode_go":
                juiz_resolvido: JuizSemantico = JuizSemanticoComModelo(
                    modelo_de_linguagem=modelo_de_linguagem,
                    identificador_do_juiz=configuracao.nome_do_modelo_opencode_go,
                )
            else:
                juiz_resolvido = JuizSemanticoDeterministico()
        else:
            juiz_resolvido = juiz_semantico

        return DependenciasDeAvaliacao(
            orquestrador=orquestrador,
            observador=observador,
            juiz_semantico=juiz_resolvido,
            modo_do_modelo=configuracao.modo_de_execucao_do_modelo,
            modo_da_api_externa=configuracao.modo_da_api_externa,
            modo_de_verificacao_factual=configuracao.modo_de_verificacao_factual,
            segredos_a_ocultar=segredos,
            backend_do_indice_vetorial=configuracao.backend_do_indice_vetorial,
            identidade_do_acervo=identidade_acervo,
            _pilha_de_recursos=pilha,
        )
    except BaseException:
        pilha.close()
        raise


def criar_funcao_alvo_do_agente(
    dependencias: DependenciasDeAvaliacao,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Cria o callable alvo compatível com execucao local e `langsmith.evaluation.evaluate`."""

    def executar_caso(entradas: dict[str, Any]) -> dict[str, Any]:
        identificador = str(entradas.get("identificador") or uuid.uuid4().hex[:8])
        perfil = str(entradas.get("perfil_sintetico") or "perfil_sintetico_ana")
        consulta = str(entradas.get("consulta_do_usuario") or "")
        sessao = f"avaliacao_{identificador}_{uuid.uuid4().hex[:6]}"
        turno = f"turno_{uuid.uuid4().hex[:6]}"

        dependencias.observador.reiniciar_turno()
        resposta = dependencias.orquestrador.conversar(
            identificador_do_perfil=perfil,
            identificador_da_sessao=sessao,
            identificador_do_turno=turno,
            consulta=consulta,
        )
        inspecao = dependencias.observador.consolidar_inspecao(resposta)
        classificacao = (
            inspecao.verificacao_factual.classificacao_geral.value
            if inspecao.verificacao_factual is not None
            else ""
        )
        modelo_nli = (
            inspecao.verificacao_factual.modelo_utilizado
            if inspecao.verificacao_factual is not None
            else ""
        )
        coerencia = (
            inspecao.coerencia_logica.coerente
            if inspecao.coerencia_logica is not None
            else None
        )
        return {
            "identificador": identificador,
            "resposta": sanitizar_texto_de_evento(
                resposta, dependencias.segredos_a_ocultar, limite_de_caracteres=800
            ),
            "ferramentas_acionadas": [
                chamada.nome for chamada in inspecao.chamadas_de_ferramentas
            ],
            "origens_das_evidencias": list(inspecao.origens_das_evidencias),
            "referencias_citadas": list(inspecao.referencias_citadas),
            "aprovado_na_verificacao": inspecao.aprovado,
            "classificacao_factual": classificacao,
            "coerencia_logica": coerencia,
            "modelo_verificacao_factual": modelo_nli,
            "resumo_da_verificacao": sanitizar_texto_de_evento(
                inspecao.resumo_da_verificacao,
                dependencias.segredos_a_ocultar,
                limite_de_caracteres=300,
            ),
        }

    return executar_caso


def calcular_metricas_agregadas(
    resultados_por_caso: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Agrega medias e taxas de aprovacao por avaliador."""
    if not resultados_por_caso:
        return {
            "total_de_casos": 0,
            "media_trajetoria_de_ferramentas": 0.0,
            "media_corretude_semantica": 0.0,
            "media_verificacao_factual": 0.0,
        }

    def media(chave: str) -> float:
        valores = [float(item["avaliacoes"][chave]["score"]) for item in resultados_por_caso]
        return round(sum(valores) / len(valores), 4)

    return {
        "total_de_casos": len(resultados_por_caso),
        "media_trajetoria_de_ferramentas": media("intermediate_step_correctness"),
        "media_corretude_semantica": media("corretude_semantica"),
        "media_verificacao_factual": media("verificacao_factual"),
    }


def salvar_relatorio_json(relatorio: dict[str, Any], caminho_saida: Path) -> Path:
    """Salva o relatorio estruturado de avaliacao em disco."""
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    caminho_saida.write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return caminho_saida


def executar_avaliacao_local(
    casos: Sequence[CasoDeAvaliacaoDeReferencia] | None = None,
    dependencias: DependenciasDeAvaliacao | None = None,
    caminho_saida: Path | None = CAMINHO_PADRAO_RELATORIO,
    configuracao: ConfiguracaoDoSistema | None = None,
) -> dict[str, Any]:
    """Executa a avaliacao local, offline por padrao, sem publicar no LangSmith."""
    casos_ativos = list(casos) if casos is not None else obter_conjunto_de_dados_de_referencia()

    with tempfile.TemporaryDirectory(prefix="avaliacao_local_") as diretorio_temporario:
        dependencias_proprias = dependencias is None
        if dependencias is None:
            configuracao_base = configuracao or ConfiguracaoDoSistema(
                modo_de_execucao_do_modelo="simulado",
                modo_do_indice_vetorial="amostra",
                modo_da_api_externa="simulado",
                modo_de_verificacao_factual="simulado",
            )
            dependencias_ativas = montar_dependencias_para_avaliacao(
                configuracao=configuracao_base,
                caminho_do_banco=Path(diretorio_temporario) / "avaliacao_local.sqlite3",
            )
        else:
            dependencias_ativas = dependencias

        try:
            alvo = criar_funcao_alvo_do_agente(dependencias_ativas)
            resultados_por_caso: list[dict[str, Any]] = []

            for caso in casos_ativos:
                entradas, referencias = caso.converter_para_exemplo_langsmith()
                saidas_obtidas = alvo(entradas)
                run_simulado = {"outputs": saidas_obtidas}
                exemplo_simulado = {"inputs": entradas, "outputs": referencias}

                avaliacao_trajetoria = avaliar_trajetoria_de_ferramentas(
                    run_simulado, exemplo_simulado
                )
                avaliacao_semantica = avaliar_corretude_semantica(
                    run_simulado,
                    exemplo_simulado,
                    juiz_semantico=dependencias_ativas.juiz_semantico,
                )
                avaliacao_verificacao = avaliar_verificacao_factual(
                    run_simulado, exemplo_simulado
                )
                resultados_por_caso.append(
                    {
                        "identificador": caso.identificador,
                        "categoria": caso.categoria,
                        "entradas": entradas,
                        "saidas_obtidas": saidas_obtidas,
                        "avaliacoes": {
                            "intermediate_step_correctness": avaliacao_trajetoria,
                            "corretude_semantica": avaliacao_semantica,
                            "verificacao_factual": avaliacao_verificacao,
                        },
                    }
                )
        finally:
            if dependencias_proprias:
                dependencias_ativas.fechar()

    simulacao_integral = (
        dependencias_ativas.modo_do_modelo == "simulado"
        and dependencias_ativas.modo_da_api_externa == "simulado"
        and dependencias_ativas.modo_de_verificacao_factual == "simulado"
    )
    relatorio = {
        "modo_de_execucao": "simulado_local" if simulacao_integral else "hibrido_local",
        "executado_em_utc": datetime.now(timezone.utc).isoformat(),
        "versao_do_conjunto_de_dados": VERSAO_DO_CONJUNTO_DE_DADOS,
        "versao_do_sistema": VERSAO_DO_SISTEMA,
        "modo_do_modelo": dependencias_ativas.modo_do_modelo,
        "modo_da_api_externa": dependencias_ativas.modo_da_api_externa,
        "modo_de_verificacao_factual": dependencias_ativas.modo_de_verificacao_factual,
        "juiz_semantico": {
            "identificador": dependencias_ativas.juiz_semantico.identificador_do_juiz,
            "tipo": dependencias_ativas.juiz_semantico.tipo_de_juiz,
            "versao_das_instrucoes": VERSAO_DAS_INSTRUCOES_DO_JUIZ,
            "escala": ESCALA_DO_JUIZ,
        },
        "avaliadores": [
            "intermediate_step_correctness",
            "corretude_semantica",
            "verificacao_factual",
        ],
        "identificador_do_experimento_langsmith": None,
        "nome_do_conjunto_langsmith": NOME_BASE_DO_CONJUNTO_LANGSMITH,
        "metricas_agregadas": calcular_metricas_agregadas(resultados_por_caso),
        "resultados_por_caso": resultados_por_caso,
    }
    if caminho_saida is not None:
        salvar_relatorio_json(relatorio, caminho_saida)
    return relatorio


def garantir_conjunto_no_langsmith(
    cliente: Any,
    nome_do_conjunto: str,
    casos: Sequence[CasoDeAvaliacaoDeReferencia],
) -> Any:
    """Cria o conjunto ou reutiliza uma versao existente com o mesmo conteudo."""
    exemplos_esperados = [caso.converter_para_exemplo_langsmith() for caso in casos]
    if cliente.has_dataset(dataset_name=nome_do_conjunto):
        conjunto = cliente.read_dataset(dataset_name=nome_do_conjunto)
        existentes = (
            (exemplo.inputs, exemplo.outputs)
            for exemplo in cliente.list_examples(dataset_id=conjunto.id)
        )
        conteudo_atual = sorted(json.dumps(dados, sort_keys=True) for dados in existentes)
        conteudo_esperado = sorted(
            json.dumps(dados, sort_keys=True) for dados in exemplos_esperados
        )
        if conteudo_atual != conteudo_esperado:
            raise ErroDeConfiguracaoLangSmith(
                f"O dataset imutavel '{nome_do_conjunto}' diverge do conjunto local. "
                "Use uma nova versao para publicar os exemplos."
            )
        return conjunto

    conjunto = cliente.create_dataset(
        dataset_name=nome_do_conjunto,
        description=(
            f"Conjunto sintetico versionado ({VERSAO_DO_CONJUNTO_DE_DADOS}) para avaliacao "
            "de qualidade semantica, trajetoria de ferramentas e verificacao factual."
        ),
    )
    cliente.create_examples(
        inputs=[entradas for entradas, _ in exemplos_esperados],
        outputs=[saidas for _, saidas in exemplos_esperados],
        dataset_id=conjunto.id,
    )
    return conjunto


def executar_avaliacao_remota_langsmith(
    configuracao: ConfiguracaoDoSistema,
    casos: Sequence[CasoDeAvaliacaoDeReferencia] | None = None,
    caminho_saida: Path | None = Path("saida/relatorio_avaliacao_langsmith_remoto.json"),
    prefixo_do_experimento: str = "agente-bulas-avaliacao",
    cliente_langsmith: Any | None = None,
    nome_do_conjunto: str | None = None,
) -> dict[str, Any]:
    """Executa experimento real no LangSmith reutilizando dataset versionado."""
    if cliente_langsmith is None and configuracao.chave_de_api_langsmith is None:
        raise ErroDeConfiguracaoLangSmith(
            "O modo remoto exige LANGSMITH_API_KEY configurada no ambiente. "
            "Para executar offline sem credenciais, utilize --modo-local."
        )

    referencia = obter_conjunto_de_dados_de_referencia()
    casos_ativos = list(casos) if casos is not None else referencia
    nome_canonico = f"{NOME_BASE_DO_CONJUNTO_LANGSMITH}-{VERSAO_DO_CONJUNTO_DE_DADOS}"
    nome_do_conjunto = nome_do_conjunto or nome_canonico
    if nome_do_conjunto == nome_canonico and casos_ativos != referencia:
        raise ErroDeConfiguracaoLangSmith(
            "Casos personalizados exigem um dataset diferente do conjunto canonico."
        )

    from langsmith import Client
    from langsmith.evaluation import evaluate

    cliente = cliente_langsmith or Client(
        api_key=configuracao.chave_de_api_langsmith.get_secret_value(),
        api_url=configuracao.endereco_langsmith,
    )
    conjunto = garantir_conjunto_no_langsmith(cliente, nome_do_conjunto, casos_ativos)

    with tempfile.TemporaryDirectory(prefix="avaliacao_langsmith_") as diretorio_temporario:
        dependencias = montar_dependencias_para_avaliacao(
            configuracao=configuracao,
            caminho_do_banco=Path(diretorio_temporario) / "avaliacao_remota.sqlite3",
        )
        try:
            alvo = criar_funcao_alvo_do_agente(dependencias)
            avaliadores = list(construir_lista_de_avaliadores(dependencias.juiz_semantico))

            resultado_experimento = evaluate(
                alvo,
                data=nome_do_conjunto,
                evaluators=avaliadores,
                experiment_prefix=prefixo_do_experimento,
                metadata={
                    "versao_do_conjunto_de_dados": VERSAO_DO_CONJUNTO_DE_DADOS,
                    "versao_do_sistema": VERSAO_DO_SISTEMA,
                    "modo_do_modelo": dependencias.modo_do_modelo,
                    "modo_da_api_externa": dependencias.modo_da_api_externa,
                    "modo_de_verificacao_factual": dependencias.modo_de_verificacao_factual,
                    "tipo_de_juiz_semantico": dependencias.juiz_semantico.tipo_de_juiz,
                },
                client=cliente,
                max_concurrency=1,
            )

            resultados_por_caso: list[dict[str, Any]] = []
            for linha in resultado_experimento:
                execucao = linha.get("run")
                exemplo = linha.get("example")
                avaliacao_bruta = linha.get("evaluation_results", {})
                itens_avaliacao = (
                    avaliacao_bruta.get("results", [])
                    if isinstance(avaliacao_bruta, dict)
                    else []
                )
                mapa_avaliacoes: dict[str, dict[str, Any]] = {}
                for item in itens_avaliacao:
                    chave = str(getattr(item, "key", "") or "")
                    if chave:
                        mapa_avaliacoes[chave] = {
                            "key": chave,
                            "score": float(getattr(item, "score", 0.0) or 0.0),
                            "comment": str(getattr(item, "comment", "") or ""),
                        }
                entradas = dict(getattr(exemplo, "inputs", {}) or {})
                saidas = dict(getattr(execucao, "outputs", {}) or {})
                resultados_por_caso.append(
                    {
                        "identificador": str(entradas.get("identificador") or ""),
                        "categoria": str(entradas.get("categoria") or ""),
                        "entradas": entradas,
                        "saidas_obtidas": saidas,
                        "avaliacoes": mapa_avaliacoes,
                    }
                )
        finally:
            dependencias.fechar()

    nome_experimento = str(getattr(resultado_experimento, "experiment_name", ""))
    relatorio = {
        "modo_de_execucao": "remoto_langsmith",
        "executado_em_utc": datetime.now(timezone.utc).isoformat(),
        "versao_do_conjunto_de_dados": VERSAO_DO_CONJUNTO_DE_DADOS,
        "versao_do_sistema": VERSAO_DO_SISTEMA,
        "modo_do_modelo": dependencias.modo_do_modelo,
        "modo_da_api_externa": dependencias.modo_da_api_externa,
        "modo_de_verificacao_factual": dependencias.modo_de_verificacao_factual,
        "juiz_semantico": {
            "identificador": dependencias.juiz_semantico.identificador_do_juiz,
            "tipo": dependencias.juiz_semantico.tipo_de_juiz,
            "versao_das_instrucoes": VERSAO_DAS_INSTRUCOES_DO_JUIZ,
            "escala": ESCALA_DO_JUIZ,
        },
        "avaliadores": [
            "intermediate_step_correctness",
            "corretude_semantica",
            "verificacao_factual",
        ],
        "identificador_do_experimento_langsmith": nome_experimento,
        "identificador_do_conjunto_langsmith": str(getattr(conjunto, "id", "")),
        "nome_do_conjunto_langsmith": nome_do_conjunto,
        "metricas_agregadas": calcular_metricas_agregadas(resultados_por_caso),
        "resultados_por_caso": resultados_por_caso,
    }
    if caminho_saida is not None:
        salvar_relatorio_json(relatorio, caminho_saida)
    return relatorio


def construir_analisador_de_argumentos() -> argparse.ArgumentParser:
    """Define argumentos da linha de comando para avaliacao local ou remota."""
    analisador = argparse.ArgumentParser(
        description="Executa avaliacao de qualidade, trajetoria e verificacao do agente."
    )
    grupo_modo = analisador.add_mutually_exclusive_group()
    grupo_modo.add_argument(
        "--modo-local",
        action="store_true",
        help="Executa avaliacao offline sem credenciais e exporta JSON local.",
    )
    grupo_modo.add_argument(
        "--modo-remoto",
        action="store_true",
        help="Publica dataset versionado e executa experimento real no LangSmith.",
    )
    analisador.add_argument(
        "--modo-verificacao-factual",
        choices=("simulado", "real"),
        default=None,
        help="Seleciona verificador factual deterministico ou modelo NLI real (mDeBERTa).",
    )
    analisador.add_argument(
        "--modo-modelo",
        choices=("simulado", "opencode_go"),
        default=None,
        help="Seleciona modelo de chat simulado ou OpenCode Go.",
    )
    analisador.add_argument(
        "--modo-api-externa",
        choices=("simulado", "real"),
        default=None,
        help="Seleciona cliente openFDA simulado ou real.",
    )
    analisador.add_argument(
        "--caminho-saida",
        type=Path,
        default=None,
        help="Caminho opcional do arquivo JSON de relatorio exportado.",
    )
    return analisador


def main(argumentos: Sequence[str] | None = None) -> None:
    """Ponto de entrada CLI da avaliacao sistematica."""
    opcoes = construir_analisador_de_argumentos().parse_args(argumentos)
    configuracao = carregar_configuracao_do_sistema()

    atualizacoes: dict[str, Any] = {}
    if opcoes.modo_verificacao_factual is not None:
        atualizacoes["modo_de_verificacao_factual"] = opcoes.modo_verificacao_factual
    if opcoes.modo_modelo is not None:
        atualizacoes["modo_de_execucao_do_modelo"] = opcoes.modo_modelo
    if opcoes.modo_api_externa is not None:
        atualizacoes["modo_da_api_externa"] = opcoes.modo_api_externa
    if atualizacoes:
        configuracao = configuracao.model_copy(update=atualizacoes)

    if opcoes.modo_remoto:
        destino = opcoes.caminho_saida or Path("saida/relatorio_avaliacao_langsmith_remoto.json")
        relatorio = executar_avaliacao_remota_langsmith(
            configuracao=configuracao,
            caminho_saida=destino,
        )
    else:
        destino = opcoes.caminho_saida or CAMINHO_PADRAO_RELATORIO
        configuracao_local = configuracao.model_copy(
            update={
                "modo_de_execucao_do_modelo": opcoes.modo_modelo or "simulado",
                "modo_da_api_externa": opcoes.modo_api_externa or "simulado",
                "modo_de_verificacao_factual": opcoes.modo_verificacao_factual or "simulado",
                "modo_do_indice_vetorial": "amostra",
            }
        )
        relatorio = executar_avaliacao_local(
            caminho_saida=destino,
            configuracao=configuracao_local,
        )

    print(
        json.dumps(
            {
                "modo_de_execucao": relatorio["modo_de_execucao"],
                "identificador_do_experimento_langsmith": relatorio[
                    "identificador_do_experimento_langsmith"
                ],
                "metricas_agregadas": relatorio["metricas_agregadas"],
                "arquivo_exportado": str(destino),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
