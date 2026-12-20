"""Modelo de chat simulado, deterministico e explicito, para execucao offline.

O modelo nunca e escolhido por troca silenciosa: so e criado quando a configuracao pede
`modo_de_execucao_do_modelo="simulado"`. Ele responde de tres formas, sempre iguais para
a mesma entrada:

1. com ferramentas associadas e sem resultado de ferramenta ainda, solicita a primeira
   ferramenta cuja palavra-chave aparece na pergunta;
2. apos o resultado de uma ferramenta, redige a resposta final citando esse resultado;
3. sem ferramentas, devolve JSON de `AnaliseDeInteracaoEstruturada` quando a instrucao
   pede JSON, ou um texto simulado caso contrario.

Para cenarios de teste especificos, `respostas_roteirizadas` entrega respostas fixas em ordem.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field

MEDICAMENTOS_CONHECIDOS = (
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

PALAVRAS_CHAVE_POR_FERRAMENTA: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("consultar_bula_openfda", ("openfda", "fda", "advertencia", "reacao adversa")),
    ("consultar_dados_estruturados_de_medicamentos", ("tabela", "cadastro", "classe", "banco")),
    ("consultar_protocolo_clinico_interno", ("protocolo", "severidade")),
    ("buscar_trechos_de_bulas", ("bula", "interacao", "interage", "trecho", "contraindicacao")),
)


def normalizar_para_comparacao(texto: str) -> str:
    """Normaliza texto simples para comparacao de palavras-chave."""
    substituicoes = str.maketrans("áàâãäéèêëíìîïóòôõöúùûüç", "aaaaaeeeeiiiiooooouuuuc")
    return texto.lower().translate(substituicoes)


def extrair_texto(mensagem: BaseMessage) -> str:
    """Retorna o conteudo da mensagem como texto."""
    conteudo = mensagem.content
    return conteudo if isinstance(conteudo, str) else json.dumps(conteudo, ensure_ascii=False)


def identificar_medicamentos_no_texto(texto: str) -> list[str]:
    """Lista, em ordem fixa, os medicamentos conhecidos citados no texto."""
    texto_normalizado = normalizar_para_comparacao(texto)
    return [nome for nome in MEDICAMENTOS_CONHECIDOS if nome in texto_normalizado]


def gerar_argumentos_a_partir_do_esquema(esquema: dict[str, Any], pergunta: str) -> dict[str, Any]:
    """Preenche argumentos obrigatorios de texto com a pergunta do usuario."""
    propriedades = esquema.get("properties", {})
    obrigatorios = esquema.get("required", list(propriedades))
    argumentos: dict[str, Any] = {}
    for nome in obrigatorios:
        if nome == "nome_do_medicamento":
            medicamentos = identificar_medicamentos_no_texto(pergunta)
            argumentos[nome] = medicamentos[0] if medicamentos else ""
            continue
        tipo = propriedades.get(nome, {}).get("type", "string")
        argumentos[nome] = {"integer": 3, "number": 3.0, "boolean": True}.get(tipo, pergunta)
    return argumentos


class AdaptadorModeloSimulado(BaseChatModel):
    """Modelo de chat deterministico para testes, cadernos e avaliacao offline."""

    model_config = ConfigDict(arbitrary_types_allowed=True, protected_namespaces=())

    nome_do_modelo: str = "modelo-simulado-bulas"
    respostas_roteirizadas: list[str] = Field(default_factory=list)
    ferramentas_associadas: list[dict[str, Any]] = Field(default_factory=list)
    posicao_na_roteirizacao: int = 0

    @property
    def _llm_type(self) -> str:
        return "modelo-simulado-bulas"

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any):
        """Associa ferramentas ao modelo simulado, no mesmo contrato do modelo real."""
        esquemas = [convert_to_openai_tool(ferramenta) for ferramenta in tools]
        return self.bind(tools=esquemas, **kwargs)

    def _escolher_ferramenta(
        self, ferramentas: list[dict[str, Any]], pergunta: str
    ) -> dict[str, Any] | None:
        pergunta_normalizada = normalizar_para_comparacao(pergunta)
        por_nome = {item["function"]["name"]: item["function"] for item in ferramentas}
        for nome, palavras in PALAVRAS_CHAVE_POR_FERRAMENTA:
            if nome in por_nome and any(palavra in pergunta_normalizada for palavra in palavras):
                return por_nome[nome]
        return next(iter(por_nome.values()), None)

    def _responder_com_chamada_de_ferramenta(
        self, ferramentas: list[dict[str, Any]], pergunta: str
    ) -> AIMessage:
        funcao = self._escolher_ferramenta(ferramentas, pergunta)
        if funcao is None:
            return AIMessage(content="Resposta simulada: nenhuma ferramenta disponivel.")
        argumentos = gerar_argumentos_a_partir_do_esquema(funcao.get("parameters", {}), pergunta)
        chamada = {
            "id": f"chamada_simulada_{funcao['name']}",
            "name": funcao["name"],
            "args": argumentos,
            "type": "tool_call",
        }
        return AIMessage(content="", tool_calls=[chamada])

    def _responder_apos_ferramenta(self, mensagens: Sequence[BaseMessage]) -> AIMessage:
        resultado = extrair_texto(mensagens[-1])
        nome = getattr(mensagens[-1], "name", None) or "ferramenta"
        resumo = resultado if len(resultado) <= 400 else resultado[:400] + "..."
        return AIMessage(content=f"Resposta simulada com base em {nome}: {resumo}")

    def _responder_com_json_estruturado(self, mensagens: Sequence[BaseMessage]) -> AIMessage:
        pergunta = next(
            (extrair_texto(m) for m in reversed(mensagens) if isinstance(m, HumanMessage)), ""
        )
        medicamentos = identificar_medicamentos_no_texto(pergunta) or ["medicamento_nao_identificado"]
        grave = len(medicamentos) >= 2
        corpo = {
            "medicamentos_analisados": medicamentos,
            "nivel_de_gravidade": "grave" if grave else "indeterminada",
            "resumo_da_analise": (
                "Resposta simulada: a associacao exige avaliacao pelo prescritor."
                if grave
                else "Resposta simulada: ha poucos medicamentos para analisar uma interacao."
            ),
            "recomendacao_informativa": "Consulte o prescritor ou o farmaceutico antes de associar.",
            "fontes_citadas": ["fonte-simulada"],
            "limitacoes": "Conteudo gerado pelo modelo simulado, sem valor clinico.",
        }
        return AIMessage(content=json.dumps(corpo, ensure_ascii=False))

    def _gerar_mensagem(self, mensagens: Sequence[BaseMessage], **opcoes: Any) -> AIMessage:
        if self.respostas_roteirizadas:
            indice = min(self.posicao_na_roteirizacao, len(self.respostas_roteirizadas) - 1)
            self.posicao_na_roteirizacao += 1
            return AIMessage(content=self.respostas_roteirizadas[indice])

        ferramentas = opcoes.get("tools") or []
        ultima = mensagens[-1] if mensagens else None
        if ultima is not None and ultima.type == "tool":
            return self._responder_apos_ferramenta(mensagens)
        pergunta = extrair_texto(ultima) if ultima is not None else ""
        if ferramentas:
            return self._responder_com_chamada_de_ferramenta(ferramentas, pergunta)
        contexto = " ".join(extrair_texto(m) for m in mensagens).lower()
        if "json" in contexto:
            return self._responder_com_json_estruturado(mensagens)
        return AIMessage(content="Resposta simulada do modelo de bulas e interacoes.")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        mensagem = self._gerar_mensagem(messages, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=mensagem)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        mensagem = self._gerar_mensagem(messages, **kwargs)
        if mensagem.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": chamada["name"],
                            "args": json.dumps(chamada["args"], ensure_ascii=False),
                            "id": chamada["id"],
                            "index": posicao,
                        }
                        for posicao, chamada in enumerate(mensagem.tool_calls)
                    ],
                )
            )
            return
        palavras = extrair_texto(mensagem).split(" ")
        for posicao, palavra in enumerate(palavras):
            sufixo = "" if posicao == len(palavras) - 1 else " "
            yield ChatGenerationChunk(message=AIMessageChunk(content=palavra + sufixo))

import re

from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)


class ModeloSimuladoParaInterface(AdaptadorModeloSimulado):
    """Duble de modelo exclusivo para testes locais da interface Streamlit."""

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
