"""Adaptador direto para o OpenCode Go, integrado ao LangChain como `BaseChatModel`.

Suporta dois protocolos, escolhidos explicitamente na configuracao:

- ``anthropic``: Anthropic Messages (`/messages`), configuracao de referencia do `minimax-m3`;
- ``openai``: compativel com OpenAI (`/chat/completions`).

Streaming: este adaptador NAO entrega tokens de forma incremental. `stream` usa o
comportamento padrao do LangChain e devolve um unico bloco com a resposta completa.
Credenciais nunca aparecem em logs, representacoes ou mensagens de excecao.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal, Sequence

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field, SecretStr

VERSAO_DA_API_ANTHROPIC = "2023-06-01"
AGENTE_DE_USUARIO = "agente-bulas-interacoes/1.0"

ProtocoloDoProvedor = Literal["anthropic", "openai"]


class ErroDoProvedorDeModelo(RuntimeError):
    """Falha ao chamar o provedor de modelo, sem dados sensiveis na mensagem."""


def converter_conteudo_em_texto(conteudo: Any) -> str:
    """Normaliza o conteudo de uma mensagem LangChain para texto."""
    if isinstance(conteudo, str):
        return conteudo
    if isinstance(conteudo, list):
        partes = [
            bloco.get("text", "") if isinstance(bloco, dict) else str(bloco) for bloco in conteudo
        ]
        return "\n".join(parte for parte in partes if parte)
    return str(conteudo)


def montar_mensagens_anthropic(
    mensagens: Sequence[BaseMessage],
) -> tuple[str, list[dict[str, Any]]]:
    """Converte mensagens para o formato Anthropic, preservando o par chamada/resultado."""
    instrucoes: list[str] = []
    conversa: list[dict[str, Any]] = []
    for mensagem in mensagens:
        if mensagem.type == "system":
            instrucoes.append(converter_conteudo_em_texto(mensagem.content))
            continue
        if mensagem.type == "tool":
            papel = "user"
            blocos: list[dict[str, Any]] = [
                {
                    "type": "tool_result",
                    "tool_use_id": mensagem.tool_call_id,
                    "content": converter_conteudo_em_texto(mensagem.content),
                }
            ]
        else:
            papel = "assistant" if mensagem.type == "ai" else "user"
            texto = converter_conteudo_em_texto(mensagem.content)
            blocos = [{"type": "text", "text": texto}] if texto else []
            for chamada in getattr(mensagem, "tool_calls", []) or []:
                blocos.append(
                    {
                        "type": "tool_use",
                        "id": chamada["id"],
                        "name": chamada["name"],
                        "input": chamada["args"],
                    }
                )
        if conversa and conversa[-1]["role"] == papel:
            conversa[-1]["content"].extend(blocos)
        else:
            conversa.append({"role": papel, "content": blocos})
    return "\n".join(instrucoes), conversa


def montar_mensagens_openai(mensagens: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Converte mensagens para o formato OpenAI, preservando o par chamada/resultado."""
    convertidas: list[dict[str, Any]] = []
    for mensagem in mensagens:
        texto = converter_conteudo_em_texto(mensagem.content)
        if mensagem.type == "system":
            convertidas.append({"role": "system", "content": texto})
        elif mensagem.type == "tool":
            convertidas.append(
                {"role": "tool", "tool_call_id": mensagem.tool_call_id, "content": texto}
            )
        elif mensagem.type == "ai":
            item: dict[str, Any] = {"role": "assistant", "content": texto or None}
            chamadas = getattr(mensagem, "tool_calls", []) or []
            if chamadas:
                item["tool_calls"] = [
                    {
                        "id": chamada["id"],
                        "type": "function",
                        "function": {
                            "name": chamada["name"],
                            "arguments": json.dumps(chamada["args"], ensure_ascii=False),
                        },
                    }
                    for chamada in chamadas
                ]
            convertidas.append(item)
        else:
            convertidas.append({"role": "user", "content": texto})
    return convertidas


def montar_ferramentas_anthropic(ferramentas: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converte esquemas de ferramentas (formato OpenAI) para o formato Anthropic."""
    resultado = []
    for ferramenta in ferramentas:
        funcao = ferramenta["function"] if ferramenta.get("type") == "function" else ferramenta
        resultado.append(
            {
                "name": funcao["name"],
                "description": funcao.get("description", ""),
                "input_schema": funcao.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return resultado


def traduzir_escolha_de_ferramenta_anthropic(escolha: Any) -> dict[str, Any]:
    """Converte `tool_choice` do LangChain para o formato Anthropic."""
    if escolha in ("auto", None):
        return {"type": "auto"}
    if escolha in ("any", "required"):
        return {"type": "any"}
    if isinstance(escolha, str):
        return {"type": "tool", "name": escolha}
    return escolha


class AdaptadorChatOpenCodeGo(BaseChatModel):
    """Modelo de chat que fala diretamente com o OpenCode Go via `httpx`."""

    model_config = ConfigDict(arbitrary_types_allowed=True, protected_namespaces=())

    nome_do_modelo: str = "minimax-m3"
    endereco_base: str = "https://opencode.ai/inference/go/anthropic/v1"
    protocolo: ProtocoloDoProvedor = "anthropic"
    chave_de_api: SecretStr
    temperatura: float = 0.1
    limite_de_tokens_de_saida: int = 2048
    tempo_limite_em_segundos: float = 60.0
    identificador_da_sessao: str = Field(default_factory=lambda: uuid.uuid4().hex)
    cliente_http: httpx.Client | None = Field(default=None, exclude=True, repr=False)

    @property
    def _llm_type(self) -> str:
        return f"opencode-go-{self.protocolo}"

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any):
        """Associa ferramentas ao modelo no formato neutro; a traducao ocorre na chamada."""
        esquemas = [convert_to_openai_tool(ferramenta) for ferramenta in tools]
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=esquemas, **kwargs)

    def _montar_cabecalhos(self) -> dict[str, str]:
        chave = self.chave_de_api.get_secret_value()
        cabecalhos = {
            "content-type": "application/json",
            "user-agent": AGENTE_DE_USUARIO,
            "x-opencode-session": self.identificador_da_sessao,
        }
        if self.protocolo == "anthropic":
            cabecalhos["x-api-key"] = chave
            cabecalhos["anthropic-version"] = VERSAO_DA_API_ANTHROPIC
        else:
            cabecalhos["authorization"] = f"Bearer {chave}"
        return cabecalhos

    def _montar_endereco(self) -> str:
        caminho = "/messages" if self.protocolo == "anthropic" else "/chat/completions"
        return self.endereco_base.rstrip("/") + caminho

    def _montar_corpo(
        self, mensagens: Sequence[BaseMessage], parar: list[str] | None, **opcoes: Any
    ) -> dict[str, Any]:
        ferramentas = opcoes.get("tools")
        escolha = opcoes.get("tool_choice")
        if self.protocolo == "anthropic":
            instrucoes, conversa = montar_mensagens_anthropic(mensagens)
            corpo: dict[str, Any] = {
                "model": self.nome_do_modelo,
                "max_tokens": self.limite_de_tokens_de_saida,
                "temperature": self.temperatura,
                "messages": conversa,
            }
            if instrucoes:
                corpo["system"] = instrucoes
            if parar:
                corpo["stop_sequences"] = parar
            if ferramentas:
                corpo["tools"] = montar_ferramentas_anthropic(ferramentas)
                if escolha is not None:
                    corpo["tool_choice"] = traduzir_escolha_de_ferramenta_anthropic(escolha)
            return corpo

        corpo = {
            "model": self.nome_do_modelo,
            "max_tokens": self.limite_de_tokens_de_saida,
            "temperature": self.temperatura,
            "messages": montar_mensagens_openai(mensagens),
        }
        if parar:
            corpo["stop"] = parar
        if ferramentas:
            corpo["tools"] = list(ferramentas)
            if escolha is not None:
                corpo["tool_choice"] = (
                    escolha
                    if escolha in ("auto", "required", "none")
                    else {"type": "function", "function": {"name": escolha}}
                    if isinstance(escolha, str)
                    else escolha
                )
        return corpo

    def _enviar_requisicao(self, corpo: dict[str, Any]) -> dict[str, Any]:
        cliente = self.cliente_http or httpx.Client(timeout=self.tempo_limite_em_segundos)
        try:
            resposta = cliente.post(
                self._montar_endereco(), json=corpo, headers=self._montar_cabecalhos()
            )
        except httpx.HTTPError as erro:
            raise ErroDoProvedorDeModelo(
                f"OpenCode Go: falha de transporte ({type(erro).__name__})."
            ) from None
        finally:
            if self.cliente_http is None:
                cliente.close()
        if resposta.status_code != 200:
            raise ErroDoProvedorDeModelo(f"OpenCode Go: HTTP {resposta.status_code}.")
        try:
            dados = resposta.json()
        except ValueError:
            raise ErroDoProvedorDeModelo("OpenCode Go: resposta nao e JSON valido.") from None
        if not isinstance(dados, dict):
            raise ErroDoProvedorDeModelo("OpenCode Go: resposta JSON deve ser um objeto.")
        return dados

    def _interpretar_resposta_anthropic(self, dados: dict[str, Any]) -> AIMessage:
        if dados.get("stop_reason") == "max_tokens":
            raise ErroDoProvedorDeModelo("OpenCode Go: resposta truncada pelo limite de saida.")
        blocos = dados.get("content")
        if not isinstance(blocos, list) or any(not isinstance(bloco, dict) for bloco in blocos):
            raise ErroDoProvedorDeModelo("OpenCode Go: blocos de resposta invalidos.")
        texto = "\n".join(b["text"] for b in blocos if b.get("type") == "text")
        chamadas = [
            {"id": b["id"], "name": b["name"], "args": b["input"], "type": "tool_call"}
            for b in blocos
            if b.get("type") == "tool_use"
        ]
        if not texto.strip() and not chamadas:
            raise ErroDoProvedorDeModelo("OpenCode Go: resposta sem texto ou chamada de ferramenta.")
        uso = dados.get("usage", {})
        entrada, saida = int(uso.get("input_tokens", 0)), int(uso.get("output_tokens", 0))
        return AIMessage(
            content=texto,
            tool_calls=chamadas,
            usage_metadata=UsageMetadata(
                input_tokens=entrada, output_tokens=saida, total_tokens=entrada + saida
            ),
            response_metadata={
                "modelo": dados.get("model"),
                "motivo_de_parada": dados.get("stop_reason"),
            },
        )

    def _interpretar_resposta_openai(self, dados: dict[str, Any]) -> AIMessage:
        try:
            escolha = dados["choices"][0]
            mensagem = escolha["message"]
        except (KeyError, IndexError, TypeError):
            raise ErroDoProvedorDeModelo("OpenCode Go: resposta sem escolhas validas.") from None
        if escolha.get("finish_reason") == "length":
            raise ErroDoProvedorDeModelo("OpenCode Go: resposta truncada pelo limite de saida.")
        chamadas = []
        for chamada in mensagem.get("tool_calls") or []:
            try:
                argumentos = json.loads(chamada["function"]["arguments"] or "{}")
            except (KeyError, ValueError):
                raise ErroDoProvedorDeModelo(
                    "OpenCode Go: argumentos de ferramenta invalidos."
                ) from None
            chamadas.append(
                {
                    "id": chamada["id"],
                    "name": chamada["function"]["name"],
                    "args": argumentos,
                    "type": "tool_call",
                }
            )
        uso = dados.get("usage", {})
        entrada, saida = int(uso.get("prompt_tokens", 0)), int(uso.get("completion_tokens", 0))
        return AIMessage(
            content=mensagem.get("content") or "",
            tool_calls=chamadas,
            usage_metadata=UsageMetadata(
                input_tokens=entrada, output_tokens=saida, total_tokens=entrada + saida
            ),
            response_metadata={
                "modelo": dados.get("model"),
                "motivo_de_parada": escolha.get("finish_reason"),
            },
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        corpo = self._montar_corpo(messages, stop, **kwargs)
        dados = self._enviar_requisicao(corpo)
        try:
            if self.protocolo == "anthropic":
                mensagem = self._interpretar_resposta_anthropic(dados)
            else:
                mensagem = self._interpretar_resposta_openai(dados)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            raise ErroDoProvedorDeModelo("OpenCode Go: estrutura de resposta invalida.") from None
        return ChatResult(generations=[ChatGeneration(message=mensagem)])
