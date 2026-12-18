"""Fixa o escopo das consultas documentais na rodada do agente."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import re
from threading import Lock
from typing import Any
from uuid import uuid4

from langchain.agents.middleware import ModelRequest, ModelResponse, ToolCallRequest, wrap_model_call, wrap_tool_call
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from fonte.configuracao.contratos_de_dominio import DiagnosticoDaConsulta, ResultadoDeConsultaDeFonte
from fonte.ferramentas.ferramenta_api_externa import traduzir_medicamento_para_openfda
from fonte.ferramentas.ferramenta_busca_vetorial import _base_monocomponente, _normalizar_nome_exato

_FAISS = "buscar_trechos_de_bulas"
_SQL = "consultar_dados_estruturados_de_medicamentos"
_OPENFDA = "consultar_bula_openfda"
_REGRAS = {"consultar_protocolo_clinico_interno", "verificar_contraindicacao_basica"}


@dataclass
class ConsultasDocumentaisDoTurno:
    consulta_faiss: str = ""
    resultado_faiss_preparado: ResultadoDeConsultaDeFonte | None = None
    consulta_sqlite: str = ""
    pares: tuple[tuple[str, str], ...] = ()
    par_do_perfil: bool = False
    consultas: set[tuple[str, ...]] = field(default_factory=set)
    trava: Any = field(default_factory=Lock)
    rodada_inicial: bool = True
    fallback_pendente: bool = False
    ids_da_busca_inicial: set[str] = field(default_factory=set)


consulta_documental_ativa: ContextVar[ConsultasDocumentaisDoTurno | None] = ContextVar(
    "consulta_documental_ativa", default=None,
)


def solicitou_catalogo_sqlite(consulta: str) -> bool:
    """Identifica um pedido de consulta à fonte estruturada."""
    normalizada = _normalizar_nome_exato(consulta)
    if re.search(r"\b(?:openfda|faiss|protocolo clinico interno)\b", normalizada) or re.search(
        r"\b(?:consultar_bula_openfda|buscar_trechos_de_bulas|consultar_protocolo_clinico_interno)\b",
        consulta, re.I,
    ):
        return False
    return bool(re.search(
        r"\b(?:(?:no|do|pelo|em) (?:banco(?: de dados)?(?: sqlite)?|sqlite)|"
        r"(?:na|da|pela) tabela do banco)\b",
        normalizada,
    ) or re.search(r"\bconsultar_dados_estruturados_de_medicamentos\b", consulta, re.I))


def solicitou_bula_faiss_natural(consulta: str) -> bool:
    """Identifica menções a bula sem pedido explícito de outra fonte."""
    normalizada = _normalizar_nome_exato(consulta)
    if solicitou_catalogo_sqlite(consulta) or re.search(
        r"\b(?:openfda|protocolo clinico interno)\b", normalizada,
    ):
        return False
    return bool(re.search(r"\bbulas?\b", normalizada))


def _argumentos_para_par(ferramenta: str, a: str, b: str) -> dict[str, str]:
    a_base, b_base = _base_monocomponente(a) or a, _base_monocomponente(b) or b
    if ferramenta == _FAISS:
        return {"consulta": f"O que diz a bula sobre interação de {a} com {b}?"}
    if ferramenta == _SQL:
        return {"pergunta": "Consulte a interação registrada.", "medicamento": a_base, "outro_medicamento": b_base}
    if ferramenta == _OPENFDA:
        return {"nome_do_medicamento": a, "outro_medicamento": b}
    return {"medicamento_origem": a_base, "medicamento_destino": b_base}


def _escolher_par(
    pares: tuple[tuple[str, str], ...], args: dict[str, Any], nome: str
) -> tuple[str, str] | None:
    declarado = _normalizar_nome_exato(str(args.get("nome_do_medicamento", "")))
    texto = _normalizar_nome_exato(" ".join(valor for valor in args.values() if isinstance(valor, str)))
    for a, b in pares:
        termos_a = {a, _base_monocomponente(a) or a, traduzir_medicamento_para_openfda(a)}
        termos_b = {b, _base_monocomponente(b) or b, traduzir_medicamento_para_openfda(b)}
        if nome == _OPENFDA and len(pares) == 1:
            if declarado in termos_a:
                return a, b
            if declarado in termos_b:
                return b, a
        if all(any(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", texto) for t in termos)
               for termos in (termos_a, termos_b)):
            return (b, a) if nome == _OPENFDA and declarado in termos_b else (a, b)
    return pares[0] if len(pares) == 1 and nome != _OPENFDA else None


@wrap_model_call
def programar_consultas_documentais(request: ModelRequest, handler: Any) -> ModelResponse:
    rodada = consulta_documental_ativa.get()
    if rodada is None:
        return handler(request)
    ferramentas = {tool.name for tool in request.tools if hasattr(tool, "name")}
    chamadas: list[tuple[str, dict[str, str]]] = []
    if rodada.rodada_inicial:
        rodada.rodada_inicial = False
        if rodada.consulta_sqlite and _SQL in ferramentas:
            chamadas = [(_SQL, {"pergunta": rodada.consulta_sqlite})]
        elif rodada.consulta_faiss and _FAISS in ferramentas:
            chamadas = [(_FAISS, {"consulta": rodada.consulta_faiss})]
        elif rodada.par_do_perfil and len(rodada.pares) == 1:
            a, b = rodada.pares[0]
            chamadas = [(nome, _argumentos_para_par(nome, a, b)) for nome in (_FAISS, _SQL) if nome in ferramentas]
            rodada.fallback_pendente = bool(chamadas)
    elif rodada.fallback_pendente:
        rodada.fallback_pendente = False
        for mensagem in request.messages:
            if isinstance(mensagem, ToolMessage) and mensagem.tool_call_id in rodada.ids_da_busca_inicial:
                try:
                    tem_evidencia = bool(json.loads(mensagem.content).get("evidencias"))
                except (ValueError, TypeError, AttributeError):
                    continue
                if tem_evidencia:
                    return handler(request)
        if _OPENFDA in ferramentas:
            a, b = rodada.pares[0]
            chamadas = [(_OPENFDA, _argumentos_para_par(_OPENFDA, x, y)) for x, y in ((a, b), (b, a))]
    if not chamadas:
        if rodada.consulta_sqlite or rodada.consulta_faiss:
            instrucoes = (
                "Responda com uma afirmação independente por frase. Repita o sujeito ao separar "
                "efeitos diferentes e mantenha as condições, ressalvas e negações em cada frase."
            )
            if rodada.consulta_sqlite:
                instrucoes += " Use exclusivamente os campos retornados pelo catálogo SQLite."
            else:
                instrucoes += (
                    " Fundamente cada afirmação em um trecho do FAISS. Para uma consulta ampla, "
                    "escolha uma frase autônoma de um dos trechos e preserve o seu contexto. "
                    "Evite juntar listas de medicamentos ou extrapolar doses."
                )
            mensagem_sistema = request.system_message or SystemMessage(content="")
            request = request.override(
                system_message=mensagem_sistema.model_copy(
                    update={"content": [*mensagem_sistema.content_blocks, {"type": "text", "text": instrucoes}]},
                ),
                **({"tools": [tool for tool in request.tools if getattr(tool, "name", None) == _SQL]}
                   if rodada.consulta_sqlite else {}),
            )
        return handler(request)
    tool_calls = [{"name": nome, "args": args, "id": uuid4().hex} for nome, args in chamadas]
    if rodada.fallback_pendente:
        rodada.ids_da_busca_inicial = {chamada["id"] for chamada in tool_calls}
    return ModelResponse(result=[AIMessage(content="", tool_calls=tool_calls)])


def _chamada_sem_execucao(request: ToolCallRequest, codigo: DiagnosticoDaConsulta, texto: str) -> ToolMessage:
    return ToolMessage(
        content=texto, name=request.tool_call["name"], tool_call_id=request.tool_call["id"],
        artifact={"codigo_de_diagnostico": codigo.value},
    )


@wrap_tool_call
def limitar_consultas_documentais(request: ToolCallRequest, handler: Any) -> ToolMessage:
    rodada = consulta_documental_ativa.get()
    chamada = request.tool_call
    nome = chamada["name"]
    if rodada is None or nome not in {_FAISS, _SQL, _OPENFDA} | _REGRAS or request.tool is None:
        return handler(request)

    if rodada.consulta_sqlite:
        if nome != _SQL:
            return _chamada_sem_execucao(
                request, DiagnosticoDaConsulta.FORA_DO_ESCOPO, "O turno solicitou exclusivamente a fonte SQLite.",
            )
        args = {"pergunta": rodada.consulta_sqlite}
        if len(rodada.pares) == 1:
            args.update(_argumentos_para_par(_SQL, *rodada.pares[0]))
            args["pergunta"] = rodada.consulta_sqlite
        chave = (nome, rodada.consulta_sqlite)
    elif nome == _FAISS and rodada.consulta_faiss:
        args = {**chamada["args"], "consulta": rodada.consulta_faiss}
        chave = (nome, rodada.consulta_faiss)
    elif rodada.pares:
        par = _escolher_par(rodada.pares, chamada["args"], nome)
        if par is None:
            return _chamada_sem_execucao(request, DiagnosticoDaConsulta.FORA_DO_ESCOPO,
                                        "A consulta não identifica um par do escopo do turno.")
        a, b = par
        args = _argumentos_para_par(nome, a, b)
        chave = (nome, a, b) if nome == _OPENFDA else (nome, *sorted(par))
    else:
        return handler(request)

    with rodada.trava:
        if chave in rodada.consultas:
            return _chamada_sem_execucao(request, DiagnosticoDaConsulta.CONSULTA_REUTILIZADA,
                                        "Consulta já solicitada neste turno. Use o resultado da primeira chamada.")
        if len(rodada.consultas) >= min(5 * max(1, len(rodada.pares)), 15):
            return _chamada_sem_execucao(request, DiagnosticoDaConsulta.LIMITE_DE_CONSULTAS,
                                        "Limite de consultas documentais deste turno atingido.")
        rodada.consultas.add(chave)
    if nome == _FAISS and rodada.resultado_faiss_preparado is not None:
        quantidade = args.get("quantidade_de_resultados", 4)
        if type(quantidade) is int and 0 < quantidade <= 4:
            resultado = rodada.resultado_faiss_preparado
            return ToolMessage(
                content=resultado.model_copy(update={"evidencias": resultado.evidencias[:quantidade]}).model_dump_json(),
                name=nome, tool_call_id=chamada["id"],
                artifact={"escopo_documental": "par", "busca_documental_preparada": True},
            )
    resposta = handler(request.override(tool_call={**chamada, "args": args}))
    if isinstance(resposta, ToolMessage):
        artefato = resposta.artifact if isinstance(resposta.artifact, dict) else {}
        return resposta.model_copy(update={
            "artifact": {**artefato, "escopo_documental": "par" if rodada.pares else "medicamento"},
        })
    return resposta
