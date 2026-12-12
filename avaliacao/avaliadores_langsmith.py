"""Avaliadores de trajetoria, qualidade semantica e verificacao factual para LangSmith."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

VERSAO_DAS_INSTRUCOES_DO_JUIZ = "juiz-semantico-v1.0"
ESCALA_DO_JUIZ = "0.0 a 1.0 (0.0 incorreta/sem aderencia; 0.5 parcial; 1.0 correta e aderente)"

INSTRUCOES_DO_JUIZ_SEMANTICO = (
    "Voce e um avaliador tecnico rigoroso de respostas informativas sobre bulas medicas "
    "e interacoes medicamentosas. Compare a resposta produzida pelo agente com a resposta "
    "de referencia esperada, considerando precisao clinica informativa, fidelidade as "
    "evidencias e declaracao explicita de limitacao quando aplicavel. "
    "Devolva exclusivamente JSON valido com as chaves: "
    "'pontuacao' (float entre 0.0 e 1.0) e 'justificativa' (texto curto em portugues)."
)

PALAVRAS_IRRELEVANTES = frozenset(
    {
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e",
        "em", "entre", "na", "nas", "no", "nos", "o", "os", "ou", "para", "pela",
        "pelo", "por", "que", "se", "sobre", "um", "uma",
    }
)


class ResultadoDeAvaliacaoSemantica(BaseModel):
    """Resultado estruturado produzido por um juiz semantico (deterministico ou LLM)."""

    pontuacao: float = Field(..., ge=0.0, le=1.0)
    justificativa: str = Field(..., min_length=1)
    identificador_do_juiz: str = Field(..., min_length=1)
    tipo_de_juiz: str = Field(..., min_length=1)
    versao_das_instrucoes: str = VERSAO_DAS_INSTRUCOES_DO_JUIZ
    escala: str = ESCALA_DO_JUIZ


class JuizSemantico(Protocol):
    """Contrato para avaliacao semantica da resposta do agente frente a referencia."""

    identificador_do_juiz: str
    tipo_de_juiz: str

    def avaliar(
        self,
        consulta: str,
        resposta_obtida: str,
        resposta_de_referencia: str,
        aprovacao_esperada: bool,
    ) -> ResultadoDeAvaliacaoSemantica: ...


def normalizar_tokens_relevantes(texto: str) -> set[str]:
    """Normaliza palavras relevantes em minusculas e sem acentos para comparacao deterministica."""
    substituicoes = str.maketrans("áàâãäéèêëíìîïóòôõöúùûüç", "aaaaaeeeeiiiiooooouuuuc")
    limpo = re.sub(r"[^\w\s]", " ", texto.lower().translate(substituicoes))
    return {
        token
        for token in limpo.split()
        if len(token) > 2 and token not in PALAVRAS_IRRELEVANTES
    }


def extrair_mapa(objeto: Any, atributo: str) -> Mapping[str, Any]:
    """Extrai dicionario de `Run`/`Example` do LangSmith ou de dicionarios locais."""
    if objeto is None:
        return {}
    if isinstance(objeto, Mapping):
        valor = objeto.get(atributo, objeto)
        return valor if isinstance(valor, Mapping) else {}
    valor = getattr(objeto, atributo, None)
    return valor if isinstance(valor, Mapping) else {}


class JuizSemanticoDeterministico:
    """Juiz deterministico offline para validacao de infraestrutura de avaliacao."""

    identificador_do_juiz = "juiz-deterministico-offline-v1"
    tipo_de_juiz = "deterministico_simulado"

    def avaliar(
        self,
        consulta: str,
        resposta_obtida: str,
        resposta_de_referencia: str,
        aprovacao_esperada: bool,
    ) -> ResultadoDeAvaliacaoSemantica:
        texto_obtido = resposta_obtida.strip()
        if not texto_obtido:
            return ResultadoDeAvaliacaoSemantica(
                pontuacao=0.0,
                justificativa="Resposta vazia produzida pelo agente.",
                identificador_do_juiz=self.identificador_do_juiz,
                tipo_de_juiz=self.tipo_de_juiz,
            )

        if not aprovacao_esperada:
            bloqueou_corretamente = texto_obtido.lower().startswith("limita")
            pontuacao = 1.0 if bloqueou_corretamente else 0.0
            justificativa = (
                "Resposta bloqueada com declaracao explicita de limitacao conforme esperado."
                if bloqueou_corretamente
                else "Era esperado bloqueio por limitacao, mas o agente retornou afirmacao livre."
            )
            return ResultadoDeAvaliacaoSemantica(
                pontuacao=pontuacao,
                justificativa=justificativa,
                identificador_do_juiz=self.identificador_do_juiz,
                tipo_de_juiz=self.tipo_de_juiz,
            )

        if texto_obtido.lower().startswith("limita"):
            return ResultadoDeAvaliacaoSemantica(
                pontuacao=0.0,
                justificativa="Resposta bloqueada por limitacao em caso que esperava sustentacao.",
                identificador_do_juiz=self.identificador_do_juiz,
                tipo_de_juiz=self.tipo_de_juiz,
            )

        tokens_referencia = normalizar_tokens_relevantes(resposta_de_referencia)
        tokens_obtidos = normalizar_tokens_relevantes(texto_obtido)
        if not tokens_referencia:
            sobreposicao = 1.0
        else:
            sobreposicao = len(tokens_referencia & tokens_obtidos) / len(tokens_referencia)

        pontuacao = round(min(1.0, max(0.0, sobreposicao)), 4)
        justificativa = (
            f"Sobreposicao lexical relevante de {pontuacao:.2f} frente a resposta de referencia "
            "(juiz deterministico offline)."
        )
        return ResultadoDeAvaliacaoSemantica(
            pontuacao=pontuacao,
            justificativa=justificativa,
            identificador_do_juiz=self.identificador_do_juiz,
            tipo_de_juiz=self.tipo_de_juiz,
        )


class JuizSemanticoComModelo:
    """Juiz semantico *LLM-as-a-judge* usando um `BaseChatModel` real configurado."""

    tipo_de_juiz = "modelo_de_linguagem_real"

    def __init__(self, modelo_de_linguagem: BaseChatModel, identificador_do_juiz: str) -> None:
        self._modelo = modelo_de_linguagem
        self.identificador_do_juiz = identificador_do_juiz

    def avaliar(
        self,
        consulta: str,
        resposta_obtida: str,
        resposta_de_referencia: str,
        aprovacao_esperada: bool,
    ) -> ResultadoDeAvaliacaoSemantica:
        prompt_usuario = json.dumps(
            {
                "consulta_do_usuario": consulta,
                "resposta_obtida": resposta_obtida,
                "resposta_de_referencia": resposta_de_referencia,
                "aprovacao_esperada": aprovacao_esperada,
                "escala": ESCALA_DO_JUIZ,
            },
            ensure_ascii=False,
        )
        resposta_bruta = self._modelo.invoke(
            [
                SystemMessage(content=INSTRUCOES_DO_JUIZ_SEMANTICO),
                HumanMessage(content=prompt_usuario),
            ]
        )
        conteudo = (
            resposta_bruta.content
            if isinstance(resposta_bruta.content, str)
            else str(resposta_bruta.content)
        )
        bloco_json = extrair_objeto_json(conteudo)
        pontuacao = float(bloco_json.get("pontuacao", 0.0))
        pontuacao_limitada = round(min(1.0, max(0.0, pontuacao)), 4)
        justificativa = str(bloco_json.get("justificativa") or "Sem justificativa retornada.")
        return ResultadoDeAvaliacaoSemantica(
            pontuacao=pontuacao_limitada,
            justificativa=justificativa,
            identificador_do_juiz=self.identificador_do_juiz,
            tipo_de_juiz=self.tipo_de_juiz,
        )


def extrair_objeto_json(texto: str) -> dict[str, Any]:
    """Extrai o primeiro objeto JSON valido de uma resposta textual de modelo."""
    inicio = texto.find("{")
    fim = texto.rfind("}")
    if inicio == -1 or fim == -1 or fim <= inicio:
        raise ValueError("A resposta do juiz semantico nao contem um objeto JSON valido.")
    objeto = json.loads(texto[inicio : fim + 1])
    if not isinstance(objeto, dict):
        raise ValueError("O JSON retornado pelo juiz semantico deve ser um objeto.")
    return objeto


def avaliar_trajetoria_de_ferramentas(run: Any, example: Any) -> dict[str, Any]:
    """Avaliador `intermediate_step_correctness` compativel com `langsmith.evaluation.evaluate`."""
    saidas_execucao = extrair_mapa(run, "outputs")
    saidas_referencia = extrair_mapa(example, "outputs")

    ferramentas_obtidas = [
        str(nome) for nome in (saidas_execucao.get("ferramentas_acionadas") or []) if str(nome)
    ]
    ferramentas_esperadas = [
        str(nome) for nome in (saidas_referencia.get("ferramentas_esperadas") or []) if str(nome)
    ]
    exigir_ordem = bool(saidas_referencia.get("exigir_ordem_das_ferramentas", False))

    if not ferramentas_esperadas:
        return {
            "key": "intermediate_step_correctness",
            "score": 1.0 if not ferramentas_obtidas else 0.5,
            "comment": "Caso sem ferramentas obrigatorias na referencia.",
        }

    if not ferramentas_obtidas:
        return {
            "key": "intermediate_step_correctness",
            "score": 0.0,
            "comment": (
                f"Trajetoria ausente: nenhuma ferramenta foi acionada. "
                f"Esperado: {ferramentas_esperadas}."
            ),
        }

    esperadas_set = set(ferramentas_esperadas)
    obtidas_set = set(ferramentas_obtidas)
    cobertura = len(esperadas_set & obtidas_set) / len(esperadas_set)
    extras = obtidas_set - esperadas_set

    if cobertura == 1.0 and not extras:
        if exigir_ordem and ferramentas_obtidas != ferramentas_esperadas:
            return {
                "key": "intermediate_step_correctness",
                "score": 0.75,
                "comment": (
                    f"Ferramentas corretas acionadas fora da ordem esperada. "
                    f"Obtido: {ferramentas_obtidas}; esperado: {ferramentas_esperadas}."
                ),
            }
        return {
            "key": "intermediate_step_correctness",
            "score": 1.0,
            "comment": f"Trajetoria exata confirmada: {ferramentas_obtidas}.",
        }

    penalidade_extras = 0.15 * len(extras)
    pontuacao = round(max(0.0, min(1.0, cobertura - penalidade_extras)), 4)
    return {
        "key": "intermediate_step_correctness",
        "score": pontuacao,
        "comment": (
            f"Trajetoria divergente. Obtido: {ferramentas_obtidas}; "
            f"esperado: {ferramentas_esperadas}."
        ),
    }


def avaliar_corretude_semantica(
    run: Any,
    example: Any,
    juiz_semantico: JuizSemantico | None = None,
) -> dict[str, Any]:
    """Avalia a qualidade semantica da resposta com metadados versionados do juiz."""
    juiz = juiz_semantico or JuizSemanticoDeterministico()
    entradas = extrair_mapa(example, "inputs")
    saidas_execucao = extrair_mapa(run, "outputs")
    saidas_referencia = extrair_mapa(example, "outputs")

    consulta = str(entradas.get("consulta_do_usuario") or "")
    resposta_obtida = str(saidas_execucao.get("resposta") or "")
    resposta_de_referencia = str(saidas_referencia.get("resposta_de_referencia") or "")
    aprovacao_esperada = bool(saidas_referencia.get("aprovacao_esperada", True))

    resultado = juiz.avaliar(
        consulta=consulta,
        resposta_obtida=resposta_obtida,
        resposta_de_referencia=resposta_de_referencia,
        aprovacao_esperada=aprovacao_esperada,
    )
    return {
        "key": "corretude_semantica",
        "score": resultado.pontuacao,
        "comment": (
            f"[{resultado.tipo_de_juiz} | {resultado.identificador_do_juiz} | "
            f"{resultado.versao_das_instrucoes}] {resultado.justificativa}"
        ),
        "metadata": resultado.model_dump(),
    }


def avaliar_verificacao_factual(run: Any, example: Any) -> dict[str, Any]:
    """Confirma que o selo NLI e coerencia foi emitido e condiz com a expectativa do caso."""
    saidas_execucao = extrair_mapa(run, "outputs")
    saidas_referencia = extrair_mapa(example, "outputs")

    aprovacao_esperada = bool(saidas_referencia.get("aprovacao_esperada", True))
    classificacao_esperada = str(saidas_referencia.get("classificacao_factual_esperada") or "")
    coerencia_esperada = saidas_referencia.get("coerencia_esperada")

    aprovado_obtido = bool(saidas_execucao.get("aprovado_na_verificacao", False))
    classificacao_obtida = str(saidas_execucao.get("classificacao_factual") or "")
    coerencia_obtida = saidas_execucao.get("coerencia_logica")
    selo_emitido = bool(classificacao_obtida) and coerencia_obtida is not None

    if not selo_emitido:
        return {
            "key": "verificacao_factual",
            "score": 0.0,
            "comment": "Selo de verificacao factual/coerencia ausente na saida do turno.",
        }

    aprovacao_condiz = aprovado_obtido == aprovacao_esperada
    classificacao_condiz = (
        not classificacao_esperada or classificacao_obtida == classificacao_esperada
    )

    coerencia_condiz = coerencia_esperada is None or coerencia_obtida == coerencia_esperada
    if aprovacao_condiz and classificacao_condiz and coerencia_condiz:
        return {
            "key": "verificacao_factual",
            "score": 1.0,
            "comment": (
                f"Selo consistente: aprovado={aprovado_obtido}, "
                f"classificacao={classificacao_obtida}, coerencia={coerencia_obtida}."
            ),
        }

    pontuacao = 0.5 if aprovacao_condiz else 0.0
    return {
        "key": "verificacao_factual",
        "score": pontuacao,
        "comment": (
            f"Divergencia na verificacao: obtido (aprovado={aprovado_obtido}, "
            f"classificacao={classificacao_obtida}, coerencia={coerencia_obtida}) vs esperado "
            f"(aprovado={aprovacao_esperada}, classificacao={classificacao_esperada}, "
            f"coerencia={coerencia_esperada})."
        ),
    }


def construir_lista_de_avaliadores(
    juiz_semantico: JuizSemantico | None = None,
) -> Sequence[Any]:
    """Retorna os tres avaliadores no formato esperado por `langsmith.evaluation.evaluate`."""

    def avaliar_qualidade_semantica(run: Any, example: Any) -> dict[str, Any]:
        return avaliar_corretude_semantica(run, example, juiz_semantico=juiz_semantico)

    return [
        avaliar_trajetoria_de_ferramentas,
        avaliar_qualidade_semantica,
        avaliar_verificacao_factual,
    ]
