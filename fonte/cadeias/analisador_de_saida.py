"""Analisadores de saida estruturada em JSON com recuperacao limitada de erros."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import ValidationError

from fonte.configuracao.contratos_de_dominio import AnaliseDeInteracaoEstruturada


class ErroDeAnaliseIndisponivel(OutputParserException):
    """Indica que a saida permaneceu invalida mesmo apos tentativa limitada de recuperacao."""


def criar_analisador_de_analise_estruturada() -> PydanticOutputParser[AnaliseDeInteracaoEstruturada]:
    """Cria o `PydanticOutputParser` vinculado ao contrato `AnaliseDeInteracaoEstruturada`."""
    return PydanticOutputParser(pydantic_object=AnaliseDeInteracaoEstruturada)


def extrair_bloco_json_de_texto(texto_bruto: str) -> str:
    """Remove cercas Markdown e texto externo ao primeiro objeto JSON delimitado."""
    texto_limpo = texto_bruto.strip()
    correspondencia_bloco = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        texto_limpo,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if correspondencia_bloco:
        return correspondencia_bloco.group(1).strip()

    inicio = texto_limpo.find("{")
    fim = texto_limpo.rfind("}")
    if inicio != -1 and fim > inicio:
        return texto_limpo[inicio : fim + 1].strip()
    return texto_limpo


def analisar_texto_para_interacao_estruturada(
    texto_bruto: str,
) -> AnaliseDeInteracaoEstruturada:
    """Converte texto JSON em `AnaliseDeInteracaoEstruturada`, propagando falha de formato."""
    analisador = criar_analisador_de_analise_estruturada()
    return analisador.parse(texto_bruto)


class AnalisadorDeSaidaComRecuperacao:
    """Encapsula `PydanticOutputParser` com uma tentativa controlada de recuperacao."""

    def __init__(self, modelo_de_correcao: BaseChatModel | None = None) -> None:
        self._analisador = criar_analisador_de_analise_estruturada()
        self._modelo_de_correcao = modelo_de_correcao

    def obter_instrucoes_de_formato(self) -> str:
        """Retorna as instrucoes de esquema Pydantic para compor prompts."""
        return self._analisador.get_format_instructions()

    def _tentar_recuperar_localmente(
        self, texto_bruto: str
    ) -> AnaliseDeInteracaoEstruturada | None:
        trecho_json = extrair_bloco_json_de_texto(texto_bruto)
        try:
            dados = json.loads(trecho_json)
            return AnaliseDeInteracaoEstruturada.model_validate(dados)
        except (json.JSONDecodeError, ValidationError, TypeError):
            return None

    def _tentar_recuperar_com_modelo(
        self, texto_bruto: str, erro_original: Exception
    ) -> AnaliseDeInteracaoEstruturada | None:
        if self._modelo_de_correcao is None:
            return None
        mensagens = [
            SystemMessage(
                content=(
                    "Corrija a saida abaixo para JSON valido conforme o esquema. "
                    "Responda apenas com JSON.\n"
                    f"{self._analisador.get_format_instructions()}"
                )
            ),
            HumanMessage(
                content=(
                    f"Erro de validacao: {type(erro_original).__name__}\n"
                    f"Saida original:\n{texto_bruto}"
                )
            ),
        ]
        try:
            resposta = self._modelo_de_correcao.invoke(mensagens)
        except Exception:
            raise ErroDeAnaliseIndisponivel(
                "Analise estruturada indisponivel: a chamada de recuperacao falhou."
            ) from None
        conteudo = resposta.content if isinstance(resposta.content, str) else str(resposta.content)
        return self._tentar_recuperar_localmente(conteudo)

    def analisar(self, entrada: Any) -> AnaliseDeInteracaoEstruturada:
        """Analisa a saida do modelo, aplicando no maximo uma tentativa de recuperacao."""
        texto_bruto = entrada.content if hasattr(entrada, "content") else str(entrada)
        try:
            return self._analisador.parse(texto_bruto)
        except (OutputParserException, ValidationError) as erro_inicial:
            recuperado_local = self._tentar_recuperar_localmente(texto_bruto)
            if recuperado_local is not None:
                return recuperado_local

            recuperado_por_modelo = self._tentar_recuperar_com_modelo(texto_bruto, erro_inicial)
            if recuperado_por_modelo is not None:
                return recuperado_por_modelo

            raise ErroDeAnaliseIndisponivel(
                "Analise estruturada indisponivel apos tentativa limitada de recuperacao."
            ) from erro_inicial
