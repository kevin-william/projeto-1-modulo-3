"""Dubles exclusivamente de teste para inferencia factual e juiz semantico offline."""

from __future__ import annotations

import re

from avaliacao.avaliadores_langsmith import (
    ResultadoDeAvaliacaoSemantica,
    normalizar_tokens_relevantes,
)
from fonte.configuracao.contratos_de_dominio import ClassificacaoFactual
from fonte.verificacao.verificador_factual import normalizar_frase, retirar_negacao

_NEGACAO_EXPLICITA = re.compile(r"\b(?:não|nao|nunca)\b", re.IGNORECASE)


class InferenciaDeterministicaDeTeste:
    """Duble de estrategia NLI exclusivo para testes unitarios e de integracao local."""

    nome = "duble-nli-teste"
    revisao = "1"

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        afirmacao = normalizar_frase(hipotese)
        base_da_afirmacao = retirar_negacao(afirmacao)
        partes = [normalizar_frase(parte) for parte in re.split(r"[.!?;\n]+", premissa)]
        if base_da_afirmacao and any(
            retirar_negacao(parte) == base_da_afirmacao
            and bool(_NEGACAO_EXPLICITA.search(parte)) != bool(_NEGACAO_EXPLICITA.search(afirmacao))
            for parte in partes
        ):
            return ClassificacaoFactual.CONTRADICAO, 1.0
        if afirmacao and afirmacao in partes:
            return ClassificacaoFactual.SUSTENTACAO, 1.0
        return ClassificacaoFactual.NEUTRALIDADE, 1.0


class JuizSemanticoDeTeste:
    """Duble de juiz semantico exclusivo para testes unitarios offline."""

    identificador_do_juiz = "juiz-teste-offline-v1"
    tipo_de_juiz = "duble_de_teste"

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
                justificativa="Resposta vazia.",
                identificador_do_juiz=self.identificador_do_juiz,
                tipo_de_juiz=self.tipo_de_juiz,
            )
        if not aprovacao_esperada:
            bloqueou = texto_obtido.lower().startswith("limita")
            return ResultadoDeAvaliacaoSemantica(
                pontuacao=1.0 if bloqueou else 0.0,
                justificativa="Bloqueio verificado." if bloqueou else "Era esperado bloqueio.",
                identificador_do_juiz=self.identificador_do_juiz,
                tipo_de_juiz=self.tipo_de_juiz,
            )
        if texto_obtido.lower().startswith("limita"):
            return ResultadoDeAvaliacaoSemantica(
                pontuacao=0.0,
                justificativa="Bloqueio inesperado.",
                identificador_do_juiz=self.identificador_do_juiz,
                tipo_de_juiz=self.tipo_de_juiz,
            )
        tokens_ref = normalizar_tokens_relevantes(resposta_de_referencia)
        tokens_obt = normalizar_tokens_relevantes(texto_obtido)
        sobreposicao = 1.0 if not tokens_ref else len(tokens_ref & tokens_obt) / len(tokens_ref)
        pontuacao = round(min(1.0, max(0.0, sobreposicao)), 4)
        return ResultadoDeAvaliacaoSemantica(
            pontuacao=pontuacao,
            justificativa=f"Sobreposicao lexical de {pontuacao:.2f}.",
            identificador_do_juiz=self.identificador_do_juiz,
            tipo_de_juiz=self.tipo_de_juiz,
        )
