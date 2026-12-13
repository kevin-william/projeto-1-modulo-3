"""Verificacao por inferencia entre afirmacoes e evidencias rastreaveis."""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from fonte.configuracao.contratos_de_dominio import (
    AfirmacaoVerificada, ClassificacaoFactual, ComparacaoFactualComEvidencia, EvidenciaDocumental,
    ResultadoDeVerificacaoFactual,
)

NEGACAO_EXPLICITA = re.compile(r"\b(?:não|nao|nunca)\b", re.IGNORECASE)


def normalizar_frase(texto: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", texto.casefold()).split())


def retirar_negacao(texto: str) -> str:
    return " ".join(NEGACAO_EXPLICITA.sub(" ", texto).split())


class EstrategiaDeInferencia(Protocol):
    nome: str
    revisao: str

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]: ...


class InferenciaDeterministica:
    """Duble conservador para frases iguais ou com uma negacao explicita."""
    nome = "deterministico-simulado"
    revisao = "2"

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        afirmacao = normalizar_frase(hipotese)
        base_da_afirmacao = retirar_negacao(afirmacao)
        partes = [normalizar_frase(parte) for parte in re.split(r"[.!?;\n]+", premissa)]
        if base_da_afirmacao and any(
            retirar_negacao(parte) == base_da_afirmacao
            and bool(NEGACAO_EXPLICITA.search(parte)) != bool(NEGACAO_EXPLICITA.search(afirmacao))
            for parte in partes
        ):
            return ClassificacaoFactual.CONTRADICAO, 1.0
        if afirmacao and afirmacao in partes:
            return ClassificacaoFactual.SUSTENTACAO, 1.0
        return ClassificacaoFactual.NEUTRALIDADE, 1.0


class InferenciaPorModelo:
    """Carrega pesos fixados sob demanda e usa logits de NLI, sem fallback."""
    def __init__(self, nome: str, revisao: str) -> None:
        self.nome, self.revisao = nome, revisao
        self._modelo = None
        self._tokenizador = None

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if self._modelo is None:
            self._tokenizador = AutoTokenizer.from_pretrained(self.nome, revision=self.revisao)
            self._modelo = AutoModelForSequenceClassification.from_pretrained(self.nome, revision=self.revisao)
            self._modelo.eval()
        entrada = self._tokenizador(premissa, hipotese, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            probabilidades = torch.softmax(self._modelo(**entrada).logits[0], dim=-1)
        posicao = int(probabilidades.argmax().item())
        rotulo = str(self._modelo.config.id2label[posicao]).lower()
        mapa = {"entailment": ClassificacaoFactual.SUSTENTACAO, "contradiction": ClassificacaoFactual.CONTRADICAO, "neutral": ClassificacaoFactual.NEUTRALIDADE}
        if rotulo not in mapa:
            raise ValueError(f"Rotulo NLI desconhecido: {rotulo}")
        return mapa[rotulo], float(probabilidades[posicao])


class VerificadorFactualPorInferencia:
    def __init__(self, estrategia: EstrategiaDeInferencia, limiar: float = 0.75) -> None:
        if not 0 <= limiar <= 1:
            raise ValueError("Limiar fora do intervalo [0, 1].")
        self.estrategia, self.limiar = estrategia, limiar

    def verificar(self, resposta: str, evidencias: Sequence[EvidenciaDocumental]) -> ResultadoDeVerificacaoFactual:
        afirmacoes = [parte.strip(" \n-•") for parte in re.split(r"(?<=[.!?])\s+|\n+", resposta) if parte.strip(" \n-•")]
        if not afirmacoes or not evidencias:
            return ResultadoDeVerificacaoFactual(aprovado=False, classificacao_geral=ClassificacaoFactual.NEUTRALIDADE, motivo_de_limitacao="Nao ha afirmacoes ou evidencias verificaveis.")
        verificadas = []
        try:
            for afirmacao in afirmacoes:
                resultados = [(e, *self.estrategia.classificar(e.trecho_ou_dado, afirmacao)) for e in evidencias]
                relevantes = [(e, c, confianca) for e, c, confianca in resultados if confianca >= self.limiar and c != ClassificacaoFactual.NEUTRALIDADE]
                contradicoes = [(e, c, v) for e, c, v in relevantes if c == ClassificacaoFactual.CONTRADICAO]
                sustentacoes = [(e, c, v) for e, c, v in relevantes if c == ClassificacaoFactual.SUSTENTACAO]
                escolhidos = contradicoes or sustentacoes
                classificacao = escolhidos[0][1] if escolhidos else ClassificacaoFactual.NEUTRALIDADE
                verificadas.append(AfirmacaoVerificada(
                    afirmacao=afirmacao,
                    classificacao=classificacao,
                    confianca=max((v for _, _, v in escolhidos), default=0.0),
                    identificadores_de_evidencia=[e.identificador for e, _, _ in escolhidos],
                    justificativa="Conflito entre fontes." if contradicoes and sustentacoes else "",
                    comparacoes_relevantes=[
                        ComparacaoFactualComEvidencia(evidencia=e, classificacao=c, confianca=v)
                        for e, c, v in relevantes
                    ],
                ))
        except Exception as erro:
            return ResultadoDeVerificacaoFactual(aprovado=False, classificacao_geral=ClassificacaoFactual.INDISPONIVEL, modelo_utilizado=self.estrategia.nome, revisao_do_modelo=self.estrategia.revisao, motivo_de_limitacao=f"Falha no verificador ({type(erro).__name__}).")
        classificacoes = {item.classificacao for item in verificadas}
        geral = (ClassificacaoFactual.CONTRADICAO if ClassificacaoFactual.CONTRADICAO in classificacoes else ClassificacaoFactual.NEUTRALIDADE if ClassificacaoFactual.NEUTRALIDADE in classificacoes else ClassificacaoFactual.SUSTENTACAO)
        return ResultadoDeVerificacaoFactual(aprovado=geral == ClassificacaoFactual.SUSTENTACAO, classificacao_geral=geral, afirmacoes=verificadas, modelo_utilizado=self.estrategia.nome, revisao_do_modelo=self.estrategia.revisao)


def construir_verificador_factual(configuracao):
    """Seleciona explicitamente a estrategia configurada, sem troca silenciosa."""
    if configuracao.modo_de_verificacao_factual == "real":
        estrategia = InferenciaPorModelo(configuracao.nome_do_modelo_de_inferencia_natural, configuracao.revisao_do_modelo_de_inferencia_natural)
    else:
        estrategia = InferenciaDeterministica()
    return VerificadorFactualPorInferencia(estrategia, configuracao.limiar_de_verificacao_factual)
