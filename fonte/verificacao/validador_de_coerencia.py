"""Guardrail conservador para contradicoes internas explicitas."""
import re
import unicodedata
from collections.abc import Sequence

from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, ResultadoDeCoerenciaLogica

AFIRMACAO_DE_AUSENCIA = re.compile(
    r"\b(?:nao (?:ha|existe|ocorre)|sem|nenhuma)\s+(?:interacao|risco)\b"
)
AFIRMACAO_DE_RISCO = re.compile(
    r"\b(?:interacao (?:grave|relevante|importante)|"
    r"risco (?:grave|elevado|aumentado|de sangramento))\b"
)
SEPARADOR_DE_ORACOES = re.compile(
    r"[.!?;\n]+|(?:,\s*|\s+)(?:mas|porem|contudo|todavia)\s+|"
    r"\s+e\s+(?=(?:nao\s+)?(?:ha|existe|ocorre)\b)"
)


class ValidadorDeCoerenciaLogica:
    def validar(
        self, resposta: str, evidencias: Sequence[EvidenciaDocumental]
    ) -> ResultadoDeCoerenciaLogica:
        texto = unicodedata.normalize("NFKD", resposta.lower()).encode("ascii", "ignore").decode()
        oracoes = SEPARADOR_DE_ORACOES.split(texto)
        ha_negacao = any(AFIRMACAO_DE_AUSENCIA.search(oracao) for oracao in oracoes)
        ha_risco_afirmado = any(
            AFIRMACAO_DE_RISCO.search(oracao) and not AFIRMACAO_DE_AUSENCIA.search(oracao)
            for oracao in oracoes
        )
        contradicoes = []
        if ha_negacao and ha_risco_afirmado:
            contradicoes.append("A resposta nega interacao ou risco e tambem descreve risco relevante.")
        return ResultadoDeCoerenciaLogica(
            coerente=not contradicoes,
            contradicoes_encontradas=contradicoes,
            alerta_clinico_presente=bool(re.search(r"medic|farmaceut|profissional|alerta", texto)),
            justificativa="Verificacao de regras explicitas; nao demonstra ausencia de todas as contradicoes.",
        )
