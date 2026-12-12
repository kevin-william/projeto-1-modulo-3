"""Guardrail conservador para contradicoes internas explicitas."""
import re
import unicodedata
from fonte.configuracao.contratos_de_dominio import ResultadoDeCoerenciaLogica


class ValidadorDeCoerenciaLogica:
    def validar(self, resposta, evidencias):
        texto = unicodedata.normalize("NFKD", resposta.lower()).encode("ascii", "ignore").decode()
        ausencia = bool(re.search(r"\b(nao (ha|existe|ocorre)|sem|nenhuma)\s+(interacao|risco)", texto))
        risco = bool(re.search(r"\b(interacao (grave|relevante|importante)|risco (grave|elevado|aumentado|de sangramento))\b", texto))
        contradicoes = ["A resposta nega interacao ou risco e tambem descreve risco relevante."] if ausencia and risco else []
        return ResultadoDeCoerenciaLogica(coerente=not contradicoes, contradicoes_encontradas=contradicoes, alerta_clinico_presente=bool(re.search(r"medic|farmaceut|profissional|alerta", texto)), justificativa="Verificacao de regras explicitas; nao demonstra ausencia de todas as contradicoes.")
