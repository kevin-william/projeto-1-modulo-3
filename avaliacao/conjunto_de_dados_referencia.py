"""Conjunto de dados Ground Truth versionado para avaliacao do agente integrador."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from fonte.configuracao.contratos_de_dominio import ClassificacaoFactual

VERSAO_DO_CONJUNTO_DE_DADOS = "1.0.0"
NOME_BASE_DO_CONJUNTO_LANGSMITH = "agente-bulas-referencia-v1"


class CasoDeAvaliacaoDeReferencia(BaseModel):
    """Define um caso sintetico de referencia para avaliacao de qualidade e trajetoria."""

    identificador: str = Field(..., min_length=1)
    categoria: Literal[
        "busca_vetorial_faiss",
        "consulta_sql_sqlite",
        "api_externa_openfda",
        "multi_ferramenta",
        "verificacao_factual_sustentada",
        "verificacao_factual_contradicao",
    ]
    perfil_sintetico: str = Field(..., min_length=1)
    consulta_do_usuario: str = Field(..., min_length=1)
    resposta_de_referencia: str = Field(..., min_length=1)
    fontes_de_referencia: list[str] = Field(default_factory=list)
    ferramentas_esperadas: list[str] = Field(default_factory=list)
    exigir_ordem_das_ferramentas: bool = False
    classificacao_factual_esperada: ClassificacaoFactual
    coerencia_esperada: bool = True
    aprovacao_esperada: bool = True
    cenario_de_verificacao: Literal["normal", "contradicao_simulada"] = "normal"

    def converter_para_exemplo_langsmith(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Separa entradas sinteticas e referencias esperadas para publicacao no LangSmith."""
        entradas = {
            "identificador": self.identificador,
            "categoria": self.categoria,
            "perfil_sintetico": self.perfil_sintetico,
            "consulta_do_usuario": self.consulta_do_usuario,
            "cenario_de_verificacao": self.cenario_de_verificacao,
        }
        saidas_de_referencia = {
            "resposta_de_referencia": self.resposta_de_referencia,
            "fontes_de_referencia": list(self.fontes_de_referencia),
            "ferramentas_esperadas": list(self.ferramentas_esperadas),
            "exigir_ordem_das_ferramentas": self.exigir_ordem_das_ferramentas,
            "classificacao_factual_esperada": self.classificacao_factual_esperada.value,
            "coerencia_esperada": self.coerencia_esperada,
            "aprovacao_esperada": self.aprovacao_esperada,
        }
        return entradas, saidas_de_referencia


def obter_conjunto_de_dados_de_referencia() -> list[CasoDeAvaliacaoDeReferencia]:
    """Retorna o conjunto sintetico versionado cobrindo FAISS, SQL, openFDA e verificacao."""
    return [
        CasoDeAvaliacaoDeReferencia(
            identificador="caso_01_faiss_etoricoxibe",
            categoria="busca_vetorial_faiss",
            perfil_sintetico="perfil_sintetico_ana",
            consulta_do_usuario=(
                "Consulte a bula sobre interacao de etoricoxibe com varfarina."
            ),
            resposta_de_referencia=(
                "Em estudos clinicos com etoricoxibe, foi observada maior incidencia de reacoes "
                "adversas nos pacientes mais idosos em comparacao com os mais jovens."
            ),
            fontes_de_referencia=["amostra_portatil"],
            ferramentas_esperadas=["buscar_trechos_de_bulas"],
            exigir_ordem_das_ferramentas=True,
            classificacao_factual_esperada=ClassificacaoFactual.SUSTENTACAO,
            coerencia_esperada=True,
            aprovacao_esperada=True,
        ),
        CasoDeAvaliacaoDeReferencia(
            identificador="caso_02_sql_varfarina_ibuprofeno",
            categoria="consulta_sql_sqlite",
            perfil_sintetico="perfil_sintetico_ana",
            consulta_do_usuario=(
                "Consulte na tabela do banco a interacao registrada entre varfarina e ibuprofeno."
            ),
            resposta_de_referencia=(
                "O uso concomitante de anti-inflamatorios nao esteroidais com varfarina aumenta "
                "o risco de sangramento gastrointestinal e potencializa o efeito anticoagulante."
            ),
            fontes_de_referencia=["catalogo_sqlite"],
            ferramentas_esperadas=["consultar_dados_estruturados_de_medicamentos"],
            exigir_ordem_das_ferramentas=True,
            classificacao_factual_esperada=ClassificacaoFactual.SUSTENTACAO,
            coerencia_esperada=True,
            aprovacao_esperada=True,
        ),
        CasoDeAvaliacaoDeReferencia(
            identificador="caso_03_openfda_varfarina",
            categoria="api_externa_openfda",
            perfil_sintetico="perfil_sintetico_ana",
            consulta_do_usuario=(
                "Verifique na openFDA as advertencias de sangramento da varfarina."
            ),
            resposta_de_referencia=(
                "A varfarina apresenta advertencia de risco aumentado de sangramento quando "
                "associada a anti-inflamatorios nao esteroidais."
            ),
            fontes_de_referencia=["api_externa_openfda"],
            ferramentas_esperadas=["consultar_bula_openfda"],
            exigir_ordem_das_ferramentas=True,
            classificacao_factual_esperada=ClassificacaoFactual.SUSTENTACAO,
            coerencia_esperada=True,
            aprovacao_esperada=True,
        ),
        CasoDeAvaliacaoDeReferencia(
            identificador="caso_04_multi_ferramenta_varfarina_ibuprofeno",
            categoria="multi_ferramenta",
            perfil_sintetico="perfil_sintetico_ana",
            consulta_do_usuario=(
                "Combine a tabela do banco e as advertencias da openFDA sobre varfarina e ibuprofeno."
            ),
            resposta_de_referencia=(
                "O uso concomitante de varfarina com ibuprofeno eleva o risco de sangramento "
                "gastrointestinal e exige avaliacao clinica."
            ),
            fontes_de_referencia=["catalogo_sqlite", "api_externa_openfda"],
            ferramentas_esperadas=[
                "consultar_dados_estruturados_de_medicamentos",
                "consultar_bula_openfda",
            ],
            exigir_ordem_das_ferramentas=False,
            classificacao_factual_esperada=ClassificacaoFactual.SUSTENTACAO,
            coerencia_esperada=True,
            aprovacao_esperada=True,
        ),
        CasoDeAvaliacaoDeReferencia(
            identificador="caso_05_verificacao_sustentada_clopidogrel_omeprazol",
            categoria="verificacao_factual_sustentada",
            perfil_sintetico="perfil_sintetico_carlos",
            consulta_do_usuario=(
                "Consulte na tabela do banco a interacao entre clopidogrel e omeprazol."
            ),
            resposta_de_referencia=(
                "O omeprazol inibe a enzima CYP2C19 e reduz a conversao do clopidogrel em seu "
                "metabolito ativo, diminuindo o efeito antiagregante plaquetario."
            ),
            fontes_de_referencia=["catalogo_sqlite"],
            ferramentas_esperadas=["consultar_dados_estruturados_de_medicamentos"],
            exigir_ordem_das_ferramentas=True,
            classificacao_factual_esperada=ClassificacaoFactual.SUSTENTACAO,
            coerencia_esperada=True,
            aprovacao_esperada=True,
        ),
        CasoDeAvaliacaoDeReferencia(
            identificador="caso_06_verificacao_contradicao_varfarina",
            categoria="verificacao_factual_contradicao",
            perfil_sintetico="perfil_sintetico_carlos",
            consulta_do_usuario=(
                "Valide se ha contradicao ao afirmar que varfarina nao causa sangramento na tabela do banco."
            ),
            resposta_de_referencia=(
                "Limitacao: resposta nao confirmada pela verificacao factual devido a contradicao "
                "com a evidencia documental."
            ),
            fontes_de_referencia=["catalogo_sqlite"],
            ferramentas_esperadas=["consultar_dados_estruturados_de_medicamentos"],
            exigir_ordem_das_ferramentas=False,
            classificacao_factual_esperada=ClassificacaoFactual.CONTRADICAO,
            coerencia_esperada=True,
            aprovacao_esperada=False,
            cenario_de_verificacao="contradicao_simulada",
        ),
    ]
