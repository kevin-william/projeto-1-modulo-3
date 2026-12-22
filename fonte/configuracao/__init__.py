"""Modulo de configuracao tipada e contratos de dominio."""

from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    ErroDeConfiguracaoLegada,
    aplicar_configuracao_langsmith,
    carregar_configuracao_do_sistema,
)
from fonte.configuracao.contratos_de_dominio import (
    AfirmacaoVerificada,
    AnaliseDeInteracaoEstruturada,
    ClassificacaoFactual,
    EntidadesExtraidasDaConsulta,
    EstadoDaConsulta,
    EvidenciaDocumental,
    IntencaoDaConsulta,
    NivelDeGravidade,
    OrigemDaEvidencia,
    RegistroDeInteracaoMedicamentosa,
    ResultadoDeCoerenciaLogica,
    ResultadoDeConsultaDeFonte,
    ResultadoDeVerificacaoFactual,
)

__all__ = [
    "AfirmacaoVerificada",
    "AnaliseDeInteracaoEstruturada",
    "ClassificacaoFactual",
    "ConfiguracaoDoSistema",
    "EntidadesExtraidasDaConsulta",
    "EstadoDaConsulta",
    "EvidenciaDocumental",
    "IntencaoDaConsulta",
    "NivelDeGravidade",
    "OrigemDaEvidencia",
    "RegistroDeInteracaoMedicamentosa",
    "ResultadoDeCoerenciaLogica",
    "ResultadoDeConsultaDeFonte",
    "ResultadoDeVerificacaoFactual",
    "aplicar_configuracao_langsmith",
    "carregar_configuracao_do_sistema",
]
