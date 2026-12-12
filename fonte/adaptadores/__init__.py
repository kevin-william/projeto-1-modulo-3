"""Adaptadores de modelo de linguagem e vetorizacao."""

from fonte.adaptadores.adaptador_modelo_simulado import AdaptadorModeloSimulado
from fonte.adaptadores.adaptador_opencode_go import (
    AdaptadorChatOpenCodeGo,
    ErroDoProvedorDeModelo,
)
from fonte.adaptadores.fabrica_de_modelos import ErroDeConfiguracaoDoModelo, FabricaDeModelos
from fonte.adaptadores.vetorizador_compativel import (
    DIMENSAO_DO_VETOR,
    NOME_DO_MODELO_DE_VETORES,
    VetorizadorCompativelComBulas,
)

__all__ = [
    "AdaptadorChatOpenCodeGo",
    "AdaptadorModeloSimulado",
    "DIMENSAO_DO_VETOR",
    "ErroDeConfiguracaoDoModelo",
    "ErroDoProvedorDeModelo",
    "FabricaDeModelos",
    "NOME_DO_MODELO_DE_VETORES",
    "VetorizadorCompativelComBulas",
]
