"""Ferramentas deterministicas, semanticas, APIs, Text-to-Query e busca vetorial."""

from fonte.ferramentas.ferramenta_api_externa import (
    ClienteOpenFdaDrugLabel,
    construir_ferramenta_openfda,
    traduzir_medicamento_para_openfda,
)
from fonte.ferramentas.ferramenta_busca_vetorial import (
    BuscadorVetorialFaiss,
    ErroDeIndiceVetorial,
    construir_ferramenta_busca_vetorial,
)
from fonte.ferramentas.ferramenta_consulta_sql import (
    ConsultorSqlSeguroEmSqlite,
    ErroDeConsultaSqlNaoAutorizada,
    construir_ferramenta_consulta_sql,
    validar_consulta_sql_somente_leitura,
)
from fonte.ferramentas.ferramentas_fixas import (
    gerar_chave_canonica_do_par,
    gerar_pares_canonicos_de_medicamentos,
    normalizar_nome_de_medicamento,
    normalizar_texto_de_medicamento,
    obter_ferramentas_fixas,
    verificar_contraindicacao_basica,
)
from fonte.ferramentas.ferramentas_semanticas import (
    ClassificacaoDeGravidadeClinica,
    construir_ferramentas_semanticas,
)
from fonte.ferramentas.servico_interno_protocolo import (
    ClienteHttpProtocoloInterno,
    ServidorDeProtocoloClinicoInterno,
    construir_ferramenta_protocolo_interno,
)
from fonte.ferramentas.transformador_de_consulta import (
    ResultadoDeTransformacaoDeConsulta,
    buscar_com_transformacao_de_consulta,
    transformar_consulta_clinica,
)

__all__ = [
    "BuscadorVetorialFaiss",
    "ClassificacaoDeGravidadeClinica",
    "ClienteHttpProtocoloInterno",
    "ClienteOpenFdaDrugLabel",
    "ConsultorSqlSeguroEmSqlite",
    "ErroDeConsultaSqlNaoAutorizada",
    "ErroDeIndiceVetorial",
    "ResultadoDeTransformacaoDeConsulta",
    "ServidorDeProtocoloClinicoInterno",
    "buscar_com_transformacao_de_consulta",
    "construir_ferramenta_busca_vetorial",
    "construir_ferramenta_consulta_sql",
    "construir_ferramenta_openfda",
    "construir_ferramenta_protocolo_interno",
    "construir_ferramentas_semanticas",
    "gerar_chave_canonica_do_par",
    "gerar_pares_canonicos_de_medicamentos",
    "normalizar_nome_de_medicamento",
    "normalizar_texto_de_medicamento",
    "obter_ferramentas_fixas",
    "traduzir_medicamento_para_openfda",
    "transformar_consulta_clinica",
    "validar_consulta_sql_somente_leitura",
    "verificar_contraindicacao_basica",
]
