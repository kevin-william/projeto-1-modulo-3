"""Testes da cadeia MVP (templates, parser JSON, Runnable, @chain e LCEL)."""

from __future__ import annotations

import pytest
from langchain_core.exceptions import OutputParserException

from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
from fonte.cadeias import (
    analisar_texto_para_interacao_estruturada,
    construir_cadeia_declarativa_de_analise,
    construir_cadeia_imperativa_de_analise,
    criar_template_de_analise_estruturada,
    criar_template_de_triagem_textual,
)
from fonte.configuracao import AnaliseDeInteracaoEstruturada, NivelDeGravidade


@pytest.mark.unitario
def test_templates_de_prompt_formatam_entradas_validas() -> None:
    template_textual = criar_template_de_triagem_textual()
    texto_formatado = template_textual.format(
        consulta_do_usuario="Posso tomar ibuprofeno junto com varfarina?"
    )
    assert "ibuprofeno" in texto_formatado
    assert "varfarina" in texto_formatado

    template_de_chat = criar_template_de_analise_estruturada(
        instrucoes_de_formato="Responda em JSON."
    )
    mensagens = template_de_chat.format_messages(
        contexto_clinico="Paciente usa anticoagulante.",
        consulta_do_usuario="Ha risco entre varfarina e ibuprofeno?",
    )
    assert len(mensagens) == 2
    assert mensagens[0].type == "system"
    assert "Responda em JSON." in mensagens[0].content
    assert mensagens[1].type == "human"
    assert "varfarina" in mensagens[1].content


@pytest.mark.unitario
def test_template_de_chat_rejeita_campos_ausentes_com_key_error() -> None:
    template_de_chat = criar_template_de_analise_estruturada(
        instrucoes_de_formato="Responda em JSON."
    )
    with pytest.raises(KeyError):
        template_de_chat.format_messages(consulta_do_usuario="Falta contexto_clinico")


@pytest.mark.unitario
def test_analisador_rejeita_json_malformado_com_output_parser_exception() -> None:
    with pytest.raises(OutputParserException):
        analisar_texto_para_interacao_estruturada("texto livre fora de json {invalido")


@pytest.mark.unitario
def test_cadeia_imperativa_e_declarativa_executam_invoke_batch_e_stream() -> None:
    modelo = AdaptadorModeloSimulado()
    cadeia_imperativa = construir_cadeia_imperativa_de_analise(modelo)
    cadeia_declarativa = construir_cadeia_declarativa_de_analise(modelo)

    entrada = {
        "contexto_clinico": "Uso continuo de anticoagulante.",
        "consulta_do_usuario": "Posso associar varfarina com ibuprofeno?",
    }

    resultado_imperativo = cadeia_imperativa.invoke(entrada)
    resultado_declarativo = cadeia_declarativa.invoke(entrada)

    assert isinstance(resultado_imperativo, AnaliseDeInteracaoEstruturada)
    assert isinstance(resultado_declarativo, AnaliseDeInteracaoEstruturada)
    assert resultado_imperativo == resultado_declarativo
    assert resultado_declarativo.medicamentos_analisados == ["varfarina", "ibuprofeno"]
    assert resultado_declarativo.nivel_de_gravidade == NivelDeGravidade.GRAVE

    lote = [
        entrada,
        {
            "contexto_clinico": "Uso de antiagregante.",
            "consulta_do_usuario": "Clopidogrel e omeprazol interagem?",
        },
    ]
    resultados_lote_imperativo = cadeia_imperativa.batch(lote)
    resultados_lote_declarativo = cadeia_declarativa.batch(lote)
    assert resultados_lote_imperativo == resultados_lote_declarativo
    assert len(resultados_lote_declarativo) == 2

    blocos_imperativo = list(cadeia_imperativa.stream(entrada))
    blocos_declarativo = list(cadeia_declarativa.stream(entrada))
    assert blocos_imperativo == [resultado_imperativo]
    assert blocos_declarativo == [resultado_declarativo]


@pytest.mark.unitario
@pytest.mark.parametrize(
    "construir_cadeia",
    [construir_cadeia_imperativa_de_analise, construir_cadeia_declarativa_de_analise],
)
def test_cadeias_propagam_erro_de_validacao_no_stream(construir_cadeia) -> None:
    modelo = AdaptadorModeloSimulado(
        respostas_roteirizadas=['{"medicamentos_analisados": []}']
    )
    cadeia = construir_cadeia(modelo)
    entrada = {"contexto_clinico": "", "consulta_do_usuario": "Consultar bula"}

    with pytest.raises(OutputParserException):
        list(cadeia.stream(entrada))
