"""Testes de cadeias compostas, roteamento dinamico, PTCF, parser resiliente e callbacks."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
from fonte.cadeias import (
    AnalisadorDeSaidaComRecuperacao,
    ErroDeAnaliseIndisponivel,
    classificar_rota_da_consulta,
    construir_cadeia_paralela_de_resumo_e_alertas,
    construir_cadeia_sequencial_de_triagem_e_analise,
    construir_prompt_sistema_ptcf,
    construir_roteador_de_consultas,
    criar_template_ptcf_com_few_shot,
)
from fonte.configuracao import AnaliseDeInteracaoEstruturada, NivelDeGravidade
from fonte.observabilidade import RegistradorDeExecucaoDoAgente, sanitizar_texto_de_evento


@pytest.mark.unitario
def test_prompt_ptcf_contem_secoes_obrigatorias_few_shot_e_decomposicao() -> None:
    prompt_sistema = construir_prompt_sistema_ptcf()

    assert "### PERSONA" in prompt_sistema
    assert "### TASK" in prompt_sistema
    assert "### CONTEXT" in prompt_sistema
    assert "### FORMAT" in prompt_sistema
    assert "### FEW-SHOT" in prompt_sistema
    assert "Chain-of-Thought" in prompt_sistema
    assert "Decisoes observaveis:" in prompt_sistema

    template = criar_template_ptcf_com_few_shot()
    mensagens = template.format_messages(
        contexto_clinico="Paciente usa varfarina.",
        consulta_do_usuario="Posso usar ibuprofeno?",
    )
    assert len(mensagens) == 2
    assert "PERSONA" in mensagens[0].content


@pytest.mark.unitario
def test_prompt_ptcf_direto_alinha_formato_e_exemplos() -> None:
    prompt_sistema = construir_prompt_sistema_ptcf(resposta_direta=True)

    assert "uma a tres frases curtas" in prompt_sistema
    assert "ate 45 palavras no total e uma afirmacao por frase" in prompt_sistema
    assert "somente fatos sustentados pelos trechos retornados" in prompt_sistema
    assert "escolha um unico achado central" in prompt_sistema
    assert "sem cabecalhos, listas, preambulos" in prompt_sistema
    assert "atribuicoes a fontes" in prompt_sistema
    assert "declare a limitacao em uma frase direta" in prompt_sistema
    assert "Decisoes observaveis:" not in prompt_sistema
    assert "Saida esperada: A via de administracao e oral." in prompt_sistema


@pytest.mark.unitario
def test_analisador_com_recuperacao_extrai_json_em_cerca_markdown_e_usa_modelo_uma_vez() -> None:
    json_valido = json.dumps(
        {
            "medicamentos_analisados": ["varfarina", "ibuprofeno"],
            "nivel_de_gravidade": "grave",
            "resumo_da_analise": "Risco de sangramento.",
            "recomendacao_informativa": "Consultar prescritor.",
            "fontes_citadas": ["bula varfarina"],
            "limitacoes": "",
        }
    )
    saida_com_markdown = f"Aqui esta a analise:\n```json\n{json_valido}\n```\nFim."
    analisador_local = AnalisadorDeSaidaComRecuperacao()

    resultado_local = analisador_local.analisar(saida_com_markdown)
    assert isinstance(resultado_local, AnaliseDeInteracaoEstruturada)
    assert resultado_local.nivel_de_gravidade == NivelDeGravidade.GRAVE

    modelo_corretor = AdaptadorModeloSimulado(respostas_roteirizadas=[json_valido])
    analisador_com_modelo = AnalisadorDeSaidaComRecuperacao(modelo_de_correcao=modelo_corretor)
    resultado_corrigido = analisador_com_modelo.analisar("texto completamente sem json")
    assert resultado_corrigido.medicamentos_analisados == ["varfarina", "ibuprofeno"]
    assert modelo_corretor.posicao_na_roteirizacao == 1


@pytest.mark.unitario
def test_analisador_com_recuperacao_falha_com_erro_tipado_quando_irrecuperavel() -> None:
    modelo_que_falha = AdaptadorModeloSimulado(respostas_roteirizadas=["ainda invalido"])
    analisador = AnalisadorDeSaidaComRecuperacao(modelo_de_correcao=modelo_que_falha)

    with pytest.raises(ErroDeAnaliseIndisponivel, match="indisponivel"):
        analisador.analisar("saida corrompida")
    assert modelo_que_falha.posicao_na_roteirizacao == 1


@pytest.mark.unitario
def test_analisador_retorna_erro_tipado_quando_chamada_de_recuperacao_falha() -> None:
    class ModeloDeCorrecaoIndisponivel(AdaptadorModeloSimulado):
        def invoke(self, *args, **kwargs):
            raise RuntimeError("Detalhe interno do provedor.")

    analisador = AnalisadorDeSaidaComRecuperacao(
        modelo_de_correcao=ModeloDeCorrecaoIndisponivel()
    )

    with pytest.raises(ErroDeAnaliseIndisponivel, match="chamada de recuperacao falhou") as erro:
        analisador.analisar("saida corrompida")

    assert "Detalhe interno" not in str(erro.value)
    assert erro.value.__suppress_context__


@pytest.mark.unitario
def test_cadeias_sequencial_e_paralela_executam_e_disparam_callbacks() -> None:
    modelo = AdaptadorModeloSimulado()
    registrador = RegistradorDeExecucaoDoAgente(identificador_da_sessao="sessao_teste_04")

    cadeia_sequencial = construir_cadeia_sequencial_de_triagem_e_analise(
        modelo, registradores=[registrador]
    )
    resultado_sequencial = cadeia_sequencial.invoke(
        {
            "contexto_clinico": "Uso de varfarina.",
            "consulta_do_usuario": "Posso tomar ibuprofeno junto com varfarina?",
        }
    )
    assert "triagem" in resultado_sequencial
    assert isinstance(resultado_sequencial["analise"], AnaliseDeInteracaoEstruturada)

    cadeia_paralela = construir_cadeia_paralela_de_resumo_e_alertas(
        modelo, registradores=[registrador]
    )
    resultado_paralelo = cadeia_paralela.invoke(
        {"consulta_do_usuario": "Quais os alertas entre clopidogrel e omeprazol?"}
    )
    assert set(resultado_paralelo.keys()) == {"resumo_clinico", "alertas_de_seguranca"}
    assert any(evento.tipo_do_evento == "modelo_inicio" for evento in registrador.eventos)
    assert any(
        evento.tipo_do_evento == "modelo_fim" and evento.latencia_em_milissegundos is not None
        for evento in registrador.eventos
    )


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("consulta", "rota_esperada"),
    [
        ("Existe interacao entre varfarina e ibuprofeno?", "interacao_medicamentosa"),
        ("Qual a posologia recomendada para losartana?", "posologia_e_bula"),
        ("Quais sao as advertencias da openFDA para etoricoxibe?", "advertencias_em_bula"),
        ("Quem fabricou esse medicamento?", "consulta_geral"),
    ],
)
def test_roteador_de_consultas_seleciona_a_rota_correta(
    consulta: str, rota_esperada: str
) -> None:
    assert classificar_rota_da_consulta(consulta) == rota_esperada

    modelo = AdaptadorModeloSimulado()
    registrador = RegistradorDeExecucaoDoAgente(identificador_da_sessao="sessao_roteamento")
    roteador = construir_roteador_de_consultas(modelo, registradores=[registrador])

    resultado = roteador.invoke({"consulta_do_usuario": consulta})
    assert resultado["rota_selecionada"] == rota_esperada
    assert resultado["resposta"]
    assert all(
        evento.identificador_da_sessao == "sessao_roteamento"
        for evento in registrador.eventos
    )


@pytest.mark.unitario
def test_registrador_sanitiza_segredos_em_eventos_e_erros() -> None:
    segredo_explicitado = "segredo-super-confidencial-xyz"
    texto_bruto = (
        f"Authorization: Bearer tok_abc123 api_key={segredo_explicitado} lsv2_pt_999999999"
    )
    sanitizado = sanitizar_texto_de_evento(
        texto_bruto, segredos_adicionais=(segredo_explicitado,)
    )
    assert segredo_explicitado not in sanitizado
    assert "tok_abc123" not in sanitizado
    assert "lsv2_pt_999999999" not in sanitizado
    assert "[SEGREDO_OCULTADO]" in sanitizado

    registrador = RegistradorDeExecucaoDoAgente(
        identificador_da_sessao="sessao_segura",
        segredos_a_ocultar=(segredo_explicitado,),
    )
    identificador_execucao = uuid4()
    registrador.on_tool_start(
        {"name": "ferramenta_teste"},
        f"token={segredo_explicitado}",
        run_id=identificador_execucao,
    )
    registrador.on_tool_error(
        RuntimeError(f"falha com Bearer {segredo_explicitado}"),
        run_id=identificador_execucao,
        name="ferramenta_teste",
    )

    assert len(registrador.eventos) == 2
    assert registrador.eventos[1].tipo_do_evento == "ferramenta_erro"
    assert registrador.eventos[1].tipo_de_falha == "RuntimeError"
    for evento in registrador.eventos:
        assert segredo_explicitado not in evento.detalhe_sanitizado


@pytest.mark.unitario
def test_registrador_oculta_valores_em_entradas_e_saidas_json(caplog: pytest.LogCaptureFixture) -> None:
    segredos = ("valor sintetico de entrada", 'valor sintetico "de saida"')
    registrador = RegistradorDeExecucaoDoAgente()
    identificador = uuid4()

    with caplog.at_level("INFO", logger="agente_bulas.observabilidade"):
        registrador.on_tool_start(
            {"name": "ferramenta_teste"},
            json.dumps({"token": segredos[0]}),
            run_id=identificador,
        )
        registrador.on_tool_end(
            json.dumps({"opencode_go_api_key": segredos[1]}),
            run_id=identificador,
        )

    for evento in registrador.eventos:
        assert evento.detalhe_sanitizado == "{[SEGREDO_OCULTADO]}"
    assert len(caplog.records) == 2
    assert "valor sintetico" not in caplog.text
