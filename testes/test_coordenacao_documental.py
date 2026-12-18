from langchain_core.messages import ToolMessage

from avaliacao.demonstrar_coordenacao import demonstrar_coordenacao
from fonte.agente.coordenacao_documental import (
    ParecerDocumental,
    ServicosDaCoordenacao,
    TarefaDocumental,
    construir_coordenacao_documental,
)


def test_supervisor_delega_e_publica_parecer_do_verificador():
    grafo = construir_coordenacao_documental()
    assert set(dict(grafo.get_subgraphs())) == {"pesquisador", "verificador"}
    retorno = ToolMessage(content="Sem fonte verificável.", tool_call_id="fonte-1")
    tarefas_executadas = []

    def pesquisar():
        tarefas_executadas.append("pesquisar")
        return "Proposta inicial sem sustentação.", [retorno]

    def verificar(proposta, retornos):
        tarefas_executadas.append("verificar")
        assert proposta == "Proposta inicial sem sustentação."
        assert retornos == [retorno]
        return ParecerDocumental(resposta="Limitação: sem fonte.", aprovado=False, origem="")

    resultado = grafo.invoke(
        {"tarefa": TarefaDocumental(identificador="turno-1", consulta="O que diz a bula?")},
        context=ServicosDaCoordenacao(pesquisar=pesquisar, verificar=verificar),
    )

    assert tarefas_executadas == ["pesquisar", "verificar"]
    assert resultado["proposta"].texto == "Proposta inicial sem sustentação."
    assert resultado["resposta"] == "Limitação: sem fonte."
    assert "messages" not in resultado


def test_coordenacao_libera_proposta_sustentada_e_bloqueia_contradicao():
    sustentado, contradicao = demonstrar_coordenacao()
    assert sustentado["parecer"]["aprovado"]
    assert not sustentado["proposta_alterada"]
    assert contradicao["parecer"]["classificacao_factual"] == "contradicao"
    assert not contradicao["parecer"]["aprovado"]
    assert contradicao["proposta_alterada"]
    assert contradicao["parecer"]["referencias_selecionadas"]
