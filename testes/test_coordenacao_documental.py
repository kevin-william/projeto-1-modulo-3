from langchain_core.messages import ToolMessage

from avaliacao.demonstrar_coordenacao import demonstrar_coordenacao
from fonte.agente.coordenacao_documental import (
    ParecerDocumental,
    ServicosDaCoordenacao,
    TarefaDocumental,
    construir_coordenacao_documental,
)
from fonte.agente.roteamento_documental import rotear_consulta
from fonte.verificacao.auditoria_de_instrucoes import VotoDeAgente, auditar_fidelidade, formar_consenso


def test_supervisor_delega_e_publica_parecer_do_verificador():
    grafo = construir_coordenacao_documental()
    assert set(dict(grafo.get_subgraphs())) == {
        "pesquisador", "pesquisador_catalogo", "pesquisador_regulatorio", "verificador",
    }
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


def test_coordenacao_libera_proposta_sustentada_e_bloqueia_contradicao(tmp_path, monkeypatch):
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from testes.suporte_real import criar_indice_faiss_integral_temporario, criar_verificador_nli_controlado

    dir_indice = tmp_path / "idx_coord"
    criar_indice_faiss_integral_temporario(dir_indice)
    monkeypatch.setattr(
        "avaliacao.demonstrar_coordenacao.carregar_configuracao_do_sistema",
        lambda **_kw: ConfiguracaoDoSistema(caminho_do_indice_vetorial_integral=dir_indice),
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda *_a, **_kw: AdaptadorModeloSimulado(),
    )
    chamada = {"indice": 0}

    def logits_por_caso(_p, _h):
        chamada["indice"] += 1
        # Primeiro caso (sustentado) -> entailment; segundo (contradicao) -> contradiction.
        return (6.0, -2.0, -2.0) if chamada["indice"] == 1 else (-2.0, -2.0, 6.0)

    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.construir_verificador_factual",
        lambda *_a, **_kw: criar_verificador_nli_controlado(logits_por_caso),
    )
    sustentado, contradicao = demonstrar_coordenacao()
    assert sustentado["parecer"]["aprovado"]
    assert not sustentado["proposta_alterada"]
    assert not contradicao["parecer"]["aprovado"]
    assert contradicao["proposta_alterada"]
    assert contradicao["parecer"]["referencias_selecionadas"]
    assert contradicao["consenso"]["divergencia"]
    for caso in (sustentado, contradicao):
        assert caso["a2a"]["identificador_da_tarefa"]
        assert caso["a2a"]["identificador_do_artefato"]
        assert caso["a2a"]["estados"] == [
            "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_COMPLETED",
        ]


def test_supervisor_limita_resposta_quando_a_tarefa_a2a_falha():
    def pesquisar():
        raise RuntimeError("Falha simulada.")

    def verificar(*_args):
        raise AssertionError("Uma pesquisa que falhou não é evidência.")

    estado = construir_coordenacao_documental().invoke(
        {"tarefa": TarefaDocumental(identificador="turno-2", consulta="Consulte a bula.")},
        context=ServicosDaCoordenacao(pesquisar=pesquisar, verificar=verificar, usar_a2a=True),
    )
    assert estado["delegacao_a2a"].estados[-1] == "TASK_STATE_FAILED"
    assert not estado["parecer"].aprovado
    assert "indisponível" in estado["resposta"]


def test_router_seleciona_capacidade_respeitando_pedidos_compostos_e_escopo():
    assert rotear_consulta("Consulte no SQLite a interação registrada.", None).destino == "pesquisador_catalogo"
    assert rotear_consulta("Consulte na openFDA a bula.", None).destino == "pesquisador_regulatorio"
    assert rotear_consulta("Compare FAISS e openFDA.", None).destino == "pesquisador"
    assert rotear_consulta("Qual a interação entre eles?", []).destino == "verificador"


def test_auditor_veta_proposta_plausivel_que_desrespeita_fonte_pedida():
    voto = auditar_fidelidade(
        "Consulte exclusivamente a openFDA.",
        "Proposta documental sobre a consulta.", {"consultar_dados_estruturados_de_medicamentos"},
        ["catálogo local"],
    )
    resultado = formar_consenso(
        VotoDeAgente(agente="verificador", aprova=True, motivos=["Sustentação factual."]), voto,
    )
    assert not voto.aprova
    assert resultado.divergencia
    assert resultado.pontuacao == 0.65
    assert not resultado.aprovado
