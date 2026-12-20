"""Testes automatizados dos avaliadores e executor local/remoto do LangSmith."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from langsmith.utils import LangSmithError

from testes.dubles.avaliacao_e_verificacao_de_teste import JuizSemanticoDeTeste as JuizSemanticoDeterministico
from avaliacao.avaliadores_langsmith import (
    JuizSemanticoComModelo,
    avaliar_corretude_semantica,
    avaliar_trajetoria_de_ferramentas,
    avaliar_verificacao_factual,
)
from avaliacao.conjunto_de_dados_referencia import (
    VERSAO_DO_CONJUNTO_DE_DADOS,
    obter_conjunto_de_dados_de_referencia,
)
from avaliacao.executar_avaliacao_langsmith import (
    ErroDeConfiguracaoLangSmith,
    NOME_BASE_DO_CONJUNTO_LANGSMITH,
    executar_avaliacao_local,
    executar_avaliacao_remota_langsmith,
    garantir_conjunto_no_langsmith,
)
from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
from fonte.configuracao.configuracao_do_sistema import (
    ConfiguracaoDoSistema,
    carregar_configuracao_do_sistema,
)


@pytest.mark.unitario
def test_avaliador_de_trajetoria_pontua_exata_parcial_ordem_e_ausencia() -> None:
    """Pontuacao maxima para trajetoria correta e reducao com diagnostico nas falhas."""
    exemplo = {
        "outputs": {
            "ferramentas_esperadas": ["buscar_trechos_de_bulas"],
            "exigir_ordem_das_ferramentas": True,
        }
    }
    exata = avaliar_trajetoria_de_ferramentas(
        {"outputs": {"ferramentas_acionadas": ["buscar_trechos_de_bulas"]}}, exemplo
    )
    assert exata["key"] == "intermediate_step_correctness"
    assert exata["score"] == 1.0

    ausente = avaliar_trajetoria_de_ferramentas(
        {"outputs": {"ferramentas_acionadas": []}}, exemplo
    )
    assert ausente["score"] == 0.0
    assert "ausente" in ausente["comment"].lower()

    errada = avaliar_trajetoria_de_ferramentas(
        {"outputs": {"ferramentas_acionadas": ["consultar_bula_openfda"]}}, exemplo
    )
    assert errada["score"] == 0.0
    assert "divergente" in errada["comment"].lower()

    exemplo_ordenado = {
        "outputs": {
            "ferramentas_esperadas": [
                "consultar_dados_estruturados_de_medicamentos",
                "consultar_bula_openfda",
            ],
            "exigir_ordem_das_ferramentas": True,
        }
    }
    fora_de_ordem = avaliar_trajetoria_de_ferramentas(
        {
            "outputs": {
                "ferramentas_acionadas": [
                    "consultar_bula_openfda",
                    "consultar_dados_estruturados_de_medicamentos",
                ]
            }
        },
        exemplo_ordenado,
    )
    assert fora_de_ordem["score"] == 0.75
    assert "ordem" in fora_de_ordem["comment"].lower()


@pytest.mark.unitario
def test_avaliador_semantico_e_verificacao_factual_com_juiz_deterministico_e_modelo() -> None:
    """Valida juiz deterministico offline, juiz LLM com roteiro e selo factual."""
    exemplo = {
        "inputs": {"consulta_do_usuario": "Interacao entre varfarina e ibuprofeno."},
        "outputs": {
            "resposta_de_referencia": "Varfarina com ibuprofeno aumenta risco de hemorragia.",
            "aprovacao_esperada": True,
            "classificacao_factual_esperada": "sustentacao",
        },
    }
    execucao = {
        "outputs": {
            "resposta": "Varfarina com ibuprofeno aumenta risco de hemorragia.",
            "aprovado_na_verificacao": True,
            "classificacao_factual": "sustentacao",
            "coerencia_logica": True,
        }
    }
    resultado_deterministico = avaliar_corretude_semantica(
        execucao, exemplo, juiz_semantico=JuizSemanticoDeterministico()
    )
    assert resultado_deterministico["score"] == 1.0
    assert resultado_deterministico["metadata"]["tipo_de_juiz"] == "duble_de_teste"

    modelo_juiz = AdaptadorModeloSimulado(
        respostas_roteirizadas=[
            json.dumps(
                {"pontuacao": 0.92, "justificativa": "Resposta precisa e aderente."},
                ensure_ascii=False,
            )
        ]
    )
    resultado_llm = avaliar_corretude_semantica(
        execucao,
        exemplo,
        juiz_semantico=JuizSemanticoComModelo(modelo_juiz, "juiz-teste-llm"),
    )
    assert resultado_llm["score"] == 0.92
    assert resultado_llm["metadata"]["tipo_de_juiz"] == "modelo_de_linguagem_real"

    selo = avaliar_verificacao_factual(execucao, exemplo)
    assert selo["score"] == 1.0

    selo_ausente = avaliar_verificacao_factual({"outputs": {"resposta": "texto"}}, exemplo)
    assert selo_ausente["score"] == 0.0


@pytest.mark.unitario
def test_avaliador_penaliza_coerencia_divergente_mesmo_com_classificacao_correta() -> None:
    exemplo = {"outputs": {
        "aprovacao_esperada": False,
        "classificacao_factual_esperada": "contradicao",
        "coerencia_esperada": True,
    }}
    execucao = {"outputs": {
        "aprovado_na_verificacao": False,
        "classificacao_factual": "contradicao",
        "coerencia_logica": False,
    }}

    resultado = avaliar_verificacao_factual(execucao, exemplo)

    assert resultado["score"] < 1.0
    assert "coerencia=False" in resultado["comment"]


@pytest.mark.integracao_local
def test_avaliacao_aciona_transporte_http_quando_openfda_esta_em_modo_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fonte.ferramentas import ClienteOpenFdaDrugLabel
    from testes.dubles.avaliacao_e_verificacao_de_teste import (
        InferenciaDeterministicaDeTeste,
        JuizSemanticoDeTeste,
    )
    from fonte.verificacao.verificador_factual import VerificadorFactualPorInferencia
    from testes.suporte_real import criar_indice_faiss_integral_temporario

    dir_indice = tmp_path / "idx"
    criar_indice_faiss_integral_temporario(dir_indice)
    requisicoes = []

    def responder(requisicao: httpx.Request) -> httpx.Response:
        requisicoes.append(requisicao)
        return httpx.Response(200, json={
            "results": [{"id": "fonte-via-http", "warnings": ["Aviso sintetico de teste."]}]
        })

    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.construir_verificador_factual",
        lambda *_a, **_kw: VerificadorFactualPorInferencia(InferenciaDeterministicaDeTeste()),
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda *_a, **_kw: AdaptadorModeloSimulado(),
    )
    with httpx.Client(transport=httpx.MockTransport(responder)) as cliente_http:
        def criar_cliente(**opcoes):
            return ClienteOpenFdaDrugLabel(**opcoes, cliente_http=cliente_http)

        monkeypatch.setattr(
            "avaliacao.executar_avaliacao_langsmith.ClienteOpenFdaDrugLabel", criar_cliente
        )
        from avaliacao.executar_avaliacao_langsmith import montar_dependencias_para_avaliacao

        deps = montar_dependencias_para_avaliacao(
            ConfiguracaoDoSistema(caminho_do_indice_vetorial_integral=dir_indice),
            tmp_path / "aval.sqlite3",
            juiz_semantico=JuizSemanticoDeTeste(),
        )
        try:
            relatorio = executar_avaliacao_local(
                dependencias=deps,
                casos=[obter_conjunto_de_dados_de_referencia()[2]],
                caminho_saida=None,
            )
        finally:
            deps.fechar()

    assert len(requisicoes) == 1
    assert requisicoes[0].url.host == "api.fda.gov"
    assert relatorio["modo_de_execucao"] == "real_local"
    saida = relatorio["resultados_por_caso"][0]["saidas_obtidas"]
    assert "id=fonte-via-http" in saida["referencias_citadas"][0]


@pytest.mark.integracao_local
def test_executar_avaliacao_local_exporta_relatorio_json_completo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execucao local controlada percorre o conjunto de referencia e gera JSON estruturado."""
    from testes.dubles.avaliacao_e_verificacao_de_teste import (
        InferenciaDeterministicaDeTeste,
        JuizSemanticoDeTeste,
    )
    from fonte.verificacao.verificador_factual import VerificadorFactualPorInferencia
    from testes.suporte_real import criar_indice_faiss_integral_temporario, resposta_openfda_bula
    from avaliacao.executar_avaliacao_langsmith import montar_dependencias_para_avaliacao

    dir_indice = tmp_path / "idx"
    criar_indice_faiss_integral_temporario(
        dir_indice,
        [
            {
                "span_id": "etoricoxibe-1",
                "id_bula": "bula-etori",
                "nome_arquivo": "etoricoxibe.pdf",
                "medicamento_normalizado": "etoricoxibe",
                "texto": "Em estudos clinicos com etoricoxibe, foi observada maior incidencia de reacoes adversas nos pacientes mais idosos em comparacao com os mais jovens.",
            },
            {
                "span_id": "varfarina-1",
                "id_bula": "bula-varf",
                "nome_arquivo": "varfarina.pdf",
                "medicamento_normalizado": "varfarina",
                "texto": "Varfarina aumenta o risco de sangramento com ibuprofeno.",
            },
        ],
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.construir_verificador_factual",
        lambda *_a, **_kw: VerificadorFactualPorInferencia(InferenciaDeterministicaDeTeste()),
    )
    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.FabricaDeModelos.criar_modelo_de_linguagem",
        lambda *_a, **_kw: AdaptadorModeloSimulado(),
    )
    from fonte.ferramentas import ClienteOpenFdaDrugLabel
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: resposta_openfda_bula(
                boxed_warning=["A varfarina apresenta advertencia de risco aumentado de sangramento quando associada a anti-inflamatorios nao esteroidais."]
            )
        )
    ) as http_openfda:
        deps = montar_dependencias_para_avaliacao(
            ConfiguracaoDoSistema(caminho_do_indice_vetorial_integral=dir_indice),
            tmp_path / "aval_completa.sqlite3",
            juiz_semantico=JuizSemanticoDeTeste(),
            cliente_openfda=ClienteOpenFdaDrugLabel(cliente_http=http_openfda),
        )
        try:
            destino = tmp_path / "relatorio_avaliacao_langsmith.json"
            relatorio = executar_avaliacao_local(dependencias=deps, caminho_saida=destino)
        finally:
            deps.fechar()

    assert destino.is_file()
    carregado = json.loads(destino.read_text(encoding="utf-8"))
    assert carregado["modo_de_execucao"] == "real_local"
    assert carregado["versao_do_conjunto_de_dados"] == VERSAO_DO_CONJUNTO_DE_DADOS
    assert carregado["juiz_semantico"]["tipo"] == "duble_de_teste"
    assert carregado["identificador_do_experimento_langsmith"] is None
    assert carregado["metricas_agregadas"]["total_de_casos"] == len(
        obter_conjunto_de_dados_de_referencia()
    )
    assert relatorio["backend_do_indice_vetorial"] == "faiss"
    caso_contradicao = next(
        item
        for item in carregado["resultados_por_caso"]
        if item["identificador"] == "caso_06_verificacao_contradicao_varfarina"
    )
    assert caso_contradicao["saidas_obtidas"]["classificacao_factual"] in ("contradicao", "neutralidade")
    assert caso_contradicao["avaliacoes"]["verificacao_factual"]["score"] >= 0.5
    assert relatorio["metricas_agregadas"] == carregado["metricas_agregadas"]


@pytest.mark.unitario
def test_modo_remoto_sem_chave_langsmith_falha_com_erro_orientativo() -> None:
    """Ausencia de LANGSMITH_API_KEY no modo remoto levanta erro orientativo claro."""
    configuracao_sem_chave = ConfiguracaoDoSistema(chave_de_api_langsmith=None)
    with pytest.raises(ErroDeConfiguracaoLangSmith, match="LANGSMITH_API_KEY"):
        executar_avaliacao_remota_langsmith(
            configuracao=configuracao_sem_chave,
            caminho_saida=None,
        )


@pytest.mark.integracao_real
@pytest.mark.langsmith
def test_integracao_real_langsmith_isolada_com_servicos_simulados(tmp_path: Path) -> None:
    """Valida a publicacao de dataset e experimento no LangSmith isolando demais servicos."""
    configuracao = carregar_configuracao_do_sistema().model_copy(
        update={
            "modo_de_execucao_do_modelo": "simulado",
            "modo_da_api_externa": "simulado",
            "modo_do_indice_vetorial": "amostra",
            "modo_de_verificacao_factual": "simulado",
        }
    )
    if configuracao.chave_de_api_langsmith is None:
        pytest.skip("LANGSMITH_API_KEY nao configurada no ambiente.")

    destino = tmp_path / "langsmith_isolado.json"
    try:
        relatorio = executar_avaliacao_remota_langsmith(
            configuracao=configuracao,
            casos=obter_conjunto_de_dados_de_referencia()[:2],
            caminho_saida=destino,
            prefixo_do_experimento="validacao-isolada-langsmith",
            nome_do_conjunto=(
                f"{NOME_BASE_DO_CONJUNTO_LANGSMITH}-{VERSAO_DO_CONJUNTO_DE_DADOS}-teste-integracao"
            ),
        )
    except LangSmithError as erro:
        chave = configuracao.chave_de_api_langsmith.get_secret_value()
        mensagem = str(erro).replace(chave, "[credencial oculta]")
        raise pytest.fail.Exception(mensagem, pytrace=False) from None
    assert relatorio["modo_de_execucao"] == "remoto_langsmith"
    assert relatorio["identificador_do_experimento_langsmith"]
    assert relatorio["metricas_agregadas"]["total_de_casos"] == 2
    assert destino.is_file()


@pytest.mark.unitario
@pytest.mark.parametrize("divergencia", [None, "conteudo", "quantidade"])
def test_dataset_versionado_e_reutilizado_apenas_com_conteudo_identico(
    divergencia: str | None,
) -> None:
    casos = obter_conjunto_de_dados_de_referencia()[:2]
    dataset = SimpleNamespace(id="dataset-existente")
    exemplos = [
        SimpleNamespace(inputs=entradas, outputs=saidas)
        for entradas, saidas in (caso.converter_para_exemplo_langsmith() for caso in casos)
    ]
    if divergencia == "conteudo":
        exemplos[0].outputs["coerencia_esperada"] = False
    if divergencia == "quantidade":
        exemplos.pop()
    # O cliente de leitura não oferece métodos de criação ou exclusão.
    cliente = SimpleNamespace(
        has_dataset=lambda **opcoes: True,
        read_dataset=lambda **opcoes: dataset,
        list_examples=lambda **opcoes: reversed(exemplos),
    )
    if divergencia is None:
        assert garantir_conjunto_no_langsmith(cliente, "dataset-versionado", casos) is dataset
    else:
        with pytest.raises(ErroDeConfiguracaoLangSmith, match="dataset imutavel"):
            garantir_conjunto_no_langsmith(cliente, "dataset-versionado", casos)


@pytest.mark.unitario
def test_experimento_remoto_impede_subconjunto_no_dataset_canonico() -> None:
    with pytest.raises(ErroDeConfiguracaoLangSmith, match="dataset diferente"):
        executar_avaliacao_remota_langsmith(
            configuracao=ConfiguracaoDoSistema(),
            casos=obter_conjunto_de_dados_de_referencia()[:2],
            cliente_langsmith=object(),
        )


@pytest.mark.unitario
def test_versoes_dos_conjuntos_e_contador_de_invocacoes() -> None:
    from avaliacao.avaliar_multiagente import CONJUNTO
    from avaliacao.executar_avaliacao_langsmith import ContadorDeInvocacoesDeModelo

    assert VERSAO_DO_CONJUNTO_DE_DADOS == "2.0.0"
    assert NOME_BASE_DO_CONJUNTO_LANGSMITH == "agente-bulas-referencia-v2"
    assert CONJUNTO == "bulas-supervisor-multiagente-v5"

    linha_base = Path("avaliacao/linha_de_base_langgraph.json")
    assert linha_base.is_file()

    contador = ContadorDeInvocacoesDeModelo()
    contador.on_chat_model_start({}, [])
    contador.on_chat_model_start({}, [])
    assert contador.total_de_invocacoes == 2
    contador.reiniciar()
    assert contador.total_de_invocacoes == 0


@pytest.mark.integracao_local
def test_montar_dependencias_para_avaliacao_exige_procedencia_no_pgvector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from avaliacao.executar_avaliacao_langsmith import montar_dependencias_para_avaliacao

    chamada: dict[str, object] = {}

    def construir_fake(_cfg, *, exigir_procedencia=False):
        chamada["exigir_procedencia"] = exigir_procedencia
        raise ValueError("procedencia estrita acionada")

    monkeypatch.setattr(
        "avaliacao.executar_avaliacao_langsmith.construir_buscador_pgvector",
        construir_fake,
    )
    cfg = ConfiguracaoDoSistema(
        backend_do_indice_vetorial="pgvector",
        supabase_url="https://supabase.invalid",
        supabase_acervo="integral-teste",
    )
    with pytest.raises(ValueError, match="procedencia estrita acionada"):
        montar_dependencias_para_avaliacao(
            cfg,
            tmp_path / "aval.sqlite3",
            modelo_de_linguagem=AdaptadorModeloSimulado(),
        )
    assert chamada["exigir_procedencia"] is True
