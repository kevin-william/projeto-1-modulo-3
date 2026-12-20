from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from langchain_core.messages import AIMessage, ToolMessage
from fonte.agente.orquestrador_de_conversa import OrquestradorDeConversa
from fonte.configuracao.contratos_de_dominio import (ClassificacaoFactual, EstadoDaConsulta, EvidenciaDocumental, OrigemDaEvidencia, ResultadoDeConsultaDeFonte, TipoDeMemoria)
from fonte.configuracao.configuracao_do_sistema import MODELO_PADRAO_DE_INFERENCIA_NATURAL, REVISAO_PADRAO_DE_INFERENCIA_NATURAL
from fonte.memoria.memoria_de_longo_prazo import MemoriaDeLongoPrazoSqlite
from fonte.memoria.repositorio_de_sessoes import RepositorioDeSessoesSqlite
from fonte.verificacao.verificador_factual import InferenciaPorModelo, VerificadorFactualPorInferencia
from testes.dubles.avaliacao_e_verificacao_de_teste import InferenciaDeterministicaDeTeste as InferenciaDeterministica
from fonte.verificacao.validador_de_coerencia import ValidadorDeCoerenciaLogica
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados
from testes.dubles.dubles_de_dominio import DubleDeRepositorioDeSessoes, DubleDeRepositorioDeMemoriaDeLongoPrazo, DubleDeGerenciadorDeJanelaDeContexto, DubleDeVerificadorFactual, DubleDeValidadorDeCoerencia


def evidencia(texto):
    return EvidenciaDocumental(identificador="fonte-1", referencia="bula", trecho_ou_dado=texto, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL)


@pytest.fixture
def inferencia_com_carregadores_simulados():
    def construir(tokenizador, logits):
        class ModeloSimulado:
            config = SimpleNamespace(id2label={0: "neutral", 1: "entailment", 2: "contradiction"})

            def eval(self):
                pass

            def __call__(self, *, input_ids):
                quantidade_de_janelas = logits.shape[0] if logits.ndim == 2 else 1
                assert input_ids.shape[0] == quantidade_de_janelas
                return SimpleNamespace(logits=logits)

        return InferenciaPorModelo(
            "modelo-simulado", "1",
            carregador_tokenizador=Mock(return_value=tokenizador),
            carregador_modelo=Mock(return_value=ModeloSimulado()),
        )

    return construir


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("logits", "classe_esperada"),
    [
        ([[12.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 10.0]], ClassificacaoFactual.SUSTENTACAO),
        ([[10.0, 0.0, 0.0], [0.0, 0.0, 5.0]], ClassificacaoFactual.CONTRADICAO),
        ([[3.0, 0.0, 0.0], [6.0, 0.0, 0.0]], ClassificacaoFactual.NEUTRALIDADE),
        ([[0.0, 4.0, 0.0], [0.0, 6.0, 0.0]], ClassificacaoFactual.SUSTENTACAO),
    ],
    ids=["prioriza-sustentacao", "prioriza-contradicao", "maxima-neutralidade", "maxima-sustentacao"],
)
def test_inferencia_por_modelo_agrega_janelas(logits, classe_esperada, inferencia_com_carregadores_simulados):
    logits = torch.tensor(logits)
    tokenizador = Mock(return_value={
        "input_ids": torch.ones((len(logits), 512), dtype=torch.long),
        "overflow_to_sample_mapping": torch.zeros(len(logits), dtype=torch.long),
    })
    estrategia = inferencia_com_carregadores_simulados(tokenizador, logits)

    classe, confianca = estrategia.classificar("Premissa extensa.", "Hipótese.")

    tokenizador.assert_called_once_with(
        "Premissa extensa.", "Hipótese.", truncation="only_first", max_length=512,
        stride=128, return_overflowing_tokens=True, padding=True, return_tensors="pt",
    )
    assert classe == classe_esperada
    assert confianca == pytest.approx(float(logits[1].softmax(dim=-1).max()))


@pytest.mark.unitario
def test_inferencia_por_modelo_recua_para_tokenizador_simplificado(inferencia_com_carregadores_simulados):
    def tokenizador(premissa, hipotese, *, truncation, max_length, return_tensors):
        assert (premissa, hipotese) == ("Premissa.", "Hipótese.")
        assert (truncation, max_length, return_tensors) == (True, 512, "pt")
        return {"input_ids": torch.ones((1, 16), dtype=torch.long)}

    logits = torch.tensor([0.0, 6.0, 0.0])
    estrategia = inferencia_com_carregadores_simulados(tokenizador, logits)

    classe, confianca = estrategia.classificar("Premissa.", "Hipótese.")

    assert classe == ClassificacaoFactual.SUSTENTACAO
    assert confianca == pytest.approx(float(logits.softmax(dim=-1)[1]))


@pytest.mark.unitario
@pytest.mark.parametrize("tokenizador_rapido", [False, True], ids=["value-error", "sem-espaco-para-stride"])
def test_inferencia_por_modelo_recua_para_hipotese_longa(
    tokenizador_rapido, inferencia_com_carregadores_simulados,
):
    hipotese = "palavra " * 520
    entrada = {"input_ids": torch.ones((1, 512), dtype=torch.long)}
    tokenizador = Mock(is_fast=tokenizador_rapido)
    tokenizador.tokenize.return_value = hipotese.split()
    tokenizador.num_special_tokens_to_add.return_value = 3
    if tokenizador_rapido:
        tokenizador.return_value = entrada
    else:
        tokenizador.side_effect = [ValueError("Hipótese longa demais."), entrada]
    estrategia = inferencia_com_carregadores_simulados(tokenizador, torch.tensor([[6.0, 0.0, 0.0]]))

    classe, confianca = estrategia.classificar("Premissa.", hipotese)

    assert tokenizador.call_count == (1 if tokenizador_rapido else 2)
    tokenizador.assert_called_with("Premissa.", hipotese, truncation=True, max_length=512, return_tensors="pt")
    assert classe == ClassificacaoFactual.NEUTRALIDADE
    assert confianca > 0.75


@pytest.mark.integracao_local
@pytest.mark.parametrize(
    ("premissa", "logits", "classe_esperada", "aprovado"),
    [
        (
            "O medicamento pode causar tontura.",
            [[0.0, 6.0, 0.0]],
            ClassificacaoFactual.SUSTENTACAO, True,
        ),
        (
            "Contexto " * 700 + "O medicamento pode causar tontura.",
            [[8.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 6.0, 0.0]],
            ClassificacaoFactual.SUSTENTACAO, True,
        ),
        (
            "Contexto " * 700 + "O medicamento não causa tontura.",
            [[8.0, 0.0, 0.0], [0.0, 0.0, 6.0]],
            ClassificacaoFactual.CONTRADICAO, False,
        ),
    ],
    ids=["premissa-curta", "sustentacao-na-terceira-janela", "contradicao-na-segunda-janela"],
)
def test_verificador_factual_integra_janelas_do_modelo(
    premissa, logits, classe_esperada, aprovado, inferencia_com_carregadores_simulados,
):
    afirmacao = "O medicamento pode causar tontura."
    fonte = evidencia(premissa)
    tokenizador = Mock(return_value={
        "input_ids": torch.ones((len(logits), 512), dtype=torch.long),
        "overflow_to_sample_mapping": torch.zeros(len(logits), dtype=torch.long),
    })
    estrategia = inferencia_com_carregadores_simulados(tokenizador, torch.tensor(logits))

    resultado = VerificadorFactualPorInferencia(estrategia, limiar=0.75).verificar(afirmacao, [fonte])

    assert tokenizador.call_count == 1
    assert tokenizador.call_args.args == (premissa, afirmacao)
    assert resultado.aprovado is aprovado
    assert resultado.classificacao_geral == classe_esperada
    verificacao = resultado.afirmacoes[0]
    assert verificacao.classificacao == classe_esperada
    assert verificacao.confianca > 0.75
    assert verificacao.identificadores_de_evidencia == [fonte.identificador]


def test_inferencia_deterministica_e_conflito():
    verificador = VerificadorFactualPorInferencia(InferenciaDeterministica())
    assert verificador.verificar("O medicamento causa sangramento.", [evidencia("O medicamento causa sangramento.")]).aprovado
    assert verificador.verificar("O medicamento causa sangramento.", [evidencia("O medicamento não causa sangramento.")]).classificacao_geral == ClassificacaoFactual.CONTRADICAO
    assert verificador.verificar("O medicamento causa sangramento.", [evidencia("O medicamento é oral.")]).classificacao_geral == ClassificacaoFactual.NEUTRALIDADE
    favoravel = evidencia("O medicamento causa sangramento.")
    contraria = evidencia("O medicamento não causa sangramento.").model_copy(update={
        "origem": OrigemDaEvidencia.API_EXTERNA_OPENFDA,
    })
    resultado = verificador.verificar("O medicamento causa sangramento.", [favoravel, contraria])
    assert not resultado.aprovado
    afirmacao = resultado.afirmacoes[0]
    assert afirmacao.classificacao == ClassificacaoFactual.CONTRADICAO
    assert afirmacao.justificativa == "Conflito entre fontes."
    assert [
        (item.classificacao, item.confianca, item.evidencia)
        for item in afirmacao.comparacoes_relevantes
    ] == [
        (ClassificacaoFactual.SUSTENTACAO, 1.0, favoravel),
        (ClassificacaoFactual.CONTRADICAO, 1.0, contraria),
    ]


def test_nli_prioriza_sustentacao_entre_trechos_da_mesma_origem():
    afirmacao = "A buspirona pode causar tontura."
    favoravel = evidencia(afirmacao)
    outro_topico = evidencia("A bula traz informações de armazenamento.")

    class InferenciaComFalsaContradicao(InferenciaDeterministica):
        def classificar(self, premissa, hipotese):
            assert hipotese == afirmacao
            if premissa == favoravel.trecho_ou_dado:
                return ClassificacaoFactual.SUSTENTACAO, 0.90
            return ClassificacaoFactual.CONTRADICAO, 0.99

    verificador = VerificadorFactualPorInferencia(InferenciaComFalsaContradicao())
    introducao = "## Reações adversas\n\nDe acordo com a bula do cloridrato de buspirona:\n---"
    resultado = verificador.verificar(f"{introducao}\n- {afirmacao}", [outro_topico, favoravel])
    assert resultado.aprovado
    assert [item.afirmacao for item in resultado.afirmacoes] == [afirmacao]
    assert len(resultado.afirmacoes[0].comparacoes_relevantes) == 2
    assert not verificador.verificar(introducao, [favoravel]).aprovado


@pytest.mark.parametrize("declaracao", [
    "O medicamento é contraindicado:",
    "## O medicamento é contraindicado",
    "De acordo com a bula, o medicamento é contraindicado:",
])
def test_nli_verifica_declaracao_em_formato_de_cabecalho(declaracao):
    verificador = VerificadorFactualPorInferencia(InferenciaDeterministica())
    resultado = verificador.verificar(
        f"{declaracao}\nO medicamento é oral.", [evidencia("O medicamento é oral.")]
    )
    assert not resultado.aprovado
    assert len(resultado.afirmacoes) == 2


def test_coerencia_detecta_negacao_e_risco():
    resultado = ValidadorDeCoerenciaLogica().validar("Não há interação. Existe risco grave de sangramento.", [])
    assert not resultado.coerente


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("premissa", "hipotese", "esperado"),
    [
        ("Nunca foi confirmado.", "Foi confirmado.", ClassificacaoFactual.CONTRADICAO),
        ("Foi confirmado.", "Nunca foi confirmado.", ClassificacaoFactual.CONTRADICAO),
        ("Nunca foi confirmado.", "Nunca foi confirmado.", ClassificacaoFactual.SUSTENTACAO),
        ("Foi confirmado. Nunca foi confirmado.", "Foi confirmado.", ClassificacaoFactual.CONTRADICAO),
        ("Foi confirmado em parte.", "Foi confirmado.", ClassificacaoFactual.NEUTRALIDADE),
    ],
)
def test_inferencia_deterministica_respeita_negacao_e_limites_da_frase(
    premissa: str, hipotese: str, esperado: ClassificacaoFactual
) -> None:
    assert InferenciaDeterministica().classificar(premissa, hipotese)[0] == esperado


@pytest.mark.unitario
@pytest.mark.parametrize(
    ("resposta", "coerente"),
    [
        ("Não há risco grave.", True),
        ("Sem risco grave. O relato segue em análise.", True),
        ("Não há interação e há risco grave de sangramento.", False),
        ("Não há interação, mas existe risco grave de sangramento.", False),
    ],
)
def test_coerencia_distingue_risco_negado_de_risco_afirmado(
    resposta: str, coerente: bool
) -> None:
    assert ValidadorDeCoerenciaLogica().validar(resposta, []).coerente is coerente


class AgenteComEvidencia:
    def __init__(self, incluir=True):
        self.incluir = incluir

    def invoke(self, entrada, config):
        resultado = ResultadoDeConsultaDeFonte(estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL, evidencias=[evidencia("O medicamento causa sangramento.")])
        mensagens = [ToolMessage(content=resultado.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="1")] if self.incluir else []
        return {"messages": [*mensagens, AIMessage(content="O medicamento causa sangramento.")]}


@pytest.mark.parametrize("classificacao, incluir, aprovado", [
    (ClassificacaoFactual.SUSTENTACAO, True, True),
    (ClassificacaoFactual.CONTRADICAO, True, False),
    (ClassificacaoFactual.NEUTRALIDADE, True, False),
    (ClassificacaoFactual.INDISPONIVEL, True, False),
    (ClassificacaoFactual.SUSTENTACAO, False, False),
])
def test_exibicao_e_promocao(classificacao, incluir, aprovado):
    sessoes, memoria = DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo()
    fluxo = OrquestradorDeConversa(sessoes, memoria, DubleDeGerenciadorDeJanelaDeContexto(), AgenteComEvidencia(incluir), verificador_factual=DubleDeVerificadorFactual(classificacao), validador_de_coerencia=DubleDeValidadorDeCoerencia())
    resposta = fluxo.conversar("perfil", "sessao", "1", "Pergunta")
    assert (resposta == "O medicamento causa sangramento.") == aprovado
    assert any(r.tipo == TipoDeMemoria.EPISODICA for r in memoria.registros) == aprovado
    assert sessoes.listar_mensagens("perfil", "sessao")[-1].conteudo == resposta


def test_verificador_indisponivel_tem_mensagem_distinta_sem_alegar_ausencia_de_risco():
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteComEvidencia(),
        verificador_factual=DubleDeVerificadorFactual(ClassificacaoFactual.INDISPONIVEL),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = fluxo.conversar("perfil", "sessao", "1", "Existe interação?")
    assert "verificador factual está indisponível" in resposta
    assert "não foi possível confirmar" in resposta
    assert "sem risco" not in resposta


def test_falha_de_inferencia_nao_expoe_detalhes_internos():
    class InferenciaComErro:
        nome = "teste"
        revisao = "sintetica"

        def classificar(self, premissa, hipotese):
            raise RuntimeError("caminho-privado-e-segredo-ficticio")

    resultado = VerificadorFactualPorInferencia(InferenciaComErro()).verificar(
        "Afirmação sintética.", [evidencia("Evidência sintética.")]
    )
    assert resultado.classificacao_geral == ClassificacaoFactual.INDISPONIVEL
    assert "RuntimeError" in resultado.motivo_de_limitacao
    assert "segredo-ficticio" not in resultado.motivo_de_limitacao


@pytest.mark.parametrize("pergunta", [
    "Busque bula sobre ansitec", "ansitec", "bula de ansitec",
    "Use a ferramenta buscar_trechos_de_bulas para consultar ansitec",
])
def test_agente_nao_pode_trocar_produto_solicitado_por_outro_no_faiss(pergunta):
    class AgenteQueTrocaProduto:
        def invoke(self, entrada, config):
            trecho = EvidenciaDocumental(
                identificador="trecho", referencia="FAISS | medicamento=outro produto | similaridade=0.990",
                trecho_ou_dado="Outro produto é indicado para condição sintética.",
                origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
            )
            resultado = ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
                origem=OrigemDaEvidencia.AMOSTRA_PORTATIL, evidencias=[trecho],
            )
            return {"messages": [ToolMessage(content=resultado.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="1"),
                                 AIMessage(content="Afirmação sintética.")]}

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteQueTrocaProduto(),
        verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = fluxo.conversar("perfil", "sessao", "1", pergunta)
    assert "não corresponde ao medicamento solicitado" in resposta


def test_ausencia_de_bula_nao_e_compensada_por_catalogo_generico():
    class AgenteComCatalogoGenerico:
        def invoke(self, entrada, config):
            ausencia = ResultadoDeConsultaDeFonte(estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL)
            item = EvidenciaDocumental(
                identificador="linha", referencia="SQLite",
                trecho_ou_dado='{"nome_padronizado":"varfarina"}', origem=OrigemDaEvidencia.CATALOGO_SQLITE,
            )
            generico = ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=OrigemDaEvidencia.CATALOGO_SQLITE,
                evidencias=[item],
            )
            return {"messages": [ToolMessage(content=ausencia.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="1"),
                                 ToolMessage(content=generico.model_dump_json(), name="consultar_dados_estruturados_de_medicamentos", tool_call_id="2"),
                                 AIMessage(content="Afirmação sintética.")]}

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteComCatalogoGenerico(),
        verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    assert "não foi encontrada bula pertinente" in fluxo.conversar("perfil", "sessao", "1", "Busque bula sobre ansitec")


@pytest.mark.parametrize(("nome_generico", "aprovado"), [
    ("BUSPIRONE HYDROCHLORIDE", True),
    ("QUETIAPINE FUMARATE", False),
])
def test_openfda_pertinente_pode_compensar_ausencia_no_faiss(nome_generico, aprovado):
    import httpx
    from fonte.ferramentas.ferramenta_api_externa import ClienteOpenFdaDrugLabel

    afirmacao = "A bula contém advertências sobre o produto."

    def responder(requisicao):
        assert 'generic_name:"buspirone"' in requisicao.url.params["search"]
        return httpx.Response(200, json={"results": [{
            "id": "rotulo-sintetico",
            "openfda": {"generic_name": [nome_generico]},
            "warnings": [afirmacao + " Buspirone hydrochloride."],
        }]})

    class AgenteComOpenFda:
        def invoke(self, entrada, config):
            ausencia = ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
            )
            with httpx.Client(transport=httpx.MockTransport(responder)) as http:
                dados = ClienteOpenFdaDrugLabel(cliente_http=http).consultar_bula("cloridrato de buspirona")
            referencia = dados.evidencias[0].referencia
            assert "termo=buspirone" in referencia
            assert f"generic_name={nome_generico}" in referencia
            return {"messages": [
                ToolMessage(content=ausencia.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="1"),
                ToolMessage(content=dados.model_dump_json(), name="consultar_bula_openfda", tool_call_id="2"),
                AIMessage(content=afirmacao),
            ]}

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteComOpenFda(),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = fluxo.conversar(
        "perfil", "sessao", "1",
        "Use a ferramenta consultar_bula_openfda para consultar informações sobre cloridrato de buspirona",
    )
    assert (resposta == afirmacao) is aprovado
    if not aprovado:
        assert "não foi encontrada bula pertinente" in resposta


def test_catalogo_generico_de_outro_produto_nao_confirma_a_consulta():
    class AgenteComCatalogo:
        def invoke(self, entrada, config):
            item = EvidenciaDocumental(identificador="linha", referencia="SQLite", trecho_ou_dado='{"nome_padronizado":"varfarina"}', origem=OrigemDaEvidencia.CATALOGO_SQLITE)
            dados = ResultadoDeConsultaDeFonte(estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=OrigemDaEvidencia.CATALOGO_SQLITE, evidencias=[item])
            return {"messages": [ToolMessage(content=dados.model_dump_json(), name="consultar_dados_estruturados_de_medicamentos", tool_call_id="1"), AIMessage(content="Afirmação sintética.")]}

    fluxo = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
                                   DubleDeGerenciadorDeJanelaDeContexto(), AgenteComCatalogo(),
                                   verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia())
    assert fluxo.conversar("perfil", "sessao", "1", "Busque informações sobre ansitec").startswith("Limitação:")


def test_ambiguidade_de_bulas_e_explicada_sem_confirmacao():
    class AgenteComBulasAmbiguas:
        def invoke(self, entrada, config):
            resultado = ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=OrigemDaEvidencia.AMOSTRA_PORTATIL,
                mensagem_de_diagnostico="O nome corresponde a mais de uma bula no índice.",
            )
            return {"messages": [ToolMessage(content=resultado.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="1"), AIMessage(content="Afirmação sintética.")]}

    fluxo = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
                                   DubleDeGerenciadorDeJanelaDeContexto(), AgenteComBulasAmbiguas(),
                                   verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia())
    assert "mais de uma bula" in fluxo.conversar("perfil", "sessao", "1", "Busque sobre nome sintetico")


@pytest.mark.integracao_local
@pytest.mark.parametrize("falhar_depois_de_gravar", [False, True])
def test_retentativa_repara_promocao_sem_executar_agente_novamente(
    tmp_path, falhar_depois_de_gravar
):
    class AgenteContabilizado(AgenteComEvidencia):
        chamadas = 0

        def invoke(self, entrada, config):
            self.chamadas += 1
            return super().invoke(entrada, config)

    class MemoriaComFalha(MemoriaDeLongoPrazoSqlite):
        def registrar_memoria(self, registro):
            if falhar_depois_de_gravar:
                super().registrar_memoria(registro)
            raise RuntimeError("falha simulada na promocao")

    banco = inicializar_banco_de_dados(tmp_path / "pendencias.sqlite3")
    agente = AgenteContabilizado()
    verificadores = {
        "verificador_factual": DubleDeVerificadorFactual(),
        "validador_de_coerencia": DubleDeValidadorDeCoerencia(),
    }
    sessoes = RepositorioDeSessoesSqlite(banco)
    fluxo = OrquestradorDeConversa(
        sessoes, MemoriaComFalha(banco), DubleDeGerenciadorDeJanelaDeContexto(), agente,
        **verificadores,
    )
    chave = ("perfil_sintetico_ana", "sessao", "1")
    consulta = "Pergunta de teste"
    with pytest.raises(RuntimeError, match="falha simulada"):
        fluxo.conversar(*chave, consulta)
    assert len(sessoes.buscar_turno(*chave)) == 2
    assert len(sessoes.listar_memorias_pendentes(*chave)) == 1

    sessoes = RepositorioDeSessoesSqlite(banco)
    memoria = MemoriaDeLongoPrazoSqlite(banco)
    retomado = OrquestradorDeConversa(
        sessoes, memoria, DubleDeGerenciadorDeJanelaDeContexto(), agente, **verificadores,
    )
    assert retomado.conversar(*chave, consulta) == sessoes.buscar_turno(*chave)[1].conteudo
    assert agente.chamadas == 1
    assert sessoes.listar_memorias_pendentes(*chave) == []
    episodios = [
        registro for registro in memoria.recuperar_memorias(chave[0], consulta, 10)
        if registro.tipo == TipoDeMemoria.EPISODICA
    ]
    assert len(episodios) == 1


@pytest.mark.integracao_real
@pytest.mark.nli_real
def test_modelo_nli_real_em_portugues():
    from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
    from fonte.verificacao.verificador_factual import construir_estrategia_nli_real

    configuracao = carregar_configuracao_do_sistema()
    estrategia = construir_estrategia_nli_real(configuracao, permitir_download=False)
    pares = [("A varfarina aumenta o risco de sangramento.", "A varfarina aumenta o risco de sangramento.", ClassificacaoFactual.SUSTENTACAO), ("A varfarina aumenta o risco de sangramento.", "A varfarina não aumenta o risco de sangramento.", ClassificacaoFactual.CONTRADICAO), ("A varfarina aumenta o risco de sangramento.", "A varfarina é fabricada no Brasil.", ClassificacaoFactual.NEUTRALIDADE)]
    for premissa, hipotese, esperado in pares:
        recebido, confianca = estrategia.classificar(premissa, hipotese)
        assert recebido == esperado, (premissa, hipotese, recebido, confianca)


@pytest.mark.integracao_local
def test_preflight_snapshot_nli_local_diagnostica_ausencia_sem_download(tmp_path) -> None:
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from fonte.verificacao.verificador_factual import (
        ErroDePreparacaoLocalDoModelo,
        construir_estrategia_nli_real,
        preflight_snapshot_nli_local,
    )

    cfg = ConfiguracaoDoSistema(diretorio_de_cache_de_modelos=tmp_path / "cache_vazio")
    with pytest.raises(ErroDePreparacaoLocalDoModelo, match="preparar_recursos_locais.py"):
        preflight_snapshot_nli_local(cfg)

    estrategia = construir_estrategia_nli_real(cfg)
    assert estrategia.permitir_download is False
    assert estrategia.diretorio_de_cache == tmp_path / "cache_vazio"


def test_falha_no_verificador_e_coerencia_reprovada_bloqueiam():
    class VerificadorComFalha:
        def verificar(self, resposta, evidencias):
            raise RuntimeError("falha")
    class CoerenciaReprovada:
        def validar(self, resposta, evidencias):
            from fonte.configuracao.contratos_de_dominio import ResultadoDeCoerenciaLogica
            return ResultadoDeCoerenciaLogica(coerente=False)
    for verificador, coerencia in [(VerificadorComFalha(), DubleDeValidadorDeCoerencia()), (DubleDeVerificadorFactual(), CoerenciaReprovada())]:
        memoria = DubleDeRepositorioDeMemoriaDeLongoPrazo()
        fluxo = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), memoria, DubleDeGerenciadorDeJanelaDeContexto(), AgenteComEvidencia(), verificador_factual=verificador, validador_de_coerencia=coerencia)
        assert "Limitação" in fluxo.conversar("perfil", "sessao", "1", "Pergunta")
        assert not memoria.registros


def test_agente_unico_executa_tres_fontes_no_mesmo_turno():
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react, construir_conjunto_de_ferramentas_do_agente
    from testes.dubles.dubles_de_dominio import DubleDeBuscadorVetorialDeBulas, DubleDeClienteApiExternaDeBulas, DubleDeClienteProtocoloInterno, DubleDeConsultorSqlSeguro
    class ModeloMultiplasFontes(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            if mensagens and mensagens[-1].type == "tool":
                return AIMessage(content="Trecho sintetico de bula.")
            return AIMessage(content="", tool_calls=[
                {"name": "buscar_trechos_de_bulas", "args": {"consulta": "varfarina"}, "id": "busca"},
                {"name": "consultar_dados_estruturados_de_medicamentos", "args": {"pergunta": "varfarina"}, "id": "sql"},
                {"name": "consultar_bula_openfda", "args": {"nome_do_medicamento": "varfarina"}, "id": "api"},
            ])
    modelo = ModeloMultiplasFontes()
    busca, api = DubleDeBuscadorVetorialDeBulas(), DubleDeClienteApiExternaDeBulas()
    ferramentas = construir_conjunto_de_ferramentas_do_agente(modelo, api, DubleDeClienteProtocoloInterno(), busca, DubleDeConsultorSqlSeguro())
    agente = construir_agente_react(modelo, ferramentas)
    memoria = DubleDeRepositorioDeMemoriaDeLongoPrazo()
    fluxo = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), memoria, DubleDeGerenciadorDeJanelaDeContexto(), agente, verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia())
    assert fluxo.conversar("perfil", "sessao", "1", "Consulte varfarina") == "Trecho sintetico de bula."
    assert busca.consultas_recebidas and api.medicamentos_consultados == ["varfarina"]
    assert any(item.tipo == TipoDeMemoria.EPISODICA for item in memoria.registros)


@pytest.mark.parametrize(("medicamento", "encontrado"), [
    ("cloridrato de buspirona", True), ("quetiapina", True), ("ansitec", False),
])
def test_pedido_explicito_faiss_preserva_consulta_e_deduplica_no_grafo(medicamento, encontrado):
    from langchain_core.tools import tool
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react
    from aplicacao_streamlit import AgenteObservavel, ObservadorDeTurnoDaInterface, VerificadorFactualObservavel

    chamadas = []
    texto = "A bula sintética contém uma advertência."
    metadado = "hemifumarato de quetiapina" if medicamento == "quetiapina" else medicamento

    @tool
    def buscar_trechos_de_bulas(consulta: str, quantidade_de_resultados: int = 4) -> str:
        """Retorna trechos sintéticos para verificar o escopo da busca."""
        chamadas.append(consulta)
        origem = OrigemDaEvidencia.ACERVO_INTEGRAL
        return ResultadoDeConsultaDeFonte(
            origem=origem,
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS if encontrado else EstadoDaConsulta.AUSENCIA_DE_DADOS,
            codigo_de_diagnostico=None if encontrado else "medicamento_ausente",
            evidencias=[EvidenciaDocumental(
                identificador="trecho", referencia=f"FAISS | medicamento={metadado}", trecho_ou_dado=texto, origem=origem,
            )] if encontrado else [],
        ).model_dump_json()

    class ModeloQueRepete(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            if not any(getattr(item, "tool_call_id", "") == "repetida" for item in mensagens):
                return AIMessage(content="", tool_calls=[{
                    "name": "buscar_trechos_de_bulas", "args": {"consulta": "outro produto"},
                    "id": "repetida",
                }])
            return AIMessage(content=texto)

    observador = ObservadorDeTurnoDaInterface()
    agente = construir_agente_react(ModeloQueRepete(), [buscar_trechos_de_bulas])
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteObservavel(agente, observador),
        verificador_factual=VerificadorFactualObservavel(
            VerificadorFactualPorInferencia(InferenciaDeterministica()), observador,
        ),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    pergunta = f"Use a ferramenta buscar_trechos_de_bulas sobre {medicamento}."
    resposta = fluxo.conversar("perfil", "sessao", "1", pergunta)
    assert chamadas == [pergunta]
    assert (resposta == texto) is encontrado
    primeira, segunda = observador.consolidar_inspecao(resposta).chamadas_de_ferramentas
    assert primeira.quantidade_selecionada == int(encontrado)
    if not encontrado:
        assert primeira.diagnostico == "medicamento_ausente"
    assert segunda.diagnostico == "consulta_reutilizada"


def test_afirmacoes_mistas_e_ausencia_de_verificador():
    verificador = VerificadorFactualPorInferencia(InferenciaDeterministica())
    resultado = verificador.verificar("O medicamento causa sangramento. O medicamento não causa tontura.", [evidencia("O medicamento causa sangramento."), evidencia("O medicamento causa tontura.")])
    assert len(resultado.afirmacoes) == 2
    assert resultado.classificacao_geral == ClassificacaoFactual.CONTRADICAO
    fluxo = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(), DubleDeGerenciadorDeJanelaDeContexto(), AgenteComEvidencia())
    assert "indisponível" in fluxo.conversar("perfil", "sessao", "1", "Pergunta")


def test_nli_expoe_neutralidade_e_comparacao_abaixo_do_limiar():
    from fonte.configuracao.contratos_de_dominio import ClassificacaoFactual

    class InferenciaComPontuacoes(InferenciaDeterministica):
        def classificar(self, premissa, hipotese):
            return (
                (ClassificacaoFactual.SUSTENTACAO, 0.62) if "teste" in premissa
                else (ClassificacaoFactual.NEUTRALIDADE, 0.94)
            )

    verificador = VerificadorFactualPorInferencia(InferenciaComPontuacoes())
    for texto, classe, esperada in [
        ("Documento sintético.", ClassificacaoFactual.NEUTRALIDADE, 0.94),
        ("Documento de teste.", ClassificacaoFactual.SUSTENTACAO, 0.62),
    ]:
        resultado = verificador.verificar("A resposta contém uma afirmação não confirmada.", [evidencia(texto)])
        item = resultado.afirmacoes[0]
        assert not resultado.aprovado and item.classificacao == ClassificacaoFactual.NEUTRALIDADE
        assert item.melhor_comparacao_sem_sustentacao.classificacao == classe
        assert item.melhor_comparacao_sem_sustentacao.confianca == esperada
        assert item.limiar_de_verificacao == 0.75


@pytest.mark.parametrize(("candidata", "parcial"), [
    ("A bula contém um aviso. O documento foi revisado.", True),
    ("A bula não contém um aviso. O documento foi revisado.", False),
])
def test_reformulacao_so_reavalia_afirmacao_ja_sustentada(candidata, parcial):
    class InferenciaContabilizada(InferenciaDeterministica):
        def __init__(self):
            self.hipoteses = []

        def classificar(self, premissa, hipotese):
            self.hipoteses.append(hipotese)
            return super().classificar(premissa, hipotese)

    nli = InferenciaContabilizada()
    trecho = evidencia("A bula contém um aviso.").model_copy(update={"referencia": "FAISS | medicamento=quetiapina"})
    resultado = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=trecho.origem, evidencias=[trecho],
    )

    class AgenteComResposta:
        def invoke(self, entrada, config):
            return {"messages": [
                ToolMessage(content=resultado.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="faiss"),
                AIMessage(content=candidata),
            ]}

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteComResposta(),
        verificador_factual=VerificadorFactualPorInferencia(nli),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = fluxo.conversar("perfil", "sessao", "1", "Use a ferramenta buscar_trechos_de_bulas sobre quetiapina.")
    if parcial:
        assert resposta.startswith("A bula contém um aviso.")
        assert "demais afirmações não tiveram sustentação" in resposta
        assert nli.hipoteses.count("A bula contém um aviso.") == 2
    else:
        assert "contradicao" in resposta
        assert len(nli.hipoteses) == 2


def test_resposta_a_pedido_de_bula_atribui_sustentacao_sqlite_ao_catalogo():
    import json

    texto = "O registro sintético descreve etoricoxibe e varfarina."
    dado = EvidenciaDocumental(
        identificador="registro", referencia="SQLite | consulta autorizada",
        trecho_ou_dado=json.dumps({"medicamento_origem": "etoricoxibe", "medicamento_destino": "varfarina"}),
        origem=OrigemDaEvidencia.CATALOGO_SQLITE,
    )
    resultado = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=dado.origem, evidencias=[dado],
    )

    class AgenteSoCatalogo:
        def invoke(self, entrada, config):
            return {"messages": [
                ToolMessage(content=resultado.model_dump_json(), name="consultar_dados_estruturados_de_medicamentos", tool_call_id="sql"),
                AIMessage(content="Segundo a bula, " + texto.lower()),
            ]}

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteSoCatalogo(),
        verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = fluxo.conversar("perfil", "sessao", "1",
        "Tenho alergia a dipirona. O que diz a bula sobre interação de etoricoxibe com varfarina?")
    assert resposta.startswith("Fonte da resposta: Catálogo estruturado (SQLite).")
    assert "Nenhum trecho direto de bula sustentou a resposta." in resposta
    assert "Segundo a bula" not in resposta


def test_pedido_explicito_ao_sqlite_exclui_protocolo_e_separa_os_efeitos():
    import json
    from langchain_core.tools import tool
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react

    chamadas = []
    registro = {
        "medicamento_origem": "varfarina", "medicamento_destino": "ibuprofeno",
        "nivel_de_gravidade": "grave",
        "resumo_clinico": "O uso concomitante de varfarina com ibuprofeno aumenta "
                          "o risco de sangramento e potencializa o efeito anticoagulante.",
    }

    @tool
    def consultar_dados_estruturados_de_medicamentos(
        pergunta: str, medicamento: str | None = None, outro_medicamento: str | None = None,
    ) -> str:
        """Consulta o cadastro sintético de interações."""
        assert {medicamento, outro_medicamento} == {"varfarina", "ibuprofeno"}
        chamadas.append("sqlite")
        dado = EvidenciaDocumental(
            identificador="linha-sql", referencia="SQLite", trecho_ou_dado=json.dumps(registro),
            origem=OrigemDaEvidencia.CATALOGO_SQLITE,
        )
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=dado.origem, evidencias=[dado],
        ).model_dump_json()

    @tool
    def consultar_protocolo_clinico_interno(medicamento_origem: str, medicamento_destino: str) -> str:
        """Consulta a regra interna, fora do escopo deste teste."""
        pytest.fail("Pedido exclusivo de SQLite abriu outra fonte.")

    class ModeloQueTentaOutraFonte(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            if not any(getattr(m, "tool_call_id", "") == "fora-do-escopo" for m in mensagens):
                return AIMessage(content="", tool_calls=[{
                    "name": "consultar_protocolo_clinico_interno", "id": "fora-do-escopo",
                    "args": {"medicamento_origem": "varfarina", "medicamento_destino": "ibuprofeno"},
                }])
            return AIMessage(content=registro["resumo_clinico"])

    class InferenciaPorFrase(InferenciaDeterministica):
        def classificar(self, premissa, hipotese):
            assert json.loads(premissa) == registro
            assert " e potencializa " not in hipotese
            chamadas.append(hipotese)
            return ClassificacaoFactual.SUSTENTACAO, 1.0

    agente = construir_agente_react(
        ModeloQueTentaOutraFonte(),
        [consultar_dados_estruturados_de_medicamentos, consultar_protocolo_clinico_interno],
    )
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), agente,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaPorFrase()),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    resposta = fluxo.conversar(
        "perfil", "sessao", "1",
        "Consulte na tabela do banco a interação registrada entre varfarina e ibuprofeno.",
    )
    assert chamadas == [
        "sqlite",
        "A interação entre varfarina e ibuprofeno está registrada no banco com gravidade classificada como grave.",
        "O uso concomitante de varfarina com ibuprofeno aumenta o risco de sangramento.",
        "O uso concomitante de varfarina com ibuprofeno potencializa o efeito anticoagulante.",
    ]
    assert resposta == " ".join(chamadas[1:])


@pytest.mark.unitario
@pytest.mark.parametrize(("consulta", "esperado"), [
    ("O que a bula do acervo diz sobre buspirona?", True),
    ("Compare as BULAS de omeprazol e clopidogrel.", True),
    ("Consulte no banco SQLite os dados da bula de varfarina.", False),
    ("Use consultar_dados_estruturados_de_medicamentos para obter a bula.", False),
    ("Consulte na openFDA a bula de varfarina.", False),
    ("Use consultar_bula_openfda para consultar a bula.", False),
    ("Consulte o protocolo clínico interno sobre a bula.", False),
    ("Use consultar_protocolo_clinico_interno em vez da bula.", False),
    ("O que diz o acervo sobre buspirona?", False),
    ("O que são bulastrings?", False),
])
def test_solicitou_bula_faiss_natural(consulta, esperado):
    from fonte.agente.consultas_documentais_do_turno import solicitou_bula_faiss_natural

    assert solicitou_bula_faiss_natural(consulta) is esperado


@pytest.mark.unitario
def test_programa_faiss_para_interacao_natural_antes_de_chamar_o_modelo():
    from langchain_core.tools import tool
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react

    chamadas = []
    trecho = "A bula sintética descreve um estudo com omeprazol e clopidogrel."

    @tool
    def buscar_trechos_de_bulas(consulta: str) -> str:
        """Retorna um trecho sintético da bula."""
        chamadas.append(consulta)
        dado = EvidenciaDocumental(
            identificador="bula-teste", referencia="FAISS | medicamento=omeprazol",
            trecho_ou_dado=trecho, origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        )
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=dado.origem, evidencias=[dado],
        ).model_dump_json()

    @tool
    def consultar_bula_openfda(nome_do_medicamento: str) -> str:
        """Representa outra fonte disponível para o modelo."""
        pytest.fail("O modelo deste teste não chama ferramentas.")

    class ModeloSemToolCalls(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            chamadas.append("modelo")
            assert [m.name for m in mensagens if isinstance(m, ToolMessage)] == ["buscar_trechos_de_bulas"]
            assert {f["function"]["name"] for f in opcoes["tools"]} == {
                "buscar_trechos_de_bulas", "consultar_bula_openfda",
            }
            assert any("uma afirmação independente por frase" in str(m.content) for m in mensagens)
            return AIMessage(content=trecho)

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        construir_agente_react(ModeloSemToolCalls(), [buscar_trechos_de_bulas, consultar_bula_openfda]),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )
    fluxo.conversar(
        "perfil", "sessao", "1",
        "O que a bula disponível no acervo diz sobre a interação de omeprazol com clopidogrel? "
        "Qual a origem dos trechos retornados?",
    )
    assert chamadas == ["O que diz a bula sobre interação de omeprazol com clopidogrel?", "modelo"]


@pytest.mark.parametrize("consulta", [
    "Use a ferramenta buscar_trechos_de_bulas sobre cloridrato de buspirona.",
    "O que a bula disponível no acervo diz sobre buspirona?",
], ids=["ferramenta-explicita", "pedido-natural"])
@pytest.mark.parametrize(("contradicao", "coerente"), [
    (False, True), (True, True), (False, False),
], ids=["neutra", "contraditoria", "incoerente"])
def test_busca_da_buspirona_recorre_a_frase_do_faiss_so_em_neutralidade(
    consulta, contradicao, coerente, monkeypatch,
):
    from fonte.agente import orquestrador_de_conversa

    selecionar_frase = Mock(wraps=orquestrador_de_conversa.selecionar_frase_da_bula)
    monkeypatch.setattr(orquestrador_de_conversa, "selecionar_frase_da_bula", selecionar_frase)
    trecho = "Em um estudo descrito na bula, a buspirona foi avaliada com um segundo medicamento."
    dado = EvidenciaDocumental(
        identificador="buspirona-1", referencia="FAISS | medicamento=cloridrato de buspirona",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        trecho_ou_dado=f"fim de outra frase. {trecho} Início de uma frase incompleta",
    )
    fonte = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS, origem=dado.origem, evidencias=[dado],
    )

    class AgenteComParafrase:
        def invoke(self, entrada, config):
            return {"messages": [
                ToolMessage(content=fonte.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="faiss"),
                AIMessage(content="A bula lista três interações e recomenda uma dose específica."),
            ]}

    class InferenciaDeTeste(InferenciaDeterministica):
        def classificar(self, premissa, hipotese):
            if contradicao:
                return ClassificacaoFactual.CONTRADICAO, 1.0
            return super().classificar(premissa, hipotese)

    class CoerenciaDeTeste(DubleDeValidadorDeCoerencia):
        def validar(self, resposta, evidencias):
            resultado = super().validar(resposta, evidencias)
            return resultado.model_copy(update={"coerente": coerente})

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), AgenteComParafrase(),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeTeste()),
        validador_de_coerencia=CoerenciaDeTeste(),
    )
    resposta = fluxo.conversar("perfil", "sessao", "1", consulta)
    if contradicao or not coerente:
        selecionar_frase.assert_not_called()
        bloqueio_esperado = "contradicao" if contradicao else "coerência: reprovada"
        assert resposta.startswith("Limitação:") and bloqueio_esperado in resposta
    else:
        selecionar_frase.assert_called_once()
        assert resposta.startswith(trecho) and "dose específica" not in resposta


def test_fonte_indisponivel_impede_aprovacao_mesmo_com_outra_fonte():
    class AgenteComFalhaDeFonte(AgenteComEvidencia):
        def invoke(self, entrada, config):
            resultado = super().invoke(entrada, config)
            indisponivel = ResultadoDeConsultaDeFonte(estado=EstadoDaConsulta.INDISPONIVEL, origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA)
            resultado["messages"].insert(1, ToolMessage(content=indisponivel.model_dump_json(), name="consultar_bula_openfda", tool_call_id="2"))
            return resultado
    memoria = DubleDeRepositorioDeMemoriaDeLongoPrazo()
    fluxo = OrquestradorDeConversa(DubleDeRepositorioDeSessoes(), memoria, DubleDeGerenciadorDeJanelaDeContexto(), AgenteComFalhaDeFonte(), verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia())
    assert "indisponível" in fluxo.conversar("perfil", "sessao", "1", "Pergunta")
    assert not memoria.registros


@pytest.mark.unitario
def test_verificacao_diferencia_sem_trecho_do_par_de_ausencia_de_bula() -> None:
    from fonte.configuracao.contratos_de_dominio import DiagnosticoDaConsulta

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        object(),
        verificador_factual=DubleDeVerificadorFactual(),
        validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )

    sem_par = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        evidencias=[],
        codigo_de_diagnostico=DiagnosticoDaConsulta.SEM_TRECHO_DO_PAR,
        mensagem_de_diagnostico="Nenhum trecho pertinente foi encontrado no índice (integral).",
    )
    texto, aprovado, origem, selecionadas = fluxo._verificar_resposta_detalhada(
        "Sem resposta confirmada.",
        [ToolMessage(content=sem_par.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="f1")],
        consulta_original="O que diz a bula sobre interação de etoricoxibe com paracetamol?",
    )
    assert not aprovado
    assert origem == ""
    assert selecionadas == []
    assert texto.startswith("Limitação:")
    assert "mencionou os dois medicamentos solicitados" in texto
    assert "não indica ausência de interação" in texto

    ausente = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        evidencias=[],
        codigo_de_diagnostico=DiagnosticoDaConsulta.MEDICAMENTO_AUSENTE,
        mensagem_de_diagnostico="Não foi possível identificar com segurança o medicamento solicitado no índice.",
    )
    texto_ausente, aprovado_ausente, _, _ = fluxo._verificar_resposta_detalhada(
        "Sem resposta confirmada.",
        [ToolMessage(content=ausente.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="f2")],
        consulta_original="O que diz a bula sobre ansitec?",
    )
    assert not aprovado_ausente
    assert texto_ausente == (
        "Limitação: não foi encontrada bula pertinente no índice configurado para a consulta. "
        "Confira o nome ou consulte outra fonte."
    )

    ambiguo = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        evidencias=[],
        codigo_de_diagnostico=DiagnosticoDaConsulta.ESCOPO_NAO_RESOLVIDO,
        mensagem_de_diagnostico="O nome corresponde a mais de uma bula no índice.",
    )
    texto_ambiguo, aprovado_ambiguo, _, _ = fluxo._verificar_resposta_detalhada(
        "Sem resposta confirmada.",
        [ToolMessage(content=ambiguo.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="f3")],
        consulta_original="O que diz a bula sobre produto?",
    )
    assert not aprovado_ambiguo
    assert "mais de uma bula no índice" in texto_ambiguo


@pytest.mark.integracao_local
def test_fluxo_integrado_consulta_multifrase_interacao_e_medicamento_unico(monkeypatch, tmp_path) -> None:
    import numpy as np
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react
    from fonte.ferramentas.ferramenta_busca_vetorial import (
        BuscadorVetorialFaiss,
        construir_ferramenta_busca_vetorial,
    )

    consultas_recebidas_pelo_faiss: list[str] = []

    class Indice:
        ntotal = 2

        def search(self, vetor, quantidade):
            return (
                np.array([[0.92, 0.81]], dtype="float32")[:, :quantidade],
                np.array([[0, 1]])[:, :quantidade],
            )

    class Vetorizador:
        def embed_query(self, consulta):
            consultas_recebidas_pelo_faiss.append(consulta)
            return [0.0] * 1024

    texto_interacao = (
        "Em individuos estabilizados sob tratamento cronico com a varfarina, "
        "a administracao de etoricoxibe aumentou o tempo de protrombina."
    )
    trechos = [
        {
            "nome_arquivo": "105831002_etoricoxibe_profissional.txt",
            "medicamento_normalizado": "etoricoxibe",
            "texto": texto_interacao,
            "posicao_faiss": 0,
            "id_bula": "105831002",
        },
        {
            "nome_arquivo": "999_dipirona.txt",
            "medicamento_normalizado": "dipirona",
            "texto": "Trecho de dipirona sem relacao com etoricoxibe.",
            "posicao_faiss": 1,
            "id_bula": "999",
        },
    ]
    monkeypatch.setattr(BuscadorVetorialFaiss, "_carregar_e_validar", lambda self: (Indice(), trechos))
    buscador = BuscadorVetorialFaiss(tmp_path, vetorizador=Vetorizador())
    ferramenta_faiss = construir_ferramenta_busca_vetorial(buscador)

    class ModeloQueConsultaFaiss(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            if not any(getattr(m, "type", None) == "tool" for m in mensagens):
                ultima_humana = next(
                    (m.content for m in reversed(mensagens) if getattr(m, "type", None) == "human"),
                    "",
                )
                consulta_ferramenta = (
                    "etoricoxibe varfarina"
                    if "varfarina" in str(ultima_humana).lower()
                    else str(ultima_humana)
                )
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "buscar_trechos_de_bulas",
                            "id": "call-faiss-1",
                            "args": {"consulta": consulta_ferramenta},
                        }
                    ],
                )
            return AIMessage(content=texto_interacao)

    agente = construir_agente_react(ModeloQueConsultaFaiss(), [ferramenta_faiss])
    sessoes = DubleDeRepositorioDeSessoes()
    memorias = DubleDeRepositorioDeMemoriaDeLongoPrazo()
    fluxo = OrquestradorDeConversa(
        sessoes,
        memorias,
        DubleDeGerenciadorDeJanelaDeContexto(),
        agente,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )

    resposta_interacao = fluxo.conversar(
        "perfil",
        "sessao",
        "turno-interacao",
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com varfarina? "
        "Cite a origem dos trechos encontrados.",
    )
    assert resposta_interacao.startswith(texto_interacao)
    assert "Origem dos trechos encontrados:" in resposta_interacao
    assert "105831002_etoricoxibe_profissional.txt" in resposta_interacao
    assert consultas_recebidas_pelo_faiss[-1] == "O que diz a bula sobre interação de etoricoxibe com varfarina?"

    resposta_unico = fluxo.conversar(
        "perfil",
        "sessao",
        "turno-unico",
        "O que a bula disponível no acervo diz sobre etoricoxibe? Cite a origem dos trechos encontrados.",
    )
    assert resposta_unico.startswith(texto_interacao)
    assert "Origem dos trechos encontrados:" in resposta_unico
    assert "105831002_etoricoxibe_profissional.txt" in resposta_unico


@pytest.mark.integracao_local
@pytest.mark.parametrize(("medicamento", "classificacao"), [
    ("omeprazol", ClassificacaoFactual.SUSTENTACAO),
    ("omeprazol", ClassificacaoFactual.NEUTRALIDADE),
    ("buspirona", ClassificacaoFactual.NEUTRALIDADE),
    ("buspirona", ClassificacaoFactual.CONTRADICAO),
], ids=["interacao-aprovada", "interacao-neutra", "bula-neutra", "bula-contraditoria"])
def test_fluxo_natural_com_faiss_sintetico_e_modelo_sem_tool_calls(
    medicamento, classificacao, monkeypatch, tmp_path,
):
    import numpy as np
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react
    from fonte.ferramentas.ferramenta_busca_vetorial import (
        BuscadorVetorialFaiss,
        construir_ferramenta_busca_vetorial,
    )

    if medicamento == "omeprazol":
        consulta = (
            "O que a bula disponível no acervo diz sobre a interação de omeprazol com clopidogrel? "
            "Qual a origem dos trechos retornados?"
        )
        consulta_faiss = "O que diz a bula sobre interação de omeprazol com clopidogrel?"
        trecho = "A bula sintética descreve um estudo de uso concomitante de omeprazol com clopidogrel."
        resumo = "O estudo de omeprazol com clopidogrel avaliou três desfechos e recomendou uma dose."
    else:
        consulta = "O que a bula disponível no acervo diz sobre buspirona? Cite a origem dos trechos encontrados."
        consulta_faiss = consulta
        trecho = "Em um estudo descrito na bula sintética, a buspirona foi avaliada com um segundo medicamento."
        resumo = "A bula de buspirona lista três interações e recomenda uma dose específica."

    arquivo = f"bula_sintetica_{medicamento}.txt"
    metadados = [{
        "nome_arquivo": arquivo, "medicamento_normalizado": medicamento, "texto": trecho,
        "posicao_faiss": 0, "id_bula": "bula-teste",
    }]
    eventos = []

    class IndiceSintetico:
        ntotal = 1

        def search(self, vetor, quantidade):
            return np.array([[0.92]], dtype="float32"), np.array([[0]])

    class Vetorizador:
        def embed_query(self, pergunta):
            eventos.append(("faiss", pergunta))
            return [0.0] * 1024

    class ModeloSemToolCalls(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            eventos.append(("modelo", [m.name for m in mensagens if isinstance(m, ToolMessage)]))
            return AIMessage(content=trecho if classificacao == ClassificacaoFactual.SUSTENTACAO else resumo)

    class InferenciaDeTeste(InferenciaDeterministica):
        def classificar(self, premissa, hipotese):
            if hipotese == resumo:
                return classificacao, 1.0
            return super().classificar(premissa, hipotese)

    monkeypatch.setattr(
        BuscadorVetorialFaiss, "_carregar_e_validar", lambda self: (IndiceSintetico(), metadados),
    )
    buscador = BuscadorVetorialFaiss(tmp_path, vetorizador=Vetorizador())
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        construir_agente_react(ModeloSemToolCalls(), [construir_ferramenta_busca_vetorial(buscador)]),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeTeste()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )

    resposta = fluxo.conversar("perfil", "sessao", "1", consulta)

    assert eventos == [("faiss", consulta_faiss), ("modelo", ["buscar_trechos_de_bulas"])]
    if classificacao == ClassificacaoFactual.SUSTENTACAO or (
        medicamento == "buspirona" and classificacao == ClassificacaoFactual.NEUTRALIDADE
    ):
        assert resposta.startswith(trecho)
        assert resumo not in resposta
        assert "Origem dos trechos encontrados:" in resposta
        assert arquivo in resposta and "bula-teste" in resposta
    else:
        assert resposta.startswith("Limitação:")
        assert classificacao.value in resposta
        assert "Origem dos trechos encontrados:" not in resposta


@pytest.mark.integracao_local
@pytest.mark.parametrize(("consulta", "fonte_solicitada", "argumentos"), [
    (
        "Consulte no banco SQLite a interação entre varfarina e ibuprofeno.",
        "consultar_dados_estruturados_de_medicamentos", None,
    ),
    (
        "Consulte na openFDA a bula de varfarina.",
        "consultar_bula_openfda", {"nome_do_medicamento": "varfarina"},
    ),
    (
        "Consulte o protocolo clínico interno sobre a interação de varfarina com ibuprofeno. A dúvida veio da bula.",
        "consultar_protocolo_clinico_interno",
        {"medicamento_origem": "varfarina", "medicamento_destino": "ibuprofeno"},
    ),
], ids=["sqlite", "openfda", "protocolo-interno"])
def test_fluxo_documental_preserva_a_fonte_explicita(consulta, fonte_solicitada, argumentos):
    from langchain_core.tools import tool
    from testes.dubles.adaptador_de_teste import AdaptadorModeloSimulado
    from fonte.agente.construtor_do_agente import construir_agente_react

    eventos = []

    def registrar_consulta(nome, origem):
        eventos.append(nome)
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.AUSENCIA_DE_DADOS, origem=origem,
        ).model_dump_json()

    @tool
    def buscar_trechos_de_bulas(consulta: str) -> str:
        """Representa o FAISS, disponível no agente."""
        pytest.fail("O pedido explícito de outra fonte disparou o FAISS.")

    @tool
    def consultar_dados_estruturados_de_medicamentos(
        pergunta: str, medicamento: str | None = None, outro_medicamento: str | None = None,
    ) -> str:
        """Consulta um catálogo SQLite sintético."""
        assert pergunta == consulta
        assert (medicamento, outro_medicamento) == ("varfarina", "ibuprofeno")
        return registrar_consulta("consultar_dados_estruturados_de_medicamentos", OrigemDaEvidencia.CATALOGO_SQLITE)

    @tool
    def consultar_bula_openfda(nome_do_medicamento: str) -> str:
        """Consulta uma bula sintética da openFDA."""
        assert nome_do_medicamento == "varfarina"
        return registrar_consulta("consultar_bula_openfda", OrigemDaEvidencia.API_EXTERNA_OPENFDA)

    @tool
    def consultar_protocolo_clinico_interno(medicamento_origem: str, medicamento_destino: str) -> str:
        """Consulta um protocolo interno sintético."""
        assert (medicamento_origem, medicamento_destino) == ("varfarina", "ibuprofeno")
        return registrar_consulta("consultar_protocolo_clinico_interno", OrigemDaEvidencia.REGRA_INTERNA)

    class ModeloQueConsultaFonteExplicita(AdaptadorModeloSimulado):
        def _gerar_mensagem(self, mensagens, **opcoes):
            fontes_consultadas = [m.name for m in mensagens if isinstance(m, ToolMessage)]
            eventos.append("modelo")
            if argumentos is not None and not fontes_consultadas:
                return AIMessage(content="", tool_calls=[{
                    "name": fonte_solicitada, "args": argumentos, "id": "fonte-explicita",
                }])
            assert fontes_consultadas == [fonte_solicitada]
            return AIMessage(content="A fonte consultada não retornou dados.")

    agente = construir_agente_react(ModeloQueConsultaFonteExplicita(), [
        buscar_trechos_de_bulas, consultar_dados_estruturados_de_medicamentos,
        consultar_bula_openfda, consultar_protocolo_clinico_interno,
    ])
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(), DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(), agente,
        verificador_factual=DubleDeVerificadorFactual(), validador_de_coerencia=DubleDeValidadorDeCoerencia(),
    )

    fluxo.conversar("perfil", "sessao", "1", consulta)

    assert eventos == (
        [fonte_solicitada, "modelo"] if argumentos is None else ["modelo", fonte_solicitada, "modelo"]
    )


@pytest.mark.unitario
def test_solicitou_origem_dos_trechos_e_formatar_bloco_de_proveniencia() -> None:
    from fonte.agente.respostas_documentais import (
        formatar_bloco_de_proveniencia,
        solicitou_origem_dos_trechos,
    )

    assert solicitou_origem_dos_trechos(
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com varfarina? "
        "Cite a origem dos trechos encontrados."
    )
    assert solicitou_origem_dos_trechos("Informe as fontes da resposta.")
    assert solicitou_origem_dos_trechos("Qual a origem dos trechos retornados?")
    assert solicitou_origem_dos_trechos("De onde vieram os trechos citados?")
    assert not solicitou_origem_dos_trechos(
        "O que a bula diz sobre a interação de etoricoxibe com varfarina?"
    )
    assert not solicitou_origem_dos_trechos("Posso tomar dipirona com ibuprofeno?")

    ev1 = EvidenciaDocumental(
        identificador="id-1",
        referencia=r"FAISS (acervo integral) | C:\segredo\pasta\100290226_etoricoxibe_profissional.txt | id_bula=100290226",
        trecho_ou_dado="Trecho 1.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    ev2 = EvidenciaDocumental(
        identificador="id-2",
        referencia=r"FAISS (acervo integral) | C:\segredo\pasta\100290226_etoricoxibe_profissional.txt | id_bula=100290226",
        trecho_ou_dado="Trecho duplicado.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    ev3 = EvidenciaDocumental(
        identificador="id-3",
        referencia="FAISS (acervo integral) | /home/user/102351392_etoricoxibe_profissional.txt | id_bula=102351392",
        trecho_ou_dado="Trecho 3.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )

    bloco = formatar_bloco_de_proveniencia([ev1, ev2, ev3])
    assert bloco.startswith("Origem dos trechos encontrados:\n")
    linhas = bloco.splitlines()
    assert len(linhas) == 3
    assert "C:\\segredo" not in bloco
    assert "/home/user" not in bloco
    assert "100290226_etoricoxibe_profissional.txt" in linhas[1]
    assert "102351392_etoricoxibe_profissional.txt" in linhas[2]
    assert formatar_bloco_de_proveniencia([]) == ""


@pytest.mark.unitario
@pytest.mark.parametrize("contraditoria", [False, True], ids=["sustentada", "contraditoria"])
def test_orquestrador_orienta_nomear_o_par_em_cada_frase_e_mantem_bloqueio(contraditoria):
    primeira = "O estudo simulado de 5 dias mediu um marcador na interação entre etoricoxibe e varfarina."
    segunda = "O estudo simulado de 30 dias registrou a interação entre etoricoxibe e varfarina."
    fonte = evidencia(f"{primeira} {segunda}").model_copy(update={
        "referencia": "FAISS (amostra portátil) | bula_sintetica.txt | medicamento=etoricoxibe",
    })
    resultado_faiss = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
        origem=fonte.origem,
        evidencias=[fonte],
    )
    segunda_candidata = segunda.replace("registrou", "não registrou") if contraditoria else segunda
    resposta_candidata = f"{primeira} {segunda_candidata}"
    agente = Mock()
    agente.invoke.return_value = {"messages": [
        ToolMessage(
            content=resultado_faiss.model_dump_json(),
            name="buscar_trechos_de_bulas",
            tool_call_id="f1",
        ),
        AIMessage(content=resposta_candidata),
    ]}
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        agente,
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )

    resposta = fluxo.conversar(
        "perfil", "sessao", "turno",
        "O que a bula diz sobre a interação de etoricoxibe com varfarina?",
    )

    mensagens = agente.invoke.call_args.args[0]["messages"]
    assert any(
        mensagem.type == "system"
        and "Nomeie os dois medicamentos em cada frase sobre a interação" in mensagem.content
        and "essa interação" in mensagem.content
        and "Use uma afirmação por estudo, em frases separadas" in mensagem.content
        and "Transcreva a recomendação da bula em frase própria" in mensagem.content
        for mensagem in mensagens
    )
    if contraditoria:
        assert resposta.startswith("Limitação:")
        assert "verificação factual: contradicao" in resposta
        assert primeira not in resposta
    else:
        assert resposta_candidata in resposta


@pytest.mark.unitario
def test_orquestrador_orienta_separacao_e_anexa_proveniencia_somente_apos_aprovacao() -> None:
    mensagens_recebidas = []
    ev_sustentadora = EvidenciaDocumental(
        identificador="ev-1",
        referencia="FAISS (acervo integral) | 100290226_etoricoxibe_profissional.txt | medicamento=etoricoxibe | id_bula=100290226",
        trecho_ou_dado="O etoricoxibe aumentou o tempo de protrombina em uso com varfarina.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    ev_nao_usada = EvidenciaDocumental(
        identificador="ev-2",
        referencia="FAISS (acervo integral) | 999_etoricoxibe_profissional.txt | medicamento=etoricoxibe | id_bula=999",
        trecho_ou_dado="Texto sobre varfarina sem sustentar a frase.",
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    resultado_faiss = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        evidencias=[ev_sustentadora, ev_nao_usada],
    )

    class AgenteEspiao:
        def __init__(self, resposta_texto: str) -> None:
            self._resposta_texto = resposta_texto

        def invoke(self, entrada, config):
            mensagens_recebidas.append(entrada["messages"])
            return {
                "messages": [
                    ToolMessage(
                        content=resultado_faiss.model_dump_json(),
                        name="buscar_trechos_de_bulas",
                        tool_call_id="f-1",
                    ),
                    AIMessage(content=self._resposta_texto),
                ]
            }

    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        AgenteEspiao("O etoricoxibe aumentou o tempo de protrombina em uso com varfarina."),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )
    resposta = fluxo.conversar(
        "perfil",
        "sessao",
        "t1",
        "O que a bula diz sobre a interação de etoricoxibe com varfarina? Cite a origem dos trechos encontrados.",
    )
    assert any(
        getattr(m, "type", None) == "system" and "origem dos trechos" in str(m.content).lower()
        for m in mensagens_recebidas[0]
    )
    assert "Origem dos trechos encontrados:" in resposta
    assert "100290226_etoricoxibe_profissional.txt" in resposta
    assert "999_etoricoxibe_profissional.txt" not in resposta

    # Sem pedido de origem, não anexa o bloco
    resposta_sem_pedido = fluxo.conversar(
        "perfil",
        "sessao",
        "t2",
        "O que a bula diz sobre a interação de etoricoxibe com varfarina?",
    )
    assert "Origem dos trechos encontrados:" not in resposta_sem_pedido

    # Resposta bloqueada não recebe bloco de proveniência
    fluxo_bloqueado = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        AgenteEspiao("Afirmacao sem suporte na bula."),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )
    resposta_bloqueada = fluxo_bloqueado.conversar(
        "perfil",
        "sessao",
        "t3",
        "O que a bula diz sobre a interação de etoricoxibe com varfarina? Cite a origem dos trechos encontrados.",
    )
    assert resposta_bloqueada.startswith("Limitação:")
    assert "Origem dos trechos encontrados:" not in resposta_bloqueada


@pytest.mark.unitario
def test_recompoe_resposta_quando_apenas_frase_de_proveniencia_da_neutralidade() -> None:
    from fonte.agente.respostas_documentais import eh_frase_puramente_de_proveniencia_ou_busca

    frase_proveniencia_real = (
        "Os trechos vêm do acervo integral de bulas profissionais de etoricoxibe (FAISS), "
        "nos arquivos 105831002, 100290226 e 102351392; a openFDA não retornou registro para o produto."
    )
    assert eh_frase_puramente_de_proveniencia_ou_busca(frase_proveniencia_real)
    assert not eh_frase_puramente_de_proveniencia_ou_busca(
        "Segundo o FAISS, é seguro tomar 120 mg sem risco."
    )
    assert not eh_frase_puramente_de_proveniencia_ou_busca(
        "O medicamento deve ser administrado pela manhã."
    )

    frase_clinica = "O etoricoxibe aumentou o tempo de protrombina em uso com varfarina."
    ev = EvidenciaDocumental(
        identificador="ev-1",
        referencia="FAISS (acervo integral) | 102351392_etoricoxibe_profissional.txt | medicamento=etoricoxibe | id_bula=102351392",
        trecho_ou_dado=frase_clinica,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    fluxo = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        object(),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )

    texto, aprovado, _ = fluxo._verificar_resposta_com_evidencias(
        f"{frase_clinica} {frase_proveniencia_real}",
        [ev],
        pediu_origem=True,
    )
    assert aprovado
    assert texto.startswith(frase_clinica)
    assert frase_proveniencia_real not in texto
    assert "Origem dos trechos encontrados:" in texto
    assert "102351392_etoricoxibe_profissional.txt" in texto

    # Frase clínica neutra adicional continua bloqueando
    texto_bloqueado, aprovado_bloqueado, _ = fluxo._verificar_resposta_com_evidencias(
        f"{frase_clinica} A dose recomendada e de 300 mg ao dia.",
        [ev],
        pediu_origem=True,
    )
    assert not aprovado_bloqueado
    assert texto_bloqueado.startswith("Limitação:")


@pytest.mark.integracao_local
def test_fluxo_integrado_cenario_real_proveniencia_e_anti_afrouxamento() -> None:
    frase_clinica = (
        "O etoricoxibe aumentou o tempo de protrombina em pacientes em uso de varfarina."
    )
    frase_proveniencia = (
        "Os trechos vêm do acervo integral de bulas profissionais de etoricoxibe (FAISS), "
        "nos arquivos 105831002, 100290226 e 102351392; a openFDA não retornou registro para o produto."
    )
    ev = EvidenciaDocumental(
        identificador="jv43_1",
        referencia="FAISS (acervo integral) | 102351392_etoricoxibe_profissional.txt | medicamento=etoricoxibe | id_bula=102351392",
        trecho_ou_dado=frase_clinica,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
    )
    resultado_faiss = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
        origem=OrigemDaEvidencia.ACERVO_INTEGRAL,
        evidencias=[ev],
    )
    resultado_openfda = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
        origem=OrigemDaEvidencia.API_EXTERNA_OPENFDA,
        evidencias=[],
    )

    class AgenteComResposta:
        def __init__(self, conteudo: str) -> None:
            self._conteudo = conteudo

        def invoke(self, entrada, config):
            return {
                "messages": [
                    ToolMessage(content=resultado_faiss.model_dump_json(), name="buscar_trechos_de_bulas", tool_call_id="f1"),
                    ToolMessage(content=resultado_openfda.model_dump_json(), name="consultar_bula_openfda", tool_call_id="o1"),
                    AIMessage(content=self._conteudo),
                ]
            }

    consulta = (
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com varfarina? "
        "Cite a origem dos trechos encontrados."
    )
    fluxo_ok = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        AgenteComResposta(f"{frase_clinica} {frase_proveniencia}"),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )
    resposta_ok = fluxo_ok.conversar("perfil", "sessao", "turno-ok", consulta)
    assert resposta_ok.startswith(frase_clinica)
    assert frase_proveniencia not in resposta_ok
    assert "Origem dos trechos encontrados:" in resposta_ok
    assert "102351392_etoricoxibe_profissional.txt" in resposta_ok

    # Contradicao clinica + frase de proveniencia continua bloqueada
    fluxo_contradicao = OrquestradorDeConversa(
        DubleDeRepositorioDeSessoes(),
        DubleDeRepositorioDeMemoriaDeLongoPrazo(),
        DubleDeGerenciadorDeJanelaDeContexto(),
        AgenteComResposta(
            "O etoricoxibe não aumentou o tempo de protrombina em pacientes em uso de varfarina. "
            + frase_proveniencia
        ),
        verificador_factual=VerificadorFactualPorInferencia(InferenciaDeterministica()),
        validador_de_coerencia=ValidadorDeCoerenciaLogica(),
    )
    resposta_contradicao = fluxo_contradicao.conversar("perfil", "sessao", "turno-contra", consulta)
    assert resposta_contradicao.startswith("Limitação:")
    assert "contradicao" in resposta_contradicao


@pytest.mark.unitario
def test_janelas_de_sentencas_no_verificador_nli() -> None:
    from types import SimpleNamespace
    import torch
    from fonte.verificacao.verificador_factual import _gerar_janelas_de_sentencas

    curta = "Frase um. Frase dois. Frase tres."
    assert _gerar_janelas_de_sentencas(curta) == [curta]

    longa = "Um. Dois. Tres. Quatro. Cinco. Seis."
    assert _gerar_janelas_de_sentencas(longa) == [
        "Um. Dois. Tres.",
        "Tres. Quatro. Cinco.",
        "Quatro. Cinco. Seis.",
    ]

    janelas_recebidas: list[str] = []

    class TokenizadorSimples:
        def __call__(self, premissa, hipotese, **kwargs):
            janelas_recebidas.append(premissa)
            return {"texto_janela": premissa}

    class ModeloSimples:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})

        def eval(self):
            return self

        def __call__(self, texto_janela):
            if "Quatro." in texto_janela and "Cinco." in texto_janela:
                return SimpleNamespace(logits=torch.tensor([[8.0, 0.0, 0.0]]))
            return SimpleNamespace(logits=torch.tensor([[0.0, 8.0, 0.0]]))

    inf = InferenciaPorModelo(
        "modelo-teste",
        "rev-1",
        carregador_tokenizador=lambda *a, **k: TokenizadorSimples(),
        carregador_modelo=lambda *a, **k: ModeloSimples(),
    )
    classe, confianca = inf.classificar(longa, "Hipotese.")
    assert classe == ClassificacaoFactual.SUSTENTACAO
    assert confianca > 0.99
    assert 1 <= len(janelas_recebidas) <= 3


@pytest.mark.unitario
def test_remover_prefixo_atributivo_da_hipotese_preserva_negacao_e_texto_original() -> None:
    from fonte.verificacao.verificador_factual import remover_prefixo_atributivo_da_hipotese

    assert remover_prefixo_atributivo_da_hipotese(
        "A bula recomenda evitar o uso concomitante de omeprazol com clopidogrel."
    ) == "Evitar o uso concomitante de omeprazol com clopidogrel."
    assert remover_prefixo_atributivo_da_hipotese(
        "Segundo a bula, o uso concomitante aumenta o INR."
    ) == "O uso concomitante aumenta o INR."
    assert remover_prefixo_atributivo_da_hipotese(
        "A bula do acervo informa que o etoricoxibe eleva o INR."
    ) == "O etoricoxibe eleva o INR."
    assert remover_prefixo_atributivo_da_hipotese(
        "A bula não recomenda evitar o uso."
    ) == "A bula não recomenda evitar o uso."
    assert remover_prefixo_atributivo_da_hipotese(
        "A bula não informa a posologia."
    ) == "A bula não informa a posologia."

    hipoteses_recebidas: list[str] = []

    class EstrategiaEspia(InferenciaDeterministica):
        def classificar(self, premissa, hipotese):
            hipoteses_recebidas.append(hipotese)
            return super().classificar(premissa, hipotese)

    verificador = VerificadorFactualPorInferencia(EstrategiaEspia())
    ev = evidencia("Evitar o uso concomitante de omeprazol com clopidogrel.")
    frase_original = "A bula recomenda evitar o uso concomitante de omeprazol com clopidogrel."
    resultado = verificador.verificar(frase_original, [ev])
    assert resultado.aprovado
    assert hipoteses_recebidas == ["Evitar o uso concomitante de omeprazol com clopidogrel."]
    assert resultado.afirmacoes[0].afirmacao == frase_original


@pytest.mark.integracao_local
def test_verificador_integrado_janelas_sentenca_e_atribuicao_com_guardrail_contradicao() -> None:
    from types import SimpleNamespace
    import torch

    class TokenizadorSimples:
        def __call__(self, premissa, hipotese, **kwargs):
            return {"premissa": premissa, "hipotese": hipotese}

    class ModeloSimulado:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})

        def eval(self):
            return self

        def __call__(self, premissa, hipotese):
            if "clopidogrel reduziu 41% a 46%" in premissa and "41% a 46%" in hipotese:
                return SimpleNamespace(logits=torch.tensor([[8.0, 0.0, 0.0]]))
            if "Evitar o uso concomitante" in premissa and hipotese.startswith("Evitar o uso concomitante"):
                return SimpleNamespace(logits=torch.tensor([[8.0, 0.0, 0.0]]))
            if "nao ha interacao" in hipotese.lower():
                return SimpleNamespace(logits=torch.tensor([[0.0, 0.0, 8.0]]))
            return SimpleNamespace(logits=torch.tensor([[0.0, 8.0, 0.0]]))

    inf = InferenciaPorModelo(
        "modelo-teste",
        "rev-1",
        carregador_tokenizador=lambda *a, **k: TokenizadorSimples(),
        carregador_modelo=lambda *a, **k: ModeloSimulado(),
    )
    verificador = VerificadorFactualPorInferencia(inf)
    ev_longa = evidencia(
        "Rilpivirina reduziu 40%. Nelfinavir reduziu 36%. Atazanavir reduziu 94%. "
        "Em estudo de 30 dias, omeprazol com clopidogrel reduziu 41% a 46% o metabolito ativo. "
        "Micofenolato reduziu 52%."
    )
    ev_curta = evidencia("Interação com o clopidogrel. Evitar o uso concomitante de omeprazol com clopidogrel.")

    resposta_fiel = (
        "Em estudo de 30 dias, omeprazol com clopidogrel reduziu 41% a 46% o metabolito ativo. "
        "A bula recomenda evitar o uso concomitante de omeprazol com clopidogrel."
    )
    res_ok = verificador.verificar(resposta_fiel, [ev_longa, ev_curta])
    assert res_ok.aprovado
    assert res_ok.classificacao_geral == ClassificacaoFactual.SUSTENTACAO

    res_contra = verificador.verificar("Nao ha interacao entre omeprazol e clopidogrel.", [ev_longa, ev_curta])
    assert not res_contra.aprovado
    assert res_contra.classificacao_geral == ClassificacaoFactual.CONTRADICAO
