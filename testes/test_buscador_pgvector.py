import json

import httpx

from fonte.configuracao.contratos_de_dominio import EstadoDaConsulta
from fonte.ferramentas.buscador_pgvector import BuscadorPgVector
from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from scripts.validar_supabase_hospedado import validar


def test_pgvector_preserva_escopo_proveniencia_e_ausencia():
    chamadas = []

    def responder(requisicao):
        assert requisicao.headers["apikey"] == "sintetica"
        if requisicao.url.path.endswith("catalogo_do_acervo_de_bulas"):
            return httpx.Response(200, json=["varfarina", "ibuprofeno"])
        consulta = json.loads(requisicao.content)
        chamadas.append(consulta)
        assert consulta["p_acervo"] == "acervo-sintetico"
        assert len(consulta["p_embedding"]) == 1024
        return httpx.Response(200, json=[{
            "span_id": "trecho-1", "medicamento_normalizado": "varfarina",
            "nome_arquivo": "bula.txt", "id_bula": "reg-7",
            "texto": "Exemplo sintético que menciona ibuprofeno.", "pontuacao": 0.7,
        }])

    with httpx.Client(transport=httpx.MockTransport(responder)) as cliente:
        buscador = BuscadorPgVector(
            "https://supabase.invalid", "sintetica", "acervo-sintetico",
            cliente=cliente, exigir_procedencia=False,
        )
        resultado = buscador.buscar_trechos("Consulte a bula sobre interação de varfarina com ibuprofeno.")
        assert chamadas[0]["p_nomes"] == ["varfarina"]
        assert "ibuprofeno" in chamadas[0]["p_termo"]
        assert resultado.evidencias[0].identificador == "trecho-1"
        assert "Supabase PGVector" in resultado.evidencias[0].referencia
        assert "id_bula=reg-7" in resultado.evidencias[0].referencia
        ausente = buscador.buscar_trechos("Consulte a bula de medicamento fictício.")
        assert ausente.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
        assert len(chamadas) == 1


def test_verificacao_hospedada_registra_proveniencia_e_usa_chave_secret():
    config = carregar_configuracao_do_sistema({
        "SUPABASE_SECRET_KEY": "sb_secret_sintetica",
        "SUPABASE_SERVICE_ROLE_KEY": "jwt-legado",
    })

    def responder(requisicao):
        assert requisicao.headers["apikey"] == "sb_secret_sintetica"
        assert "authorization" not in requisicao.headers
        if requisicao.url.path.endswith("catalogo_do_acervo_de_bulas"):
            return httpx.Response(200, json=["etoricoxibe"])
        assert json.loads(requisicao.content)["p_nomes"] == ["etoricoxibe"]
        return httpx.Response(200, json=[{
            "span_id": "trecho-1", "medicamento_normalizado": "etoricoxibe",
            "nome_arquivo": "bula.txt", "id_bula": "reg-1",
            "texto": "Trecho sintético.", "pontuacao": 0.7,
        }])

    with httpx.Client(transport=httpx.MockTransport(responder)) as cliente:
        buscador = BuscadorPgVector(
            "https://supabase.invalid", config.supabase_chave.get_secret_value(),
            "acervo-sintetico", "amostra", cliente=cliente, exigir_procedencia=False,
        )
        relatorio = validar(buscador)
    assert relatorio["consulta_com_correspondencia"]["evidencias"][0]["id"] == "trecho-1"
    assert relatorio["consulta_sem_correspondencia"]["estado"] == EstadoDaConsulta.AUSENCIA_DE_DADOS


def test_pgvector_procedencia_estrita_aceita_integral_valido_e_rejeita_invalido():
    import pytest
    from fonte.ferramentas.buscador_pgvector import (
        ErroDeProcedenciaPgVector,
        calcular_identidade_do_acervo,
    )

    sha_faiss = "a" * 64
    sha_meta = "b" * 64
    versao_valida = calcular_identidade_do_acervo("integral", sha_faiss, sha_meta)

    def criar_cliente(resposta_meta: httpx.Response) -> httpx.Client:
        def responder(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("metadados_do_acervo_de_bulas"):
                return resposta_meta
            if req.url.path.endswith("catalogo_do_acervo_de_bulas"):
                return httpx.Response(200, json=["varfarina", "ibuprofeno"])
            return httpx.Response(404)

        return httpx.Client(transport=httpx.MockTransport(responder))

    # Caso valido
    meta_ok = {
        "versao": versao_valida,
        "quantidade": 4174,
        "tipo_de_acervo": "integral",
        "sha256_faiss": sha_faiss,
        "sha256_metadados": sha_meta,
        "arquivo_metadados": "piloto_jev_chunks.json",
    }
    with criar_cliente(httpx.Response(200, json=meta_ok)) as http:
        buscador = BuscadorPgVector(
            "https://supabase.invalid", "sb_secret_ok", versao_valida,
            "integral", cliente=http, exigir_procedencia=True,
        )
        assert buscador.metadados_validados is not None
        assert buscador.metadados_validados.quantidade == 4174

    # Amostra com prefixo enganoso -> rejeitada
    with criar_cliente(httpx.Response(200, json={**meta_ok, "tipo_de_acervo": "amostra"})) as http:
        with pytest.raises(ErroDeProcedenciaPgVector, match="integral"):
            BuscadorPgVector(
                "https://supabase.invalid", "sb_secret_ok", versao_valida,
                "integral", cliente=http, exigir_procedencia=True,
            )

    # RPC ausente (404) -> orienta migracao aditiva
    with criar_cliente(httpx.Response(404)) as http:
        with pytest.raises(ErroDeProcedenciaPgVector, match="202612200001_procedencia_acervo_bulas.sql"):
            BuscadorPgVector(
                "https://supabase.invalid", "sb_secret_ok", versao_valida,
                "integral", cliente=http, exigir_procedencia=True,
            )

    # Contagem invalida -> rejeitada
    with criar_cliente(httpx.Response(200, json={**meta_ok, "quantidade": 0})) as http:
        with pytest.raises(ErroDeProcedenciaPgVector, match="contagem"):
            BuscadorPgVector(
                "https://supabase.invalid", "sb_secret_ok", versao_valida,
                "integral", cliente=http, exigir_procedencia=True,
            )

    # Hash divergente da versao -> rejeitada
    with criar_cliente(httpx.Response(200, json={**meta_ok, "sha256_faiss": "c" * 64})) as http:
        with pytest.raises(ErroDeProcedenciaPgVector, match="Identidade"):
            BuscadorPgVector(
                "https://supabase.invalid", "sb_secret_ok", versao_valida,
                "integral", cliente=http, exigir_procedencia=True,
            )


def test_preparar_recursos_pgvector_sem_faiss_local_sincroniza_e_respeita_apenas_validar(tmp_path, monkeypatch):
    from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
    from fonte.ferramentas.buscador_pgvector import calcular_identidade_do_acervo
    from fonte.preparacao.recursos_locais import preparar_recursos_locais
    from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados

    sha_faiss = "1" * 64
    sha_meta = "2" * 64
    versao = calcular_identidade_do_acervo("integral", sha_faiss, sha_meta)
    meta_ok = {
        "versao": versao,
        "quantidade": 120,
        "tipo_de_acervo": "integral",
        "sha256_faiss": sha_faiss,
        "sha256_metadados": sha_meta,
        "arquivo_metadados": "piloto_jev_chunks.json",
    }

    def construir_fake(_cfg, *, exigir_procedencia=False):
        def responder(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("metadados_do_acervo_de_bulas"):
                return httpx.Response(200, json=meta_ok)
            return httpx.Response(200, json=["varfarina", "clopidogrel"])

        cliente = httpx.Client(transport=httpx.MockTransport(responder))
        buscador = BuscadorPgVector(
            "https://supabase.invalid", "sb_secret_ok", versao,
            "integral", cliente=cliente, exigir_procedencia=exigir_procedencia,
        )
        buscador._cliente_proprio = True
        return buscador

    monkeypatch.setattr("fonte.preparacao.recursos_locais.construir_buscador_pgvector", construir_fake)

    banco_validar = tmp_path / "nao_criar.sqlite3"
    cfg = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=banco_validar,
        backend_do_indice_vetorial="pgvector",
        modo_do_indice_vetorial="integral",
        modo_de_verificacao_factual="simulado",
        caminho_do_indice_vetorial_integral=None,
        supabase_url="https://supabase.invalid",
        supabase_acervo=versao,
    )
    resultado_validacao = preparar_recursos_locais(cfg, apenas_validar=True)
    assert resultado_validacao.backend_do_indice_vetorial == "pgvector"
    assert resultado_validacao.diretorio_do_indice_vetorial is None
    assert resultado_validacao.total_de_vetores_faiss == 120
    assert not banco_validar.exists()

    banco_sync = inicializar_banco_de_dados(tmp_path / "sync.sqlite3")
    cfg_sync = cfg.model_copy(update={"caminho_do_banco_de_dados_sqlite": banco_sync})
    resultado_sync = preparar_recursos_locais(cfg_sync, apenas_validar=False)
    assert resultado_sync.status_sincronizacao_catalogo == "sincronizado"
    assert resultado_sync.total_de_medicamentos_no_catalogo >= 2
