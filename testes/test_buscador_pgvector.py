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
        buscador = BuscadorPgVector("https://supabase.invalid", "sintetica", "acervo-sintetico", cliente=cliente)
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
            "acervo-sintetico", "amostra", cliente=cliente,
        )
        relatorio = validar(buscador)
    assert relatorio["consulta_com_correspondencia"]["evidencias"][0]["id"] == "trecho-1"
    assert relatorio["consulta_sem_correspondencia"]["estado"] == EstadoDaConsulta.AUSENCIA_DE_DADOS
