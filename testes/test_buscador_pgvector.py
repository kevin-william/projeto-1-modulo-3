import json

import httpx

from fonte.configuracao.contratos_de_dominio import EstadoDaConsulta
from fonte.ferramentas.buscador_pgvector import BuscadorPgVector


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
