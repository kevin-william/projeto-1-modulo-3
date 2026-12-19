import json

import httpx
import pytest

from scripts.importar_bulas_pgvector import publicar


def test_importacao_reaproveita_trechos_gravados_e_reduz_lotes_apos_timeout():
    registros = [{"identificador": str(i)} for i in range(6)]
    enviados = []

    def responder(requisicao):
        if requisicao.method == "GET":
            assert requisicao.url.params["acervo"] == "eq.acervo-teste"
            offset = int(requisicao.url.params["offset"])
            pagina = [{"identificador": str(offset)}] if offset < 2 else []
            return httpx.Response(200, json=pagina)
        dados = json.loads(requisicao.content)
        if requisicao.url.path.endswith("/rpc/publicar_acervo_de_bulas"):
            assert dados == {"p_acervo": "acervo-teste", "p_quantidade": 6}
            enviados.append("publicado")
            return httpx.Response(204)
        ids = [item["identificador"] for item in dados]
        enviados.append(ids)
        if len(ids) > 2:
            return httpx.Response(500, json={"code": "57014"})
        assert requisicao.headers["Prefer"] == "resolution=ignore-duplicates,return=minimal"
        return httpx.Response(201)

    with httpx.Client(base_url="https://supabase.invalid", transport=httpx.MockTransport(responder)) as cliente:
        publicar(cliente, "acervo-teste", registros, tamanho_lote=4)

    assert enviados == [["2", "3", "4", "5"], ["2", "3"], ["4", "5"], "publicado"]


@pytest.mark.parametrize("codigo", ["57014", "42501"])
def test_importacao_interrompida_nao_publica_acervo(codigo):
    def responder(requisicao):
        if requisicao.method == "GET":
            return httpx.Response(200, json=[])
        assert requisicao.url.path == "/rest/v1/trechos_de_bulas"
        return httpx.Response(500, json={"code": codigo})

    with httpx.Client(base_url="https://supabase.invalid", transport=httpx.MockTransport(responder)) as cliente:
        with pytest.raises(httpx.HTTPStatusError):
            publicar(cliente, "acervo-teste", [{"identificador": "1"}])
