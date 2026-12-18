from pathlib import Path
import subprocess
import sys

import pytest

from aplicacao_streamlit import montar_contexto_da_interface
from fonte.agente.orquestrador_de_conversa import _CONFLITO_DOCUMENTAL, OrquestradorDeConversa
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.configuracao.contratos_de_dominio import DecisaoDeRevisao, EstadoDaRevisao
from fonte.memoria.checkpoints_do_grafo import AdmissaoDeTurnos, ExecucaoEmAndamento


@pytest.mark.parametrize(("acao", "estado_esperado"), [
    ("aprovar", EstadoDaRevisao.APROVADA),
    ("rejeitar", EstadoDaRevisao.REJEITADA),
    ("editar", EstadoDaRevisao.EDITADA),
])
def test_revisao_retomada_em_outro_contexto(tmp_path, monkeypatch, acao, estado_esperado):
    cfg = ConfiguracaoDoSistema(caminho_do_banco_de_dados_sqlite=tmp_path / "revisao.sqlite3")
    monkeypatch.setattr(
        OrquestradorDeConversa,
        "_verificar_resposta_detalhada",
        lambda *args, **kwargs: (_CONFLITO_DOCUMENTAL, False, "", []),
    )
    agente = montar_contexto_da_interface(cfg).orquestrador
    perfil, sessao, turno = "perfil_sintetico_ana", "streamlit:simulado:revisao", "turno-1"
    resposta = agente.conversar_estruturado(perfil, sessao, turno, "Consulte a bula de varfarina.")
    assert resposta.estado_da_revisao == EstadoDaRevisao.AGUARDANDO
    assert agente.sessoes.listar_mensagens(perfil, sessao) == []
    pendente = resposta.revisao_pendente

    retomado = montar_contexto_da_interface(cfg).orquestrador
    assert retomado.revisao_pendente(perfil, sessao) == pendente
    with pytest.raises(ExecucaoEmAndamento):
        retomado.conversar_estruturado(perfil, sessao, "turno-2", "Outra consulta.")
    assert retomado.revisao_pendente(perfil, "outra-sessao") is None
    decisao = DecisaoDeRevisao(
        acao=acao, revisor="revisor-sintetico", justificativa="Conferência de teste.",
        texto_editado="Uma afirmação sem evidência." if acao == "editar" else "",
    )
    final = retomado.revisar_turno(perfil, sessao, pendente.identificador, decisao)
    assert final.estado_da_revisao == estado_esperado
    assert not final.verificada
    assert len(retomado.sessoes.listar_mensagens(perfil, sessao)) == 2
    assert retomado.revisao_pendente(perfil, sessao) is None
    with pytest.raises(ValueError, match="já foi registrada"):
        retomado.revisar_turno(perfil, sessao, pendente.identificador, decisao)


def test_trava_de_turno_rejeita_segundo_controlador_e_libera_outra_thread(tmp_path: Path):
    banco = tmp_path / "conversa.sqlite3"
    primeiro, segundo = AdmissaoDeTurnos(banco), AdmissaoDeTurnos(banco)
    with primeiro.reservar("mesma-thread"):
        with pytest.raises(ExecucaoEmAndamento), segundo.reservar("mesma-thread"):
            pytest.fail("Uma segunda consulta foi admitida simultaneamente.")
        with segundo.reservar("outra-thread"):
            pass
        subprocess.run([
            sys.executable, "-c",
            "from pathlib import Path\n"
            "import sys\n"
            "from fonte.memoria.checkpoints_do_grafo import AdmissaoDeTurnos, ExecucaoEmAndamento\n"
            "try:\n"
            "    with AdmissaoDeTurnos(Path(sys.argv[1])).reservar('mesma-thread'):\n"
            "        raise SystemExit(1)\n"
            "except ExecucaoEmAndamento:\n"
            "    pass\n",
            str(banco),
        ], check=True, timeout=20)
    with segundo.reservar("mesma-thread"):
        pass
