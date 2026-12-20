"""Executa e exporta dois casos sintéticos de cooperação documental."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from avaliacao.conjunto_de_dados_referencia import obter_conjunto_de_dados_de_referencia
from avaliacao.executar_avaliacao_langsmith import montar_dependencias_para_avaliacao, salvar_relatorio_json
from fonte.agente.coordenacao_documental import EstadoDaCoordenacao
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema


def demonstrar_coordenacao() -> list[dict]:
    evidencias = []
    casos = [
        caso for caso in obter_conjunto_de_dados_de_referencia()
        if caso.categoria in {"verificacao_factual_sustentada", "verificacao_factual_contradicao"}
    ]
    with TemporaryDirectory(prefix="coordenacao_documental_") as temporario:
        dependencias = montar_dependencias_para_avaliacao(
            ConfiguracaoDoSistema(
                modo_de_execucao_do_modelo="simulado",
                modo_de_verificacao_factual="simulado",
                modo_da_api_externa="simulado",
                modo_do_indice_vetorial="amostra",
            ),
            Path(temporario) / "coordenacao.sqlite3",
            usar_a2a=True,
        )
        try:
            for caso in casos:
                estados: list[EstadoDaCoordenacao] = []
                dependencias.observador.reiniciar_turno()
                resposta = dependencias.orquestrador.conversar(
                    identificador_do_perfil="perfil_sintetico_ana",
                    identificador_da_sessao=caso.identificador,
                    identificador_do_turno=f"demonstracao_{caso.identificador}",
                    consulta=caso.consulta_do_usuario,
                    observador_de_coordenacao=estados.append,
                )
                estado, = estados
                parecer = estado["parecer"]
                inspecao = dependencias.observador.consolidar_inspecao(resposta)
                evidencias.append({
                    "caso": caso.identificador,
                    "delegacao": estado["tarefa"].model_dump(),
                    "a2a": estado["delegacao_a2a"].model_dump(),
                    "consenso": estado["consenso"].model_dump(),
                    "ferramentas_do_pesquisador": [t.nome for t in inspecao.chamadas_de_ferramentas],
                    "referencias_retornadas": estado["pesquisa"].referencias,
                    "proposta": estado["proposta"].texto,
                    "parecer": {
                        "aprovado": parecer.aprovado,
                        "classificacao_factual": (
                            inspecao.verificacao_factual.classificacao_geral.value
                            if inspecao.verificacao_factual is not None else None
                        ),
                        "referencias_selecionadas": [e.referencia for e in parecer.evidencias],
                    },
                    "resposta_publicada": resposta,
                    "proposta_alterada": estado["proposta"].texto != resposta,
                })
        finally:
            dependencias.fechar()
    return evidencias


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=Path("saida/demonstracao_coordenacao.json"))
    argumentos = parser.parse_args()
    casos = demonstrar_coordenacao()
    salvar_relatorio_json({"modo": "simulado_local", "casos": casos}, argumentos.saida)
    for caso in casos:
        print(f"{caso['caso']}: {caso['parecer']}, proposta_alterada={caso['proposta_alterada']}")


if __name__ == "__main__":
    main()
