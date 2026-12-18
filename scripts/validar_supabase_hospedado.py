"""Verifica escopo e proveniência do acervo PGVector pela Data API do Supabase."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.configuracao.contratos_de_dominio import EstadoDaConsulta
from fonte.ferramentas.buscador_pgvector import BuscadorPgVector


def validar(buscador: BuscadorPgVector) -> dict:
    consulta = "Consulte a bula de etoricoxibe."
    recuperada = buscador.buscar_trechos(consulta)
    if recuperada.estado != EstadoDaConsulta.DADOS_ENCONTRADOS or not recuperada.evidencias:
        raise RuntimeError("O acervo não devolveu a bula esperada de etoricoxibe.")
    if any(
        not evidencia.identificador
        or "medicamento=etoricoxibe" not in evidencia.referencia.split(" | ")
        or not evidencia.referencia.startswith("Supabase PGVector (")
        or "| id_bula=" not in evidencia.referencia
        for evidencia in recuperada.evidencias
    ):
        raise RuntimeError("A resposta perdeu a proveniência ou retornou outro medicamento.")
    ausente = buscador.buscar_trechos("Consulte a bula de produto sintetico inexistente.")
    if ausente.estado != EstadoDaConsulta.AUSENCIA_DE_DADOS or ausente.evidencias:
        raise RuntimeError("Uma consulta sem correspondência não retornou ausência de dados.")
    return {
        "consulta_com_correspondencia": {
            "consulta": consulta,
            "estado": recuperada.estado.value,
            "evidencias": [
                {"id": evidencia.identificador, "referencia": evidencia.referencia}
                for evidencia in recuperada.evidencias
            ],
        },
        "consulta_sem_correspondencia": {
            "estado": ausente.estado.value,
            "diagnostico": ausente.codigo_de_diagnostico,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=Path("saida/validacao_supabase_hospedado.json"))
    opcoes = parser.parse_args()
    config = carregar_configuracao_do_sistema()
    endereco = urlsplit(config.supabase_url)
    if endereco.scheme != "https" or not endereco.hostname or endereco.username or not config.supabase_chave:
        parser.error("Configure a URL HTTPS do projeto e a chave SUPABASE_SECRET_KEY.")
    if not config.supabase_acervo:
        parser.error("Configure SUPABASE_ACERVO com o valor retornado pelo importador.")
    with httpx.Client(timeout=15) as cliente:
        relatorio = validar(BuscadorPgVector(
            config.supabase_url,
            config.supabase_chave.get_secret_value(),
            config.supabase_acervo,
            config.modo_do_indice_vetorial,
            cliente=cliente,
        ))
    relatorio.update({
        "executado_em_utc": datetime.now(timezone.utc).isoformat(),
        "host": endereco.hostname,
        "acervo": config.supabase_acervo,
        "modo": config.modo_do_indice_vetorial,
    })
    opcoes.saida.parent.mkdir(parents=True, exist_ok=True)
    opcoes.saida.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Escopo e proveniência validados. Relatório salvo em {opcoes.saida}.")


if __name__ == "__main__":
    main()
