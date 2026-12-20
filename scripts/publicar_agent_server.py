"""Publica uma revisão Git no LangSmith Cloud com variáveis de execução restritas."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from dotenv import load_dotenv, set_key

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO_DE_SEGREDOS = ".env.agent-server"


def preparar_revisao(revisao: str, destino: Path) -> None:
    arquivo = destino / "fonte.tar"
    with arquivo.open("wb") as saida:
        subprocess.run(
            ["git", "archive", "--format=tar", revisao], cwd=RAIZ, stdout=saida, check=True,
        )
    with tarfile.open(arquivo) as fonte:
        fonte.extractall(destino, filter="data")
    arquivo.unlink()


def montar_variaveis_de_deploy(config) -> dict[str, str]:
    """Valida credenciais obrigatorias e monta o ambiente restrito do Agent Server."""
    if config.chave_de_api_opencode_go is None:
        raise ValueError("Configure OPENCODE_GO_API_KEY antes de publicar o Agent Server.")
    url = urlsplit(config.supabase_url)
    if url.scheme != "https" or not url.hostname or url.username or not config.supabase_chave:
        raise ValueError("Configure a URL HTTPS do Supabase e a SUPABASE_SECRET_KEY.")
    if not config.supabase_acervo:
        raise ValueError("Configure SUPABASE_ACERVO após publicar o índice integral.")
    return {
        "BACKEND_DO_INDICE_VETORIAL": "pgvector",
        "MODO_DO_INDICE_VETORIAL": "integral",
        "SUPABASE_URL": config.supabase_url,
        "SUPABASE_SECRET_KEY": config.supabase_chave.get_secret_value(),
        "SUPABASE_ACERVO": config.supabase_acervo,
        "OPENCODE_GO_API_KEY": config.chave_de_api_opencode_go.get_secret_value(),
        "OPENCODE_GO_MODEL": config.nome_do_modelo_opencode_go,
        "OPENCODE_GO_PROTOCOL": config.protocolo_opencode_go,
        "OPENCODE_GO_BASE_URL": config.endereco_base_opencode_go,
        "MODO_DE_EXECUCAO_DO_MODELO": "opencode_go",
        "MODO_DA_API_EXTERNA": "real",
        "MODO_DE_VERIFICACAO_FACTUAL": "real",
        "MODELO_DE_INFERENCIA_NATURAL": config.nome_do_modelo_de_inferencia_natural,
        "REVISAO_DO_MODELO_DE_INFERENCIA_NATURAL": config.revisao_do_modelo_de_inferencia_natural,
        "PERMITIR_DOWNLOAD_MODELO_NLI": "true",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_HIDE_INPUTS": "true",
        "LANGSMITH_HIDE_OUTPUTS": "true",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nome", required=True, help="Nome do Agent Server de destino.")
    opcoes = parser.parse_args()
    cli = Path(sys.executable).with_name("langgraph.exe" if os.name == "nt" else "langgraph")
    if not cli.is_file():
        parser.error("Instale langgraph-cli na venv do projeto.")

    load_dotenv(RAIZ / ".env", override=False)
    config = carregar_configuracao_do_sistema(carregar_arquivo_env=False)
    if not os.getenv("LANGGRAPH_HOST_API_KEY") and not config.chave_de_api_langsmith:
        parser.error("Configure uma chave autorizada no LANGGRAPH_HOST_API_KEY.")
    try:
        variaveis = montar_variaveis_de_deploy(config)
    except ValueError as erro:
        parser.error(str(erro))
    ambiente_cli = {**os.environ, "PYTHONUTF8": "1"}
    workspace = os.getenv("LANGSMITH_WORKSPACE_ID")
    if workspace and not ambiente_cli.get("LANGSMITH_TENANT_ID"):
        ambiente_cli["LANGSMITH_TENANT_ID"] = workspace
    revisao = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=RAIZ).strip()
    diretorio = RAIZ / "saida"
    diretorio.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="deploy_agent_server_", dir=diretorio) as temporario:
        destino = Path(temporario)
        preparar_revisao(revisao, destino)
        manifesto = destino / "langgraph.json"
        conteudo = json.loads(manifesto.read_text(encoding="utf-8"))
        conteudo["env"] = ARQUIVO_DE_SEGREDOS
        manifesto.write_text(json.dumps(conteudo, indent=2) + "\n", encoding="utf-8")
        for nome, valor in variaveis.items():
            set_key(destino / ARQUIVO_DE_SEGREDOS, nome, valor)
        print(f"Revisão de origem: {revisao}", flush=True)
        subprocess.run(
            [str(cli), "deploy", "--remote", "--no-input", "--name", opcoes.nome],
            cwd=destino,
            env=ambiente_cli,
            check=True,
        )


if __name__ == "__main__":
    main()
