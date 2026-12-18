"""Leitura tipada e validada das configuracoes de ambiente do sistema."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Mapping

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr

ENDERECO_BASE_PADRAO_OPENCODE_GO = "https://opencode.ai/inference/go/anthropic/v1"
MODELO_PADRAO_OPENCODE_GO = "minimax-m3"
ENDERECO_BASE_PADRAO_OPENFDA = "https://api.fda.gov/drug/label.json"
ENDERECO_PADRAO_LANGSMITH = "https://api.smith.langchain.com"
MODELO_PADRAO_DE_INFERENCIA_NATURAL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISAO_PADRAO_DE_INFERENCIA_NATURAL = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
DIRETORIO_PADRAO_DE_CACHE_DE_MODELOS = Path("saida/cache_huggingface")


class ConfiguracaoDoSistema(BaseModel):
    """Agrupa parametros validados para execucao real ou simulada do agente."""

    model_config = ConfigDict(protected_namespaces=())

    modo_de_execucao_do_modelo: Literal["simulado", "opencode_go"] = "simulado"
    chave_de_api_opencode_go: SecretStr | None = None
    nome_do_modelo_opencode_go: str = MODELO_PADRAO_OPENCODE_GO
    protocolo_opencode_go: Literal["anthropic", "openai"] = "anthropic"
    endereco_base_opencode_go: str = ENDERECO_BASE_PADRAO_OPENCODE_GO
    temperatura_do_modelo: float = Field(default=0.1, ge=0.0, le=2.0)
    limite_de_tokens_de_saida: int = Field(default=2048, ge=128, le=16384)
    tempo_limite_em_segundos: float = Field(default=60.0, gt=0.0)

    caminho_do_banco_de_dados_sqlite: Path = Path("dados/banco_medicamentos.sqlite3")
    modo_do_indice_vetorial: Literal["amostra", "integral"] = "amostra"
    backend_do_indice_vetorial: Literal["faiss", "pgvector"] = "faiss"
    supabase_url: str = ""
    supabase_chave: SecretStr | None = None
    supabase_acervo: str = ""
    caminho_do_indice_vetorial_amostra: Path = Path("dados/indice_vetorial_amostra")
    caminho_do_indice_vetorial_integral: Path | None = None

    modo_da_api_externa: Literal["simulado", "real"] = "simulado"
    endereco_base_openfda: str = ENDERECO_BASE_PADRAO_OPENFDA
    porta_do_servico_interno: int = Field(default=0, ge=0, le=65535)

    modo_de_verificacao_factual: Literal["simulado", "real"] = "simulado"
    nome_do_modelo_de_inferencia_natural: str = MODELO_PADRAO_DE_INFERENCIA_NATURAL
    revisao_do_modelo_de_inferencia_natural: str = REVISAO_PADRAO_DE_INFERENCIA_NATURAL
    diretorio_de_cache_de_modelos: Path = DIRETORIO_PADRAO_DE_CACHE_DE_MODELOS
    limiar_de_verificacao_factual: float = Field(default=0.75, ge=0.0, le=1.0)

    rastreamento_langsmith_ativo: bool = False
    endereco_langsmith: str = ENDERECO_PADRAO_LANGSMITH
    chave_de_api_langsmith: SecretStr | None = None
    nome_do_projeto_langsmith: str = "agente-bulas-interacoes"

    cache_habilitado: bool = True
    cache_ttl_openfda_horas: float = Field(default=24.0, gt=0.0)
    cache_retencao_nli_horas: float = Field(default=168.0, gt=0.0)
    cache_limite_mb: float = Field(default=500.0, gt=0.0)


def ler_variavel_com_alternativas(
    ambiente: Mapping[str, str],
    nomes_possiveis: tuple[str, ...],
    valor_padrao: str = "",
) -> str:
    """Retorna o primeiro valor preenchido entre os nomes de variaveis informados."""
    for nome in nomes_possiveis:
        valor_bruto = ambiente.get(nome)
        if valor_bruto is not None and valor_bruto.strip():
            return valor_bruto.strip()
    return valor_padrao


def converter_texto_para_booleano(valor_textual: str, valor_padrao: bool = False) -> bool:
    """Converte representacao textual de ambiente em booleano."""
    texto_normalizado = valor_textual.strip().lower()
    if texto_normalizado in {"1", "true", "sim", "verdadeiro", "yes", "on"}:
        return True
    if texto_normalizado in {"0", "false", "nao", "falso", "no", "off"}:
        return False
    return valor_padrao


def converter_texto_para_segredo(valor_textual: str) -> SecretStr | None:
    """Converte string opcional em SecretStr evitando segredos vazios."""
    texto_limpo = valor_textual.strip()
    return SecretStr(texto_limpo) if texto_limpo else None


def converter_texto_para_caminho_opcional(valor_textual: str) -> Path | None:
    """Converte string opcional em objeto Path."""
    texto_limpo = valor_textual.strip()
    return Path(texto_limpo) if texto_limpo else None


def carregar_configuracao_do_sistema(
    ambiente: Mapping[str, str] | None = None,
    carregar_arquivo_env: bool = True,
) -> ConfiguracaoDoSistema:
    """Carrega e valida a configuracao completa do sistema a partir do ambiente."""
    if ambiente is None:
        if carregar_arquivo_env:
            load_dotenv(override=False)
        mapa_de_ambiente: Mapping[str, str] = os.environ
    else:
        mapa_de_ambiente = ambiente

    chave_opencode_go = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("OPENCODE_GO_API_KEY",)
    )
    chave_langsmith = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    )
    rastreamento_textual = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"), "false"
    )
    caminho_integral_textual = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("CAMINHO_DO_INDICE_FAISS_INTEGRAL",)
    )

    return ConfiguracaoDoSistema(
        modo_de_execucao_do_modelo=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("MODO_DE_EXECUCAO_DO_MODELO",), "simulado"
        ).lower(),
        chave_de_api_opencode_go=converter_texto_para_segredo(chave_opencode_go),
        nome_do_modelo_opencode_go=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("OPENCODE_GO_MODEL",), MODELO_PADRAO_OPENCODE_GO
        ),
        protocolo_opencode_go=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("OPENCODE_GO_PROTOCOL",), "anthropic"
        ).lower(),
        endereco_base_opencode_go=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("OPENCODE_GO_BASE_URL",), ENDERECO_BASE_PADRAO_OPENCODE_GO
        ),
        caminho_do_banco_de_dados_sqlite=Path(
            ler_variavel_com_alternativas(
                mapa_de_ambiente,
                ("CAMINHO_DO_BANCO_SQLITE",),
                "dados/banco_medicamentos.sqlite3",
            )
        ),
        modo_do_indice_vetorial=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("MODO_DO_INDICE_VETORIAL",), "amostra"
        ).lower(),
        backend_do_indice_vetorial=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("BACKEND_DO_INDICE_VETORIAL",), "faiss"
        ).lower(),
        supabase_url=ler_variavel_com_alternativas(mapa_de_ambiente, ("SUPABASE_URL",)),
        supabase_chave=converter_texto_para_segredo(
            ler_variavel_com_alternativas(
                mapa_de_ambiente, ("SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY")
            )
        ),
        supabase_acervo=ler_variavel_com_alternativas(mapa_de_ambiente, ("SUPABASE_ACERVO",)),
        caminho_do_indice_vetorial_amostra=Path(
            ler_variavel_com_alternativas(
                mapa_de_ambiente,
                ("CAMINHO_DO_INDICE_FAISS_AMOSTRA",),
                "dados/indice_vetorial_amostra",
            )
        ),
        caminho_do_indice_vetorial_integral=converter_texto_para_caminho_opcional(
            caminho_integral_textual
        ),
        modo_da_api_externa=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("MODO_DA_API_EXTERNA",), "simulado"
        ).lower(),
        endereco_base_openfda=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("URL_BASE_OPENFDA",), ENDERECO_BASE_PADRAO_OPENFDA
        ),
        porta_do_servico_interno=int(
            ler_variavel_com_alternativas(
                mapa_de_ambiente, ("PORTA_DO_SERVICO_INTERNO",), "0"
            )
        ),
        modo_de_verificacao_factual=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("MODO_DE_VERIFICACAO_FACTUAL",), "simulado"
        ).lower(),
        nome_do_modelo_de_inferencia_natural=ler_variavel_com_alternativas(
            mapa_de_ambiente,
            ("MODELO_DE_INFERENCIA_NATURAL",),
            MODELO_PADRAO_DE_INFERENCIA_NATURAL,
        ),
        revisao_do_modelo_de_inferencia_natural=ler_variavel_com_alternativas(
            mapa_de_ambiente,
            ("REVISAO_DO_MODELO_DE_INFERENCIA_NATURAL",),
            REVISAO_PADRAO_DE_INFERENCIA_NATURAL,
        ),
        diretorio_de_cache_de_modelos=Path(
            ler_variavel_com_alternativas(
                mapa_de_ambiente,
                ("DIRETORIO_DE_CACHE_DE_MODELOS", "HF_HOME"),
                str(DIRETORIO_PADRAO_DE_CACHE_DE_MODELOS),
            )
        ),
        limiar_de_verificacao_factual=float(
            ler_variavel_com_alternativas(
                mapa_de_ambiente, ("LIMIAR_DE_VERIFICACAO_FACTUAL",), "0.75"
            )
        ),
        rastreamento_langsmith_ativo=converter_texto_para_booleano(
            rastreamento_textual, valor_padrao=False
        ),
        endereco_langsmith=ler_variavel_com_alternativas(
            mapa_de_ambiente,
            ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"),
            ENDERECO_PADRAO_LANGSMITH,
        ),
        chave_de_api_langsmith=converter_texto_para_segredo(chave_langsmith),
        nome_do_projeto_langsmith=ler_variavel_com_alternativas(
            mapa_de_ambiente,
            ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"),
            "agente-bulas-interacoes",
        ),
        cache_habilitado=converter_texto_para_booleano(
            ler_variavel_com_alternativas(mapa_de_ambiente, ("CACHE_HABILITADO",), "true"),
            valor_padrao=True,
        ),
        cache_ttl_openfda_horas=float(
            ler_variavel_com_alternativas(mapa_de_ambiente, ("CACHE_TTL_OPENFDA_HORAS",), "24")
        ),
        cache_retencao_nli_horas=float(
            ler_variavel_com_alternativas(mapa_de_ambiente, ("CACHE_RETENCAO_NLI_HORAS",), "168")
        ),
        cache_limite_mb=float(
            ler_variavel_com_alternativas(mapa_de_ambiente, ("CACHE_LIMITE_MB",), "500")
        ),
    )
