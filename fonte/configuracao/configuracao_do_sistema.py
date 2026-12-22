"""Leitura tipada e validada das configuracoes de ambiente do sistema."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Literal, Mapping, MutableMapping

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr

ENDERECO_BASE_PADRAO_OPENCODE_GO = "https://opencode.ai/inference/go/anthropic/v1"
MODELO_PADRAO_OPENCODE_GO = "minimax-m3"
ENDERECO_BASE_PADRAO_OPENFDA = "https://api.fda.gov/drug/label.json"
ENDERECO_PADRAO_LANGSMITH = "https://api.smith.langchain.com"
MODELO_PADRAO_DE_INFERENCIA_NATURAL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISAO_PADRAO_DE_INFERENCIA_NATURAL = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
DIRETORIO_PADRAO_DE_CACHE_DE_MODELOS = Path("saida/cache_huggingface")

VARIAVEIS_LEGADAS_COMPATIBILIDADE: dict[str, str] = {
    "MODO_DE_EXECUCAO_DO_MODELO": "opencode_go",
    "MODO_DA_API_EXTERNA": "real",
    "MODO_DE_VERIFICACAO_FACTUAL": "real",
    "MODO_DO_INDICE_VETORIAL": "integral",
}
VARIAVEL_LEGADA_IGNORADA = "CAMINHO_DO_INDICE_FAISS_AMOSTRA"


class ErroDeConfiguracaoLegada(ValueError):
    """Erro acionavel quando uma variavel legada possui valor nao mais suportado."""


def validar_variaveis_legadas(mapa_de_ambiente: Mapping[str, str]) -> list[str]:
    """Valida variaveis legadas efetivas sem ecoar conteudo arbitrario.

    Retorna a lista de avisos emitidos (tambem publicados via ``warnings.warn``).
    """
    avisos: list[str] = []
    for variavel, valor_compativel in VARIAVEIS_LEGADAS_COMPATIBILIDADE.items():
        bruto = mapa_de_ambiente.get(variavel)
        if bruto is None or not bruto.strip():
            continue
        normalizado = bruto.strip().casefold()
        if normalizado == valor_compativel:
            aviso = (
                f"Variavel legada '{variavel}' com valor '{valor_compativel}' foi aceita "
                "temporariamente e pode ser removida do ambiente ou do arquivo .env."
            )
            avisos.append(aviso)
            warnings.warn(aviso, DeprecationWarning, stacklevel=2)
            continue
        raise ErroDeConfiguracaoLegada(
            f"Variavel legada '{variavel}' possui valor nao suportado. "
            f"O modo simulado e a amostra portatil foram removidos. "
            f"Remova '{variavel}' do ambiente e do arquivo .env "
            f"(ou defina '{valor_compativel}' apenas durante migracao)."
        )

    caminho_amostra = mapa_de_ambiente.get(VARIAVEL_LEGADA_IGNORADA)
    if caminho_amostra is not None and caminho_amostra.strip():
        aviso = (
            f"Variavel legada '{VARIAVEL_LEGADA_IGNORADA}' e ignorada; "
            "configure CAMINHO_DO_INDICE_FAISS_INTEGRAL (para FAISS) ou "
            "BACKEND_DO_INDICE_VETORIAL=pgvector."
        )
        avisos.append(aviso)
        warnings.warn(aviso, DeprecationWarning, stacklevel=2)
    return avisos


class ConfiguracaoDoSistema(BaseModel):
    """Agrupa parametros validados para execucao real com acervo integral."""

    model_config = ConfigDict(protected_namespaces=())

    chave_de_api_opencode_go: SecretStr | None = None
    nome_do_modelo_opencode_go: str = MODELO_PADRAO_OPENCODE_GO
    protocolo_opencode_go: Literal["anthropic", "openai"] = "anthropic"
    endereco_base_opencode_go: str = ENDERECO_BASE_PADRAO_OPENCODE_GO
    temperatura_do_modelo: float = Field(default=0.1, ge=0.0, le=2.0)
    limite_de_tokens_de_saida: int = Field(default=2048, ge=128, le=16384)
    tempo_limite_em_segundos: float = Field(default=60.0, gt=0.0)

    caminho_do_banco_de_dados_sqlite: Path = Path("dados/banco_medicamentos.sqlite3")
    backend_do_indice_vetorial: Literal["faiss", "pgvector"] = "faiss"
    supabase_url: str = ""
    supabase_chave: SecretStr | None = None
    supabase_acervo: str = ""
    caminho_do_indice_vetorial_integral: Path | None = None

    endereco_base_openfda: str = ENDERECO_BASE_PADRAO_OPENFDA
    porta_do_servico_interno: int = Field(default=0, ge=0, le=65535)

    nome_do_modelo_de_inferencia_natural: str = MODELO_PADRAO_DE_INFERENCIA_NATURAL
    revisao_do_modelo_de_inferencia_natural: str = REVISAO_PADRAO_DE_INFERENCIA_NATURAL
    diretorio_de_cache_de_modelos: Path = DIRETORIO_PADRAO_DE_CACHE_DE_MODELOS
    limiar_de_verificacao_factual: float = Field(default=0.75, ge=0.0, le=1.0)

    rastreamento_langsmith_ativo: bool = False
    endereco_langsmith: str = ENDERECO_PADRAO_LANGSMITH
    chave_de_api_langsmith: SecretStr | None = None
    workspace_id_langsmith: str = ""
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
    """Carrega e valida a configuracao efetiva (ambiente sobrepõe ``.env``)."""
    if ambiente is None:
        valores_env: dict[str, str] = {}
        if carregar_arquivo_env:
            caminho_env = Path(".env")
            if caminho_env.is_file():
                for chave, valor in dotenv_values(caminho_env).items():
                    if valor is not None:
                        valores_env[chave] = valor
        mapa_de_ambiente: Mapping[str, str] = {**valores_env, **os.environ}
    else:
        mapa_de_ambiente = ambiente

    validar_variaveis_legadas(mapa_de_ambiente)

    chave_opencode_go = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("OPENCODE_GO_API_KEY",)
    )
    chave_langsmith = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    )
    workspace_langsmith = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("LANGSMITH_WORKSPACE_ID", "LANGSMITH_TENANT_ID")
    )
    if ambiente is None and carregar_arquivo_env and workspace_langsmith:
        os.environ.setdefault("LANGSMITH_WORKSPACE_ID", workspace_langsmith)
    rastreamento_textual = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"), "false"
    )
    caminho_integral_textual = ler_variavel_com_alternativas(
        mapa_de_ambiente, ("CAMINHO_DO_INDICE_FAISS_INTEGRAL",)
    )

    return ConfiguracaoDoSistema(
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
        caminho_do_indice_vetorial_integral=converter_texto_para_caminho_opcional(
            caminho_integral_textual
        ),
        endereco_base_openfda=ler_variavel_com_alternativas(
            mapa_de_ambiente, ("URL_BASE_OPENFDA",), ENDERECO_BASE_PADRAO_OPENFDA
        ),
        porta_do_servico_interno=int(
            ler_variavel_com_alternativas(
                mapa_de_ambiente, ("PORTA_DO_SERVICO_INTERNO",), "0"
            )
        ),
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
        workspace_id_langsmith=workspace_langsmith,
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


def aplicar_configuracao_langsmith(
    configuracao: ConfiguracaoDoSistema,
    ambiente: MutableMapping[str, str] | None = None,
) -> bool:
    """Propaga variaveis de tracing do LangSmith para o ambiente do processo quando ativo."""
    if (
        not configuracao.rastreamento_langsmith_ativo
        or configuracao.chave_de_api_langsmith is None
    ):
        return False

    alvo = os.environ if ambiente is None else ambiente
    alvo["LANGSMITH_TRACING"] = "true"
    alvo["LANGSMITH_API_KEY"] = configuracao.chave_de_api_langsmith.get_secret_value()
    alvo["LANGSMITH_ENDPOINT"] = configuracao.endereco_langsmith
    alvo["LANGSMITH_PROJECT"] = configuracao.nome_do_projeto_langsmith
    if configuracao.workspace_id_langsmith:
        alvo["LANGSMITH_WORKSPACE_ID"] = configuracao.workspace_id_langsmith
    return True
