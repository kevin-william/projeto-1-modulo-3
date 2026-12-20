"""Suporte deterministico e offline para testes sobre as classes de producao.

Todos os construtores deste modulo atuam nas fronteiras de I/O (transporte HTTP
em memoria, carregadores leves de Transformers e indices FAISS em ``tmp_path``),
sem credenciais nem acesso a rede externa.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import faiss
import httpx
import numpy as np
import torch

from fonte.adaptadores.adaptador_opencode_go import AdaptadorChatOpenCodeGo
from fonte.adaptadores.vetorizador_compativel import (
    DIMENSAO_DO_VETOR,
    VetorizadorCompativelComBulas,
)
from fonte.cache.manifesto_indice_faiss import (
    VERSAO_SEGMENTADOR_PADRAO,
    gerar_e_salvar_manifesto_faiss,
)
from fonte.ferramentas.buscador_pgvector import BuscadorPgVector
from fonte.ferramentas.ferramenta_api_externa import ClienteOpenFdaDrugLabel
from fonte.verificacao.verificador_factual import (
    InferenciaPorModelo,
    VerificadorFactualPorInferencia,
)

CHAVE_DE_TESTE_OPENCODE = "chave-teste-offline-opencode"
URL_ANTHROPIC_DE_TESTE = "https://exemplo.invalido/anthropic/v1"
URL_OPENAI_DE_TESTE = "https://exemplo.invalido/openai/v1"
URL_SUPABASE_DE_TESTE = "https://exemplo.invalido"

ID2LABEL_NLI_PADRAO = {0: "entailment", 1: "neutral", 2: "contradiction"}

ManipuladorHttp = Callable[[httpx.Request], httpx.Response]


# ---------------------------------------------------------------------------
# Respostas HTTP e controle sequencial
# ---------------------------------------------------------------------------


def criar_manipulador_sequencial(
    respostas: Sequence[httpx.Response | Exception | Callable[[httpx.Request], httpx.Response]],
    *,
    repetir_ultima: bool = False,
    rotulo: str = "transporte",
) -> ManipuladorHttp:
    """Entrega respostas em ordem e falha em chamadas extras salvo ``repetir_ultima``."""
    fila = list(respostas)
    if not fila:
        raise ValueError("Informe ao menos uma resposta para o manipulador sequencial.")
    indice = 0

    def manipulador(requisicao: httpx.Request) -> httpx.Response:
        nonlocal indice
        if indice >= len(fila):
            if repetir_ultima:
                item = fila[-1]
            else:
                raise AssertionError(
                    f"{rotulo}: chamada HTTP extra #{indice + 1} "
                    f"(esperadas {len(fila)}) para {requisicao.method} {requisicao.url}."
                )
        else:
            item = fila[indice]
            indice += 1

        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(requisicao)
        return item

    return manipulador


def resposta_anthropic_texto(texto: str, *, modelo: str = "modelo-teste") -> httpx.Response:
    """Payload Anthropic Messages de encerramento com texto."""
    return httpx.Response(
        200,
        json={
            "model": modelo,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": texto}],
            "usage": {"input_tokens": 12, "output_tokens": 6},
        },
    )


def resposta_anthropic_tool_use(
    nome_da_ferramenta: str,
    argumentos: dict[str, Any],
    *,
    identificador: str = "toolu_01",
    modelo: str = "modelo-teste",
) -> httpx.Response:
    """Payload Anthropic Messages solicitando uma chamada de ferramenta."""
    return httpx.Response(
        200,
        json={
            "model": modelo,
            "stop_reason": "tool_use",
            "content": [
                {
                    "type": "tool_use",
                    "id": identificador,
                    "name": nome_da_ferramenta,
                    "input": argumentos,
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )


def resposta_openai_texto(texto: str, *, modelo: str = "modelo-teste") -> httpx.Response:
    """Payload OpenAI Chat Completions com resposta textual."""
    return httpx.Response(
        200,
        json={
            "model": modelo,
            "choices": [{"finish_reason": "stop", "message": {"content": texto}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
        },
    )


def resposta_openai_tool_calls(
    nome_da_ferramenta: str,
    argumentos: dict[str, Any],
    *,
    identificador: str = "call_01",
    modelo: str = "modelo-teste",
) -> httpx.Response:
    """Payload OpenAI Chat Completions solicitando uma chamada de ferramenta."""
    return httpx.Response(
        200,
        json={
            "model": modelo,
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": identificador,
                                "type": "function",
                                "function": {
                                    "name": nome_da_ferramenta,
                                    "arguments": json.dumps(argumentos, ensure_ascii=False),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


@dataclass
class AdaptadorControlado:
    """Agrupa o adaptador real, as requisicoes capturadas e o cliente HTTP proprio."""

    adaptador: AdaptadorChatOpenCodeGo
    cliente_http: httpx.Client
    requisicoes: list[httpx.Request] = field(default_factory=list)

    def fechar(self) -> None:
        self.cliente_http.close()

    def __enter__(self) -> AdaptadorControlado:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()


def criar_adaptador_opencode_go_controlado(
    protocolo: Literal["anthropic", "openai"],
    manipulador: ManipuladorHttp,
    *,
    chave_de_api: str = CHAVE_DE_TESTE_OPENCODE,
    nome_do_modelo: str = "modelo-teste",
) -> AdaptadorControlado:
    """Instancia ``AdaptadorChatOpenCodeGo`` real com ``httpx.MockTransport``."""
    requisicoes: list[httpx.Request] = []

    def registrar_e_responder(requisicao: httpx.Request) -> httpx.Response:
        requisicoes.append(requisicao)
        return manipulador(requisicao)

    cliente_http = httpx.Client(transport=httpx.MockTransport(registrar_e_responder))
    endereco = URL_ANTHROPIC_DE_TESTE if protocolo == "anthropic" else URL_OPENAI_DE_TESTE
    adaptador = AdaptadorChatOpenCodeGo(
        endereco_base=endereco,
        protocolo=protocolo,
        chave_de_api=chave_de_api,
        nome_do_modelo=nome_do_modelo,
        cliente_http=cliente_http,
    )
    return AdaptadorControlado(
        adaptador=adaptador,
        cliente_http=cliente_http,
        requisicoes=requisicoes,
    )


@dataclass
class ClienteOpenFdaControlado:
    """Agrupa o cliente openFDA real e o transporte controlado."""

    cliente: ClienteOpenFdaDrugLabel
    cliente_http: httpx.Client
    requisicoes: list[httpx.Request] = field(default_factory=list)

    def fechar(self) -> None:
        self.cliente_http.close()

    def __enter__(self) -> ClienteOpenFdaControlado:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()


def criar_cliente_openfda_controlado(
    manipulador: ManipuladorHttp,
    *,
    modo_de_execucao: Literal["real", "simulado"] = "real",
) -> ClienteOpenFdaControlado:
    """Instancia ``ClienteOpenFdaDrugLabel`` com ``httpx.MockTransport``."""
    requisicoes: list[httpx.Request] = []

    def registrar_e_responder(requisicao: httpx.Request) -> httpx.Response:
        requisicoes.append(requisicao)
        return manipulador(requisicao)

    cliente_http = httpx.Client(transport=httpx.MockTransport(registrar_e_responder))
    cliente = ClienteOpenFdaDrugLabel(
        modo_de_execucao=modo_de_execucao,
        cliente_http=cliente_http,
    )
    return ClienteOpenFdaControlado(
        cliente=cliente,
        cliente_http=cliente_http,
        requisicoes=requisicoes,
    )


def resposta_openfda_bula(
    *,
    identificador: str = "bula-fda-001",
    data_efetiva: str = "20260201",
    boxed_warning: Sequence[str] | None = None,
    drug_interactions: Sequence[str] | None = None,
    warnings: Sequence[str] | None = None,
) -> httpx.Response:
    """Payload JSON minimo valido da API openFDA Drug Label."""
    registro: dict[str, Any] = {
        "id": identificador,
        "effective_time": data_efetiva,
    }
    if boxed_warning is not None:
        registro["boxed_warning"] = list(boxed_warning)
    if drug_interactions is not None:
        registro["drug_interactions"] = list(drug_interactions)
    if warnings is not None:
        registro["warnings"] = list(warnings)
    return httpx.Response(200, json={"results": [registro]})


@dataclass
class BuscadorPgVectorControlado:
    """Agrupa o ``BuscadorPgVector`` real e o cliente HTTP REST/RPC controlado."""

    buscador: BuscadorPgVector
    cliente_http: httpx.Client
    requisicoes: list[httpx.Request] = field(default_factory=list)

    def fechar(self) -> None:
        self.cliente_http.close()

    def __enter__(self) -> BuscadorPgVectorControlado:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()


def criar_buscador_pgvector_controlado(
    manipulador_rpc: Callable[[str, dict[str, Any], httpx.Request], httpx.Response],
    *,
    endereco: str = URL_SUPABASE_DE_TESTE,
    chave: str = "chave-teste-supabase",
    acervo: str = "integral-teste",
    modo_do_indice: Literal["amostra", "integral"] = "integral",
) -> BuscadorPgVectorControlado:
    """Instancia ``BuscadorPgVector`` real sobre transporte REST/RPC em memoria."""
    requisicoes: list[httpx.Request] = []

    def rotear(requisicao: httpx.Request) -> httpx.Response:
        requisicoes.append(requisicao)
        nome_rpc = requisicao.url.path.rstrip("/").split("/")[-1]
        corpo = json.loads(requisicao.content.decode("utf-8")) if requisicao.content else {}
        return manipulador_rpc(nome_rpc, corpo, requisicao)

    cliente_http = httpx.Client(transport=httpx.MockTransport(rotear))
    buscador = BuscadorPgVector(
        endereco,
        chave,
        acervo,
        modo_do_indice=modo_do_indice,
        cliente=cliente_http,
    )
    return BuscadorPgVectorControlado(
        buscador=buscador,
        cliente_http=cliente_http,
        requisicoes=requisicoes,
    )


# ---------------------------------------------------------------------------
# NLI leve com carregadores injetados e logits Torch (sem download)
# ---------------------------------------------------------------------------


class _TokenizadorLeveDeTeste:
    """Tokenizador minimo sem estado compartilhado para testes de fronteira NLI.

    Nao substitui o tokenizador real em testes de overflow de tokens.
    """

    def __call__(self, premissa: str, hipotese: str, **_: Any) -> dict[str, Any]:
        return {
            "pares": [(premissa, hipotese)],
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
        }


class _ModeloNliLeveDeTeste:
    """Modelo leve que devolve logits Torch deterministicos via callback."""

    def __init__(
        self,
        funcao_logits: Callable[[str, str], Sequence[float]],
        *,
        id2label: dict[int, str] | None = None,
    ) -> None:
        self._funcao_logits = funcao_logits
        self.config = SimpleNamespace(id2label=dict(id2label or ID2LABEL_NLI_PADRAO))
        self.em_eval = False

    def eval(self) -> _ModeloNliLeveDeTeste:
        self.em_eval = True
        return self

    def __call__(self, *, pares: list[tuple[str, str]], **_: Any) -> SimpleNamespace:
        linhas = [list(self._funcao_logits(premissa, hipotese)) for premissa, hipotese in pares]
        return SimpleNamespace(logits=torch.tensor(linhas, dtype=torch.float32))


def logits_para_rotulo(rotulo: Literal["entailment", "neutral", "contradiction"]) -> tuple[float, float, float]:
    """Retorna logits com alta confianca (softmax > 0.99) no indice padrao."""
    mapa = {
        "entailment": (6.0, -2.0, -2.0),
        "neutral": (-2.0, 6.0, -2.0),
        "contradiction": (-2.0, -2.0, 6.0),
    }
    return mapa[rotulo]


def criar_estrategia_nli_controlada(
    funcao_logits: Callable[[str, str], Sequence[float]] | Literal["entailment", "neutral", "contradiction"] = "entailment",
    *,
    nome: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    revisao: str = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
    diretorio_de_cache: Path | str | None = None,
    permitir_download: bool = False,
    falhar_ao_carregar: Exception | None = None,
) -> InferenciaPorModelo:
    """Constroi ``InferenciaPorModelo`` real com carregadores leves em memoria."""
    if isinstance(funcao_logits, str):
        valores_fixos = logits_para_rotulo(funcao_logits)
        callback: Callable[[str, str], Sequence[float]] = lambda _p, _h: valores_fixos
    else:
        callback = funcao_logits

    def carregar_tok(_origem: str, **_: Any) -> _TokenizadorLeveDeTeste:
        if falhar_ao_carregar is not None:
            raise falhar_ao_carregar
        return _TokenizadorLeveDeTeste()

    def carregar_mod(_origem: str, **_: Any) -> _ModeloNliLeveDeTeste:
        if falhar_ao_carregar is not None:
            raise falhar_ao_carregar
        return _ModeloNliLeveDeTeste(callback)

    return InferenciaPorModelo(
        nome=nome,
        revisao=revisao,
        diretorio_de_cache=diretorio_de_cache,
        permitir_download=permitir_download,
        carregador_tokenizador=carregar_tok,
        carregador_modelo=carregar_mod,
    )


def criar_verificador_nli_controlado(
    funcao_logits: Callable[[str, str], Sequence[float]] | Literal["entailment", "neutral", "contradiction"] = "entailment",
    *,
    limiar: float = 0.75,
    falhar_ao_carregar: Exception | None = None,
) -> VerificadorFactualPorInferencia:
    """Constroi ``VerificadorFactualPorInferencia`` real com logits controlados."""
    estrategia = criar_estrategia_nli_controlada(
        funcao_logits,
        falhar_ao_carregar=falhar_ao_carregar,
    )
    return VerificadorFactualPorInferencia(estrategia, limiar=limiar)


# ---------------------------------------------------------------------------
# Indice FAISS integral temporario (1024d)
# ---------------------------------------------------------------------------


TRECHOS_FAISS_PADRAO: tuple[dict[str, Any], ...] = (
    {
        "span_id": "bula-varfarina-01",
        "id_bula": "bula-001",
        "nome_arquivo": "varfarina.pdf",
        "medicamento_normalizado": "varfarina",
        "texto": "O uso concomitante de varfarina e ibuprofeno aumenta o risco de sangramento grave.",
    },
    {
        "span_id": "bula-ibuprofeno-01",
        "id_bula": "bula-002",
        "nome_arquivo": "ibuprofeno.pdf",
        "medicamento_normalizado": "ibuprofeno",
        "texto": "Ibuprofeno deve ser evitado em pacientes em uso de anticoagulantes como varfarina.",
    },
    {
        "span_id": "bula-omeprazol-01",
        "id_bula": "bula-003",
        "nome_arquivo": "omeprazol.pdf",
        "medicamento_normalizado": "omeprazol",
        "texto": "Omeprazol pode reduzir a ativacao e a eficacia antiplaquetaria do clopidogrel.",
    },
)


def _gravar_indice_faiss_integral(
    diretorio: Path,
    trechos: Sequence[dict[str, Any]] | None,
    *,
    gerar_manifesto: bool,
) -> tuple[Path, Path, Path | None]:
    pasta = Path(diretorio)
    pasta.mkdir(parents=True, exist_ok=True)
    lista_bruta = list(TRECHOS_FAISS_PADRAO if trechos is None else trechos)
    if not lista_bruta:
        raise ValueError("Informe ao menos um trecho para gerar o indice FAISS de teste.")

    trechos_normalizados: list[dict[str, Any]] = []
    for posicao, item in enumerate(lista_bruta):
        trecho = dict(item)
        trecho["posicao_faiss"] = posicao
        trecho.setdefault("span_id", f"span-{posicao:04d}")
        trecho.setdefault("id_bula", f"bula-{posicao:04d}")
        trechos_normalizados.append(trecho)

    vetorizador = VetorizadorCompativelComBulas()
    matriz = vetorizador.gerar_matriz_de_vetores(
        [str(item["texto"]) for item in trechos_normalizados]
    )
    indice = faiss.IndexFlatIP(DIMENSAO_DO_VETOR)
    indice.add(np.ascontiguousarray(matriz, dtype=np.float32))

    caminho_faiss = pasta / "piloto_jev.faiss"
    caminho_json = pasta / "piloto_jev_chunks.json"
    faiss.write_index(indice, str(caminho_faiss))
    caminho_json.write_text(
        json.dumps({"chunks": trechos_normalizados}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    caminho_manifesto: Path | None = None
    if gerar_manifesto:
        gerar_e_salvar_manifesto_faiss(
            pasta,
            "integral",
            caminho_faiss=caminho_faiss,
            caminho_metadados=caminho_json,
            quantidade_de_vetores=len(trechos_normalizados),
            versao_do_segmentador=VERSAO_SEGMENTADOR_PADRAO,
        )
        caminho_manifesto = pasta / "piloto_jev_manifesto.json"

    return caminho_faiss, caminho_json, caminho_manifesto


def criar_indice_faiss_integral_temporario(
    diretorio: Path,
    trechos: Sequence[dict[str, Any]] | None = None,
) -> tuple[Path, Path, Path]:
    """Gera ``piloto_jev.faiss`` 1024d, metadados e manifesto integral em ``diretorio``."""
    caminho_faiss, caminho_json, caminho_manifesto = _gravar_indice_faiss_integral(
        diretorio, trechos, gerar_manifesto=True
    )
    assert caminho_manifesto is not None
    return caminho_faiss, caminho_json, caminho_manifesto


def criar_indice_faiss_integral_sem_manifesto_temporario(
    diretorio: Path,
    trechos: Sequence[dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """Gera ``piloto_jev.faiss`` e metadados propositalmente sem manifesto."""
    caminho_faiss, caminho_json, _ = _gravar_indice_faiss_integral(
        diretorio, trechos, gerar_manifesto=False
    )
    return caminho_faiss, caminho_json
