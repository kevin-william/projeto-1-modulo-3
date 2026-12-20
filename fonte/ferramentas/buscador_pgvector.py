"""Busca de bulas pela API REST do Supabase e funções PGVector."""

import hashlib
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from fonte.adaptadores.vetorizador_compativel import VetorizadorCompativelComBulas
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.configuracao.contratos_de_dominio import EstadoDaConsulta, OrigemDaEvidencia, ResultadoDeConsultaDeFonte
from fonte.ferramentas.ferramenta_busca_vetorial import (
    BuscaVetorialComEscopo, _extrair_advertencia_do_par, _padrao_de_mencao,
)

_PADRAO_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ErroDeConsultaPgVector(RuntimeError):
    pass


class ErroDeProcedenciaPgVector(ValueError):
    """Erro acionavel quando o acervo PGVector nao comprova procedencia integral."""


class MetadadosDoAcervoPgVector(BaseModel):
    versao: str
    quantidade: int
    tipo_de_acervo: str | None = None
    sha256_faiss: str | None = None
    sha256_metadados: str | None = None
    arquivo_metadados: str | None = None
    publicado_em_utc: str | None = None


def calcular_identidade_do_acervo(
    tipo_de_acervo: Literal["amostra", "integral"],
    sha256_faiss: str,
    sha256_metadados: str,
) -> str:
    """Deriva a identidade versionada do acervo a partir dos hashes do manifesto."""
    digest = hashlib.sha256(f"{sha256_faiss}:{sha256_metadados}".encode("utf-8")).hexdigest()
    return f"{tipo_de_acervo}-{digest}"


class TrechoRecuperado(BaseModel):
    span_id: str
    medicamento_normalizado: str
    nome_arquivo: str
    id_bula: str | None = None
    texto: str
    pontuacao: float


def cabecalhos_supabase(chave: str) -> dict[str, str]:
    cabecalhos = {"apikey": chave}
    if chave.startswith("ey") and chave.count(".") == 2:
        cabecalhos["Authorization"] = f"Bearer {chave}"
    return cabecalhos


def construir_buscador_pgvector(
    config: ConfiguracaoDoSistema,
    *,
    exigir_procedencia: bool = False,
) -> "BuscadorPgVector":
    chave = config.supabase_chave.get_secret_value() if config.supabase_chave else ""
    return BuscadorPgVector(
        config.supabase_url,
        chave,
        config.supabase_acervo,
        config.modo_do_indice_vetorial,
        exigir_procedencia=exigir_procedencia,
    )


class BuscadorPgVector(BuscaVetorialComEscopo):
    _rotulo_do_backend = "Supabase PGVector"

    def __init__(
        self, endereco: str, chave: str, acervo: str,
        modo_do_indice: Literal["amostra", "integral"] = "integral",
        *, cliente: httpx.Client | None = None,
        exigir_procedencia: bool = False,
    ) -> None:
        if not endereco or not chave or not acervo:
            raise ValueError("Informe SUPABASE_URL, SUPABASE_SECRET_KEY e SUPABASE_ACERVO.")
        self._endereco = endereco.rstrip("/") + "/rest/v1/rpc"
        self._cabecalhos = cabecalhos_supabase(chave)
        self._cliente_proprio = cliente is None
        self._cliente = cliente or httpx.Client(timeout=15)
        self._acervo = acervo
        self._modo_do_indice = modo_do_indice
        self._exigir_procedencia = exigir_procedencia
        self.metadados_validados: MetadadosDoAcervoPgVector | None = None
        self._origem = (
            OrigemDaEvidencia.ACERVO_INTEGRAL if modo_do_indice == "integral"
            else OrigemDaEvidencia.AMOSTRA_PORTATIL
        )
        self._vetorizador = VetorizadorCompativelComBulas()
        try:
            if exigir_procedencia:
                self.metadados_validados = self._validar_procedencia_estrita()
            nomes = TypeAdapter(list[str]).validate_python(self._rpc("catalogo_do_acervo_de_bulas", {}))
            if not nomes:
                raise ValueError("O acervo PGVector configurado ainda não foi publicado.")
        except BaseException:
            self.fechar()
            raise
        self.nomes_do_catalogo: tuple[str, ...] = tuple(sorted(set(nomes)))
        self._indexar_nomes(nomes)

    def _validar_procedencia_estrita(self) -> MetadadosDoAcervoPgVector:
        try:
            bruto = self._rpc("metadados_do_acervo_de_bulas", {})
        except httpx.HTTPStatusError as erro:
            if erro.response.status_code == 404:
                raise ErroDeProcedenciaPgVector(
                    "O host Supabase ainda nao possui a RPC 'metadados_do_acervo_de_bulas'. "
                    "Aplique a migracao aditiva '202612200001_procedencia_acervo_bulas.sql' "
                    "e registre os metadados da versao publicada antes de exigir procedencia estrita."
                ) from erro
            raise ErroDeProcedenciaPgVector(
                f"Falha ao consultar metadados de procedencia no PGVector (HTTP {erro.response.status_code})."
            ) from erro
        except (httpx.HTTPError, ValueError) as erro:
            raise ErroDeProcedenciaPgVector(
                "Falha ao consultar metadados de procedencia no PGVector."
            ) from erro

        if not isinstance(bruto, dict):
            raise ErroDeProcedenciaPgVector(
                "Acervo PGVector configurado nao possui metadados de procedencia publicados. "
                "Confirme a versao com o importador e registre a procedencia antes de prosseguir."
            )
        try:
            meta = MetadadosDoAcervoPgVector.model_validate(bruto)
        except ValidationError as erro:
            raise ErroDeProcedenciaPgVector(
                "Metadados de procedencia do acervo PGVector estao fora do esquema esperado."
            ) from erro

        if meta.versao != self._acervo:
            raise ErroDeProcedenciaPgVector(
                f"Versao de metadados PGVector diverge da configurada ({meta.versao} != {self._acervo})."
            )
        if meta.quantidade <= 0:
            raise ErroDeProcedenciaPgVector(
                "Metadados de procedencia PGVector informam contagem invalida."
            )
        if meta.tipo_de_acervo != "integral":
            raise ErroDeProcedenciaPgVector(
                f"Acervo PGVector '{self._acervo}' nao esta comprovado como 'integral' "
                f"(tipo registrado: {meta.tipo_de_acervo!r}). Prefixo ou nome isolados nao bastam."
            )
        if (
            not meta.sha256_faiss
            or not meta.sha256_metadados
            or not _PADRAO_SHA256.fullmatch(meta.sha256_faiss)
            or not _PADRAO_SHA256.fullmatch(meta.sha256_metadados)
        ):
            raise ErroDeProcedenciaPgVector(
                "Hashes SHA-256 de procedencia ausentes ou invalidos no PGVector."
            )
        identidade_esperada = calcular_identidade_do_acervo(
            "integral", meta.sha256_faiss, meta.sha256_metadados
        )
        if meta.versao != identidade_esperada:
            raise ErroDeProcedenciaPgVector(
                f"Identidade do acervo PGVector diverge dos hashes registrados "
                f"({meta.versao} != {identidade_esperada})."
            )
        return meta

    def fechar(self) -> None:
        """Fecha o cliente HTTP somente quando criado por esta instancia."""
        if self._cliente_proprio:
            self._cliente.close()

    def __enter__(self) -> "BuscadorPgVector":
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()

    def _rpc(self, nome: str, parametros: dict) -> Any:
        resposta = self._cliente.post(
            f"{self._endereco}/{nome}", headers=self._cabecalhos,
            json={"p_acervo": self._acervo, **parametros},
        )
        resposta.raise_for_status()
        return resposta.json()

    def buscar_trechos_com_pontuacao(
        self, consulta: str, quantidade_de_resultados: int = 4, *,
        nomes_permitidos: set[str] | None = None, termo_no_trecho: str | None = None,
        par_para_advertencia: tuple[str, str] | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        if not consulta.strip() or quantidade_de_resultados <= 0:
            return []
        quantidade = min(quantidade_de_resultados, 100)
        padrao = _padrao_de_mencao(termo_no_trecho) if termo_no_trecho else None
        try:
            dados = self._rpc("buscar_trechos_de_bulas", {
                "p_embedding": self._vetorizador.embed_query(consulta),
                "p_nomes": sorted(nomes_permitidos) if nomes_permitidos else None,
                "p_termo": padrao.pattern if padrao else None,
                "p_minimo": 0.05,
                "p_limite": min(quantidade * 4, 100) if par_para_advertencia else quantidade,
            })
            trechos = TypeAdapter(list[TrechoRecuperado]).validate_python(dados)
        except (httpx.HTTPError, ValidationError, ValueError) as erro:
            raise ErroDeConsultaPgVector("Falha na consulta ao acervo PGVector.") from erro
        resultados = [(t.pontuacao, t.model_dump(exclude={"pontuacao"})) for t in trechos[:quantidade]]
        if par_para_advertencia and len(resultados) > 1:
            padroes = tuple(_padrao_de_mencao(nome) for nome in par_para_advertencia)
            for i, trecho in enumerate(trechos):
                if excerto := _extrair_advertencia_do_par(trecho.texto, padroes):
                    posicao = i if i < len(resultados) else -1
                    resultados[posicao] = (
                        trecho.pontuacao,
                        trecho.model_dump(exclude={"pontuacao"}) | {"texto": excerto},
                    )
                    break
        return resultados

    def buscar_trechos_com_escopo(
        self, consulta: str, consulta_original: str, quantidade_de_resultados: int = 4,
    ) -> ResultadoDeConsultaDeFonte:
        try:
            return super().buscar_trechos_com_escopo(consulta, consulta_original, quantidade_de_resultados)
        except ErroDeConsultaPgVector:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL, origem=self._origem,
                mensagem_de_diagnostico="Acervo PGVector temporariamente indisponível.",
            )
