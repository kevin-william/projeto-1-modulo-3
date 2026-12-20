"""Busca de bulas pela API REST do Supabase e funções PGVector."""

from typing import Any, Literal

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from fonte.adaptadores.vetorizador_compativel import VetorizadorCompativelComBulas
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.configuracao.contratos_de_dominio import EstadoDaConsulta, OrigemDaEvidencia, ResultadoDeConsultaDeFonte
from fonte.ferramentas.ferramenta_busca_vetorial import (
    BuscaVetorialComEscopo, _extrair_advertencia_do_par, _padrao_de_mencao,
)


class ErroDeConsultaPgVector(RuntimeError):
    pass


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


def construir_buscador_pgvector(config: ConfiguracaoDoSistema) -> "BuscadorPgVector":
    chave = config.supabase_chave.get_secret_value() if config.supabase_chave else ""
    return BuscadorPgVector(config.supabase_url, chave, config.supabase_acervo, config.modo_do_indice_vetorial)


class BuscadorPgVector(BuscaVetorialComEscopo):
    _rotulo_do_backend = "Supabase PGVector"

    def __init__(
        self, endereco: str, chave: str, acervo: str,
        modo_do_indice: Literal["amostra", "integral"] = "integral",
        *, cliente: httpx.Client | None = None,
    ) -> None:
        if not endereco or not chave or not acervo:
            raise ValueError("Informe SUPABASE_URL, SUPABASE_SECRET_KEY e SUPABASE_ACERVO.")
        self._endereco = endereco.rstrip("/") + "/rest/v1/rpc"
        self._cabecalhos = cabecalhos_supabase(chave)
        self._cliente_proprio = cliente is None
        self._cliente = cliente or httpx.Client(timeout=15)
        self._acervo = acervo
        self._modo_do_indice = modo_do_indice
        self._origem = (
            OrigemDaEvidencia.ACERVO_INTEGRAL if modo_do_indice == "integral"
            else OrigemDaEvidencia.AMOSTRA_PORTATIL
        )
        self._vetorizador = VetorizadorCompativelComBulas()
        try:
            nomes = TypeAdapter(list[str]).validate_python(self._rpc("catalogo_do_acervo_de_bulas", {}))
            if not nomes:
                raise ValueError("O acervo PGVector configurado ainda não foi publicado.")
        except BaseException:
            self.fechar()
            raise
        self._indexar_nomes(nomes)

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
