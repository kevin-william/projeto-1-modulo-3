"""Servico HTTP interno em loopback (background thread) para protocolo clinico local."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import httpx
from langchain_core.tools import BaseTool, tool

from fonte.configuracao.contratos_de_dominio import (
    EstadoDaConsulta,
    EvidenciaDocumental,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import ClienteProtocoloInterno
from fonte.ferramentas.ferramentas_fixas import gerar_chave_canonica_do_par

REGRAS_DE_PROTOCOLO_CLINICO: dict[str, dict[str, str]] = {
    "ibuprofeno::varfarina": {
        "nivel_de_gravidade": "grave",
        "conduta": "Evitar associacao; monitorar sangramento e considerar alternativa sem acao antiplaquetaria.",
        "proveniencia": "Protocolo clinico interno v1.0 - Anticoagulacao e AINEs",
    },
    "acido acetilsalicilico::varfarina": {
        "nivel_de_gravidade": "grave",
        "conduta": "Associacao de alto risco hemorragico; requer justificativa medica estrita e monitoramento.",
        "proveniencia": "Protocolo clinico interno v1.0 - Anticoagulacao e Salicilatos",
    },
    "clopidogrel::omeprazol": {
        "nivel_de_gravidade": "grave",
        "conduta": "Substituir omeprazol por inibidor da bomba de protons com menor inibicao de CYP2C19 quando indicado.",
        "proveniencia": "Protocolo clinico interno v1.0 - Antiagregantes Plaquetarios",
    },
    "etoricoxibe::varfarina": {
        "nivel_de_gravidade": "moderada",
        "conduta": "Monitorar razao normalizada internacional ao iniciar ou ajustar dose de etoricoxibe.",
        "proveniencia": "Protocolo clinico interno v1.0 - Inibidores Seletivos COX-2",
    },
}


def criar_manipulador_de_protocolo() -> type[BaseHTTPRequestHandler]:
    """Cria classe handler HTTP isolada para responder consultas ao protocolo interno."""

    class ManipuladorDeProtocolo(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            analise_url = urlparse(self.path)
            if analise_url.path != "/protocolo/severidade":
                self._enviar_json(404, {"erro": "rota_nao_encontrada"})
                return
            parametros = parse_qs(analise_url.query)
            origem = parametros.get("origem", [""])[0]
            destino = parametros.get("destino", [""])[0]
            chave = gerar_chave_canonica_do_par(origem, destino)
            regra = REGRAS_DE_PROTOCOLO_CLINICO.get(chave)
            if regra is None:
                self._enviar_json(
                    200,
                    {
                        "estado": "ausencia_de_dados",
                        "chave_canonica": chave,
                        "mensagem": "Regra ausente no protocolo interno: informacao insuficiente.",
                    },
                )
                return
            self._enviar_json(
                200,
                {
                    "estado": "dados_encontrados",
                    "chave_canonica": chave,
                    **regra,
                },
            )

        def _enviar_json(self, status: int, corpo: dict[str, str]) -> None:
            conteudo = json.dumps(corpo, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(conteudo)))
            self.end_headers()
            self.wfile.write(conteudo)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ManipuladorDeProtocolo


class ServidorDeProtocoloClinicoInterno:
    """Gerencia o ciclo de vida do servidor HTTP interno em loopback e thread daemon."""

    def __init__(self, porta: int = 0) -> None:
        self._porta_solicitada = porta
        self._servidor: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def porta_ativa(self) -> int:
        if self._servidor is None:
            raise RuntimeError("Servidor de protocolo interno nao esta em execucao.")
        return int(self._servidor.server_port)

    @property
    def endereco_base(self) -> str:
        return f"http://127.0.0.1:{self.porta_ativa}"

    @property
    def em_execucao(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def iniciar(self) -> str:
        """Inicia o servidor HTTP em background thread e retorna sua URL base."""
        if self._servidor is not None:
            return self.endereco_base
        self._servidor = HTTPServer(("127.0.0.1", self._porta_solicitada), criar_manipulador_de_protocolo())
        self._thread = threading.Thread(
            target=self._servidor.serve_forever,
            name="servidor-protocolo-interno",
            daemon=True,
        )
        self._thread.start()
        return self.endereco_base

    def encerrar(self) -> None:
        """Encerra de forma limpa o servidor HTTP e aguarda o termino da thread."""
        if self._servidor is None:
            return
        self._servidor.shutdown()
        self._servidor.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._servidor = None
        self._thread = None


class ClienteHttpProtocoloInterno:
    """Implementa `ClienteProtocoloInterno` via `httpx` sobre o servico em loopback."""

    def __init__(
        self,
        endereco_base: str,
        tempo_limite_em_segundos: float = 5.0,
        cliente_http: httpx.Client | None = None,
    ) -> None:
        self._endereco_base = endereco_base.rstrip("/")
        self._tempo_limite_em_segundos = tempo_limite_em_segundos
        self._cliente_http = cliente_http

    def consultar_severidade(
        self,
        medicamento_origem: str,
        medicamento_destino: str,
    ) -> ResultadoDeConsultaDeFonte:
        """Consulta severidade e conduta no protocolo clinico interno."""
        cliente = self._cliente_http or httpx.Client(timeout=self._tempo_limite_em_segundos)
        try:
            resposta = cliente.get(
                f"{self._endereco_base}/protocolo/severidade",
                params={"origem": medicamento_origem, "destino": medicamento_destino},
            )
        except httpx.HTTPError as erro:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.REGRA_INTERNA,
                mensagem_de_diagnostico=(
                    f"Servico de protocolo interno indisponivel ({type(erro).__name__})."
                ),
            )
        finally:
            if self._cliente_http is None:
                cliente.close()

        if resposta.status_code != 200:
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.INDISPONIVEL,
                origem=OrigemDaEvidencia.REGRA_INTERNA,
                mensagem_de_diagnostico=(
                    f"Servico interno retornou HTTP {resposta.status_code}."
                ),
            )

        dados = resposta.json()
        if dados.get("estado") != "dados_encontrados":
            return ResultadoDeConsultaDeFonte(
                estado=EstadoDaConsulta.AUSENCIA_DE_DADOS,
                origem=OrigemDaEvidencia.REGRA_INTERNA,
                mensagem_de_diagnostico=str(
                    dados.get("mensagem", "Informacao insuficiente no protocolo interno.")
                ),
            )

        chave = str(dados["chave_canonica"])
        return ResultadoDeConsultaDeFonte(
            estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
            origem=OrigemDaEvidencia.REGRA_INTERNA,
            evidencias=[
                EvidenciaDocumental(
                    identificador=f"protocolo-interno-{chave}",
                    referencia=str(dados["proveniencia"]),
                    trecho_ou_dado=(
                        f"Gravidade {dados['nivel_de_gravidade']}: {dados['conduta']}"
                    ),
                    origem=OrigemDaEvidencia.REGRA_INTERNA,
                )
            ],
        )


def construir_ferramenta_protocolo_interno(cliente: ClienteProtocoloInterno) -> BaseTool:
    """Constroi ferramenta `@tool` ligada ao cliente de protocolo interno recebido."""

    @tool
    def consultar_protocolo_clinico_interno(
        medicamento_origem: str,
        medicamento_destino: str,
    ) -> str:
        """[API Interna] Consulta protocolo clinico local de severidade para um par de farmacos."""
        resultado = cliente.consultar_severidade(medicamento_origem, medicamento_destino)
        return resultado.model_dump_json()

    return consultar_protocolo_clinico_interno
