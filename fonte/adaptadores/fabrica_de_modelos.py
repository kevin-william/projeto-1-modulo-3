"""Fabrica que cria o modelo de linguagem pedido pela configuracao, sem troca silenciosa."""

from __future__ import annotations

import httpx
from langchain_core.language_models.chat_models import BaseChatModel

from fonte.adaptadores.adaptador_modelo_simulado import AdaptadorModeloSimulado
from fonte.adaptadores.adaptador_opencode_go import AdaptadorChatOpenCodeGo
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema


class ErroDeConfiguracaoDoModelo(ValueError):
    """A configuracao solicitada nao permite criar o modelo escolhido."""


class FabricaDeModelos:
    """`Factory` de modelos de chat: `simulado` ou `opencode_go`, sempre explicitos."""

    def criar_modelo_de_linguagem(
        self,
        configuracao: ConfiguracaoDoSistema,
        cliente_http: httpx.Client | None = None,
    ) -> BaseChatModel:
        """Cria o modelo escolhido; falha com erro claro se faltar credencial."""
        if configuracao.modo_de_execucao_do_modelo == "simulado":
            return self.criar_modelo_simulado()
        return self.criar_modelo_opencode_go(configuracao, cliente_http)

    def criar_modelo_simulado(self) -> AdaptadorModeloSimulado:
        """Cria o modelo simulado deterministico."""
        return AdaptadorModeloSimulado()

    def criar_modelo_opencode_go(
        self,
        configuracao: ConfiguracaoDoSistema,
        cliente_http: httpx.Client | None = None,
    ) -> AdaptadorChatOpenCodeGo:
        """Cria o adaptador real, exigindo a chave de API configurada."""
        if configuracao.chave_de_api_opencode_go is None:
            raise ErroDeConfiguracaoDoModelo(
                "O modo 'opencode_go' exige OPENCODE_GO_API_KEY. Para execucao offline, "
                "defina MODO_DE_EXECUCAO_DO_MODELO=simulado de forma explicita."
            )
        return AdaptadorChatOpenCodeGo(
            nome_do_modelo=configuracao.nome_do_modelo_opencode_go,
            endereco_base=configuracao.endereco_base_opencode_go,
            protocolo=configuracao.protocolo_opencode_go,
            chave_de_api=configuracao.chave_de_api_opencode_go,
            temperatura=configuracao.temperatura_do_modelo,
            limite_de_tokens_de_saida=configuracao.limite_de_tokens_de_saida,
            tempo_limite_em_segundos=configuracao.tempo_limite_em_segundos,
            cliente_http=cliente_http,
        )
