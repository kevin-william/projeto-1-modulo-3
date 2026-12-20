"""Fabrica que cria o modelo OpenCode Go real exigido pela configuracao."""

from __future__ import annotations

import httpx

from fonte.adaptadores.adaptador_opencode_go import AdaptadorChatOpenCodeGo
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema


class ErroDeConfiguracaoDoModelo(ValueError):
    """A configuracao solicitada nao permite criar o modelo OpenCode Go."""


class FabricaDeModelos:
    """`Factory` do modelo real `AdaptadorChatOpenCodeGo`."""

    def criar_modelo_de_linguagem(
        self,
        configuracao: ConfiguracaoDoSistema,
        cliente_http: httpx.Client | None = None,
    ) -> AdaptadorChatOpenCodeGo:
        """Cria o adaptador OpenCode Go real; falha com erro claro se faltar credencial."""
        return self.criar_modelo_opencode_go(configuracao, cliente_http)

    def criar_modelo_opencode_go(
        self,
        configuracao: ConfiguracaoDoSistema,
        cliente_http: httpx.Client | None = None,
    ) -> AdaptadorChatOpenCodeGo:
        """Cria o adaptador real, exigindo ``OPENCODE_GO_API_KEY``."""
        if configuracao.chave_de_api_opencode_go is None:
            raise ErroDeConfiguracaoDoModelo(
                "OPENCODE_GO_API_KEY e obrigatoria para criar o modelo OpenCode Go."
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
