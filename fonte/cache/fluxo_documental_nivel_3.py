"""Produz artefatos documentais compartilháveis sem contexto conversacional."""

from collections.abc import Callable, Sequence
import json

from fonte.cache.cache_analises_verificadas import (
    AnaliseDocumentalVerificada,
    EscopoDeConsultaDocumental,
    EvidenciaDocumentalCacheada,
    RepositorioDeAnalisesVerificadasSqlite,
    VersoesDeProcessamento,
)
from fonte.configuracao.contratos_de_dominio import ClassificacaoFactual, EvidenciaDocumental, OrigemDaEvidencia
from fonte.configuracao.protocolos_de_dominio import ValidadorDeCoerencia, VerificadorFactual
from fonte.ferramentas.escopo_de_evidencias import evidencia_corresponde_a_bula, evidencia_corresponde_a_interacao


class FluxoDocumentalNivel3:
    """Usa uma fonte documental explícita e verificadores desvinculados do turno."""

    def __init__(
        self,
        repositorio: RepositorioDeAnalisesVerificadasSqlite,
        consultar_evidencias: Callable[[EscopoDeConsultaDocumental], Sequence[EvidenciaDocumentalCacheada]],
        verificador_factual: VerificadorFactual,
        validador_de_coerencia: ValidadorDeCoerencia,
        versoes: VersoesDeProcessamento,
    ) -> None:
        self._repositorio = repositorio
        self._consultar_evidencias = consultar_evidencias
        self._verificador = verificador_factual
        self._validador = validador_de_coerencia
        self._versoes = versoes

    def obter_analise(self, escopo: EscopoDeConsultaDocumental) -> AnaliseDocumentalVerificada | None:
        chave = {
            "escopo": escopo.escopo,
            "medicamento_origem": escopo.medicamento_origem,
            "medicamento_destino": escopo.medicamento_destino,
            "simetrica": escopo.simetrica,
            "versoes": self._versoes,
            "proveniencia": "documental_isolado_v1",
        }
        armazenada = self._repositorio.consultar(**chave)
        if armazenada is not None:
            return armazenada

        evidencias = []
        extratos = {}
        par = (escopo.medicamento_origem, escopo.medicamento_destino)
        for item in sorted(self._consultar_evidencias(escopo), key=lambda item: item.model_dump_json()):
            documento = EvidenciaDocumental(**item.model_dump(include=set(EvidenciaDocumental.model_fields)))
            corresponde = (
                evidencia_corresponde_a_interacao(documento, [par]) if escopo.simetrica
                else evidencia_corresponde_a_bula(documento, *par)
            )
            if not corresponde:
                continue
            texto = (
                json.loads(documento.trecho_ou_dado).get("resumo_clinico", "")
                if documento.origem == OrigemDaEvidencia.CATALOGO_SQLITE
                else documento.trecho_ou_dado
            )
            if isinstance(texto, str) and texto.strip():
                extratos.setdefault(texto.strip(), None)
                evidencias.append(item.model_copy(update={
                    "medicamento_origem": par[0], "medicamento_destino": par[1],
                }))

        if not evidencias:
            return None
        resumo = "\n".join(extratos)
        documentos = [
            EvidenciaDocumental(**item.model_dump(include=set(EvidenciaDocumental.model_fields)))
            for item in evidencias
        ]
        factual = self._verificador.verificar(resumo, documentos)
        if not factual.aprovado or factual.classificacao_geral != ClassificacaoFactual.SUSTENTACAO:
            return None
        if not self._validador.validar(resumo, documentos).coerente:
            return None

        analise = AnaliseDocumentalVerificada(
            **chave, resumo_documental=resumo, evidencias=evidencias,
            obtido_em_utc=max(item.obtido_em_utc for item in evidencias),
            verificacao_factual_aprovada=True, coerencia_aprovada=True, independente_de_perfil=True,
        )
        if not self._repositorio.registrar(analise):
            return None
        return self._repositorio.consultar(**chave)
