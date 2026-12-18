"""Produz artefatos documentais compartilháveis sem contexto conversacional."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json

from fonte.agente.respostas_documentais import selecionar_frase_da_bula
from fonte.cache.cache_analises_verificadas import (
    AnaliseDocumentalVerificada,
    EscopoDeConsultaDocumental,
    EvidenciaDocumentalCacheada,
    RepositorioDeAnalisesVerificadasSqlite,
    VersoesDeProcessamento,
)
from fonte.configuracao.contratos_de_dominio import (
    ClassificacaoFactual, EstadoDaConsulta, EvidenciaDocumental, OrigemDaEvidencia, ResultadoDeConsultaDeFonte,
)
from fonte.configuracao.protocolos_de_dominio import ValidadorDeCoerencia, VerificadorFactual
from fonte.ferramentas.escopo_de_evidencias import evidencia_corresponde_a_bula, evidencia_corresponde_a_interacao
from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss
from fonte.ferramentas.transformador_de_consulta import buscar_com_transformacao_de_consulta


def consulta_direcional_faiss(origem: str, destino: str) -> str:
    return f"O que diz a bula sobre interação de {origem} com {destino}?"


@dataclass(frozen=True)
class ResultadoDoFluxoDocumental:
    analise: AnaliseDocumentalVerificada | None = None
    busca_faiss_do_turno: ResultadoDeConsultaDeFonte | None = None


class FluxoDocumentalNivel3:
    """Usa uma fonte documental explícita e verificadores desvinculados do turno."""

    def __init__(
        self,
        repositorio: RepositorioDeAnalisesVerificadasSqlite,
        consultar_evidencias: Callable[[EscopoDeConsultaDocumental], Sequence[EvidenciaDocumentalCacheada]] | None,
        verificador_factual: VerificadorFactual,
        validador_de_coerencia: ValidadorDeCoerencia,
        versoes: VersoesDeProcessamento,
        *,
        buscador_faiss: BuscadorVetorialFaiss | None = None,
    ) -> None:
        self._repositorio = repositorio
        self._consultar_evidencias = consultar_evidencias
        self._verificador = verificador_factual
        self._validador = validador_de_coerencia
        self._versoes = versoes
        self._buscador_faiss = buscador_faiss

    @classmethod
    def para_bulas_faiss(
        cls,
        repositorio: RepositorioDeAnalisesVerificadasSqlite,
        buscador: BuscadorVetorialFaiss,
        verificador_factual: VerificadorFactual,
        validador_de_coerencia: ValidadorDeCoerencia,
        versoes: VersoesDeProcessamento,
    ) -> "FluxoDocumentalNivel3":
        manifesto = buscador.manifesto_validado
        if manifesto is None:
            raise ValueError("O piloto exige um índice FAISS com manifesto validado.")
        carga = json.dumps(manifesto.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        versoes = versoes.model_copy(update={
            "sha256_manifesto_faiss": hashlib.sha256(carga.encode()).hexdigest(),
            "versao_da_busca_faiss": "faiss-advertencias-v1",
        })

        return cls(repositorio, None, verificador_factual, validador_de_coerencia, versoes, buscador_faiss=buscador)

    def obter_analise(self, escopo: EscopoDeConsultaDocumental) -> AnaliseDocumentalVerificada | None:
        return self.executar(escopo).analise

    def executar(self, escopo: EscopoDeConsultaDocumental) -> ResultadoDoFluxoDocumental:
        piloto_faiss = self._versoes.sha256_manifesto_faiss is not None
        if piloto_faiss and (escopo.escopo != "consulta_direcional_bula" or escopo.simetrica):
            return ResultadoDoFluxoDocumental()
        if self._buscador_faiss is not None and not self._buscador_faiss.manifesto_ainda_vigente():
            return ResultadoDoFluxoDocumental()
        chave = {
            "escopo": escopo.escopo,
            "medicamento_origem": escopo.medicamento_origem,
            "medicamento_destino": escopo.medicamento_destino,
            "simetrica": escopo.simetrica,
            "versoes": self._versoes,
            "proveniencia": "bula_faiss_isolada_v1" if piloto_faiss else "documental_isolado_v1",
        }
        armazenada = self._repositorio.consultar(**chave)
        if armazenada is not None:
            return ResultadoDoFluxoDocumental(analise=armazenada)

        evidencias = []
        extratos = {}
        par = (escopo.medicamento_origem, escopo.medicamento_destino)
        busca = None
        itens: Sequence[EvidenciaDocumentalCacheada] = []
        if self._buscador_faiss is not None:
            busca, _ = buscar_com_transformacao_de_consulta(self._buscador_faiss, consulta_direcional_faiss(*par))
            if busca.estado == EstadoDaConsulta.DADOS_ENCONTRADOS:
                itens = [EvidenciaDocumentalCacheada(**item.model_dump(), medicamento_origem=par[0],
                                                    medicamento_destino=par[1]) for item in busca.evidencias]
        elif self._consultar_evidencias is not None:
            itens = sorted(self._consultar_evidencias(escopo), key=lambda item: item.model_dump_json())
        sem_analise = ResultadoDoFluxoDocumental(busca_faiss_do_turno=busca)
        for item in itens:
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
            return sem_analise
        documentos = [
            EvidenciaDocumental(**item.model_dump(include=set(EvidenciaDocumental.model_fields)))
            for item in evidencias
        ]
        resumo = selecionar_frase_da_bula(documentos, par[1]) if piloto_faiss else "\n".join(extratos)
        if resumo is None:
            return sem_analise
        # Quebras de linha da extração de PDF podem cortar uma frase no meio.
        # A normalização usada na verificação não altera os trechos persistidos.
        documentos_para_verificacao = [
            item.model_copy(update={"trecho_ou_dado": " ".join(item.trecho_ou_dado.split())})
            for item in documentos
        ] if piloto_faiss else documentos
        factual = self._verificador.verificar(resumo, documentos_para_verificacao)
        if not factual.aprovado or factual.classificacao_geral != ClassificacaoFactual.SUSTENTACAO:
            return sem_analise
        if not self._validador.validar(resumo, documentos_para_verificacao).coerente:
            return sem_analise

        analise = AnaliseDocumentalVerificada(
            **chave, resumo_documental=resumo, evidencias=evidencias,
            obtido_em_utc=max(item.obtido_em_utc for item in evidencias),
            verificacao_factual_aprovada=True, coerencia_aprovada=True, independente_de_perfil=True,
        )
        if not self._repositorio.registrar(analise):
            return sem_analise
        return ResultadoDoFluxoDocumental(self._repositorio.consultar(**chave), busca)
