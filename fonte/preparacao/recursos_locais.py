"""Preparacao e validacao previa de banco SQLite, indice FAISS e modelo NLI local."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fonte.cache.manifesto_indice_faiss import (
    gerar_e_salvar_manifesto_faiss,
    validar_manifesto_faiss,
)
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.configuracao.cache_de_modelos import localizar_snapshot_local
from fonte.ferramentas.buscador_pgvector import (
    ErroDeProcedenciaPgVector,
    construir_buscador_pgvector,
)
from fonte.ferramentas.ferramenta_busca_vetorial import (
    BuscadorVetorialFaiss,
    ErroDeIndiceVetorial,
    resolver_arquivos_do_indice,
)
from fonte.memoria.catalogo_medicamentos_faiss import (
    ErroDeSincronizacaoDeCatalogo,
    sincronizar_catalogo_de_medicamentos_do_indice,
    sincronizar_catalogo_de_medicamentos_pgvector,
)
from fonte.memoria.conciliador_medicamentos_snapshot import (
    ErroDeSnapshotDeMedicamentos,
    importar_snapshot_anvisa_csv,
)
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados


class ErroDePreparacaoDeRecursoLocal(RuntimeError):
    """Erro acionavel durante a preparacao ou validacao de recursos locais."""


@dataclass(frozen=True)
class ResultadoDaPreparacaoDeRecursosLocais:
    """Resumo estruturado da validacao/preparo de recursos locais."""

    caminho_banco: Path
    modo_do_indice_vetorial: str
    diretorio_do_indice_vetorial: Path | None
    total_de_vetores_faiss: int
    modo_de_verificacao_factual: str
    modelo_nli_preparado: bool
    diretorio_de_cache_de_modelos: Path
    mensagens: list[str] = field(default_factory=list)
    total_de_medicamentos_no_catalogo: int = 0
    status_sincronizacao_catalogo: str = ""
    backend_do_indice_vetorial: str = "faiss"


def validar_indice_vetorial_configurado(
    configuracao: ConfiguracaoDoSistema,
    *,
    atualizar_manifesto: bool = True,
) -> tuple[Path, int]:
    """Valida o indice FAISS e seu manifesto verificavel sem duplicar artefatos."""
    modo = configuracao.modo_do_indice_vetorial
    if modo == "integral":
        diretorio = configuracao.caminho_do_indice_vetorial_integral
        if diretorio is None:
            raise ErroDePreparacaoDeRecursoLocal(
                "MODO_DO_INDICE_VETORIAL=integral exige CAMINHO_DO_INDICE_FAISS_INTEGRAL definido. "
                "O indice integral e um artefato externo sem origem de download definida no projeto: "
                "forneca o diretorio local contendo 'piloto_jev.faiss' e 'piloto_jev_chunks.json' "
                "ou configure MODO_DO_INDICE_VETORIAL=amostra."
            )
    else:
        diretorio = configuracao.caminho_do_indice_vetorial_amostra

    caminho_faiss, caminho_json = resolver_arquivos_do_indice(diretorio, modo)
    try:
        estado_manifesto = validar_manifesto_faiss(
            diretorio,
            modo,
            caminho_faiss=caminho_faiss,
            caminho_metadados=caminho_json,
        )
        buscador = BuscadorVetorialFaiss(
            diretorio_do_indice=diretorio,
            modo_do_indice=modo,
            validar_manifesto=(estado_manifesto.estado == "hit" or not atualizar_manifesto),
            exigir_manifesto=not atualizar_manifesto,
        )
        if estado_manifesto.estado != "hit" and atualizar_manifesto:
            gerar_e_salvar_manifesto_faiss(
                diretorio,
                modo,
                caminho_faiss=caminho_faiss,
                caminho_metadados=caminho_json,
                quantidade_de_vetores=buscador.total_de_vetores,
            )
    except ErroDeIndiceVetorial as erro:
        orientacao_integral = (
            " O indice integral nao possui download automatico; disponibilize os arquivos "
            f"'{caminho_faiss.name}' e '{caminho_json.name}' em '{diretorio}' "
            "ou altere MODO_DO_INDICE_VETORIAL=amostra."
            if modo == "integral"
            else f" Verifique se '{caminho_faiss}' e '{caminho_json}' estao integros."
        )
        raise ErroDePreparacaoDeRecursoLocal(
            f"Falha ao validar indice FAISS ({modo}) em '{diretorio}': {erro}.{orientacao_integral}"
        ) from erro

    return diretorio, buscador.total_de_vetores


def _resolver_carregadores_transformers(
    carregador_tokenizador: Callable[..., Any] | None,
    carregador_modelo: Callable[..., Any] | None,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    if carregador_tokenizador is not None and carregador_modelo is not None:
        return carregador_tokenizador, carregador_modelo
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    return (
        carregador_tokenizador or AutoTokenizer.from_pretrained,
        carregador_modelo or AutoModelForSequenceClassification.from_pretrained,
    )


def preparar_modelo_nli_local(
    nome_do_modelo: str,
    revisao: str,
    diretorio_de_cache: Path,
    *,
    apenas_validar: bool = False,
    carregador_tokenizador: Callable[..., Any] | None = None,
    carregador_modelo: Callable[..., Any] | None = None,
) -> Path:
    """Baixa (quando solicitado) e valida offline o modelo e o tokenizador NLI."""
    cache = Path(diretorio_de_cache)
    cache.mkdir(parents=True, exist_ok=True)
    carregador_tok, carregador_mod = _resolver_carregadores_transformers(
        carregador_tokenizador, carregador_modelo
    )

    if not apenas_validar:
        try:
            carregador_tok(
                nome_do_modelo,
                revision=revisao,
                cache_dir=str(cache),
                local_files_only=False,
            )
            carregador_mod(
                nome_do_modelo,
                revision=revisao,
                cache_dir=str(cache),
                local_files_only=False,
            )
        except Exception as erro:
            raise ErroDePreparacaoDeRecursoLocal(
                f"Falha ao baixar modelo NLI '{nome_do_modelo}' (revisao {revisao}) para '{cache}' "
                f"({type(erro).__name__}). Verifique conexao com a internet e espaco em disco "
                "e execute novamente scripts/preparar_recursos_locais.py."
            ) from erro

    # Validacao obrigatoria de integridade por carregamento estritamente local
    try:
        snapshot = localizar_snapshot_local(nome_do_modelo, revisao, cache)
        origem_local = str(snapshot) if snapshot is not None else nome_do_modelo
        tokenizador = carregador_tok(
            origem_local,
            revision=revisao,
            cache_dir=str(cache),
            local_files_only=True,
        )
        modelo = carregador_mod(
            origem_local,
            revision=revisao,
            cache_dir=str(cache),
            local_files_only=True,
        )
        if tokenizador is None or modelo is None:
            raise ValueError("Artefatos locais retornaram valor vazio.")
    except Exception as erro:
        raise ErroDePreparacaoDeRecursoLocal(
            f"Validacao local do modelo NLI '{nome_do_modelo}' (revisao {revisao}) falhou em "
            f"'{cache}' ({type(erro).__name__}). Execute scripts/preparar_recursos_locais.py "
            "com acesso a rede para baixar os artefatos."
        ) from erro

    return cache


def preparar_recursos_locais(
    configuracao: ConfiguracaoDoSistema,
    *,
    apenas_validar: bool = False,
    carregador_tokenizador: Callable[..., Any] | None = None,
    carregador_modelo: Callable[..., Any] | None = None,
    caminho_snapshot_anvisa: Path | None = None,
    sha256_snapshot_anvisa: str | None = None,
    versao_snapshot_anvisa: str | None = None,
    exigir_procedencia_pgvector: bool = True,
) -> ResultadoDaPreparacaoDeRecursosLocais:
    """Prepara banco SQLite, valida FAISS ou PGVector e prepara/valida modelo NLI."""
    mensagens: list[str] = []
    backend = configuracao.backend_do_indice_vetorial

    if apenas_validar:
        caminho_banco = Path(configuracao.caminho_do_banco_de_dados_sqlite)
    else:
        caminho_banco = inicializar_banco_de_dados(configuracao.caminho_do_banco_de_dados_sqlite)
        mensagens.append(f"Banco SQLite validado e preservado em '{caminho_banco}'.")

    if backend == "pgvector":
        if configuracao.modo_do_indice_vetorial != "integral":
            raise ErroDePreparacaoDeRecursoLocal(
                "Combinacao invalida: backend PGVector exige MODO_DO_INDICE_VETORIAL=integral."
            )
        try:
            with construir_buscador_pgvector(
                configuracao, exigir_procedencia=exigir_procedencia_pgvector
            ) as buscador_pg:
                meta = buscador_pg.metadados_validados
                total_vetores = meta.quantidade if meta is not None else 0
                nomes_remotos = buscador_pg.nomes_do_catalogo
        except (ErroDeProcedenciaPgVector, ValueError) as erro:
            raise ErroDePreparacaoDeRecursoLocal(
                f"Falha ao validar acervo PGVector '{configuracao.supabase_acervo}': {erro}"
            ) from erro

        diretorio_indice: Path | None = None
        mensagens.append(
            f"Acervo integral PGVector '{configuracao.supabase_acervo}' validado ({total_vetores} vetores)."
        )
        if apenas_validar:
            total_catalogo = len(nomes_remotos)
            status_catalogo = "apenas_validado"
            mensagens.append(
                f"Catalogo PGVector acessivel ({total_catalogo} nomes); banco SQLite nao foi alterado (--apenas-validar)."
            )
        else:
            if meta is None or not meta.sha256_faiss or not meta.sha256_metadados:
                raise ErroDePreparacaoDeRecursoLocal(
                    "Sincronizacao de catalogo PGVector exige metadados de procedencia verificados."
                )
            try:
                resultado_catalogo = sincronizar_catalogo_de_medicamentos_pgvector(
                    caminho_banco=caminho_banco,
                    acervo=meta.versao,
                    nomes_do_catalogo=nomes_remotos,
                    sha256_faiss=meta.sha256_faiss,
                    sha256_metadados=meta.sha256_metadados,
                    arquivo_metadados=meta.arquivo_metadados or "piloto_jev_chunks.json",
                )
            except ErroDeSincronizacaoDeCatalogo as erro:
                raise ErroDePreparacaoDeRecursoLocal(
                    f"Falha ao sincronizar catalogo de medicamentos a partir do PGVector: {erro}"
                ) from erro
            total_catalogo = resultado_catalogo.quantidade_total_catalogo
            status_catalogo = resultado_catalogo.status
            mensagens.append(resultado_catalogo.mensagem)
    else:
        if apenas_validar:
            caminho_banco = inicializar_banco_de_dados(configuracao.caminho_do_banco_de_dados_sqlite)
            mensagens.append(f"Banco SQLite validado e preservado em '{caminho_banco}'.")
        diretorio_indice, total_vetores = validar_indice_vetorial_configurado(
            configuracao, atualizar_manifesto=not apenas_validar
        )
        mensagens.append(
            f"Indice FAISS ({configuracao.modo_do_indice_vetorial}) validado em "
            f"'{diretorio_indice}' ({total_vetores} vetores)."
        )
        try:
            resultado_catalogo = sincronizar_catalogo_de_medicamentos_do_indice(
                configuracao,
                caminho_banco=caminho_banco,
            )
        except ErroDeSincronizacaoDeCatalogo as erro:
            raise ErroDePreparacaoDeRecursoLocal(
                f"Falha ao sincronizar catalogo de medicamentos a partir do indice FAISS: {erro}"
            ) from erro
        total_catalogo = resultado_catalogo.quantidade_total_catalogo
        status_catalogo = resultado_catalogo.status
        mensagens.append(resultado_catalogo.mensagem)

    if caminho_snapshot_anvisa is not None:
        try:
            importacao = importar_snapshot_anvisa_csv(
                caminho_banco,
                caminho_snapshot_anvisa,
                versao_ou_data=versao_snapshot_anvisa,
                sha256_esperado=sha256_snapshot_anvisa,
            )
            conciliacao = importacao.conciliacao
        except ErroDeSnapshotDeMedicamentos as erro:
            raise ErroDePreparacaoDeRecursoLocal(
                f"Falha ao importar ou conciliar snapshot oficial de medicamentos: {erro}"
            ) from erro
        mensagens.append(
            f"Snapshot oficial '{importacao.snapshot.fonte}' ({importacao.snapshot.versao_ou_data}, "
            f"sha256={importacao.snapshot.sha256_arquivo[:12]}...) importado com "
            f"{importacao.registros_importados} registro(s); conciliacao concluida para "
            f"{conciliacao.total_processado} nome(s) do catalogo."
        )

    modelo_preparado = False
    diretorio_cache = configuracao.diretorio_de_cache_de_modelos
    if configuracao.modo_de_verificacao_factual == "real":
        preparar_modelo_nli_local(
            nome_do_modelo=configuracao.nome_do_modelo_de_inferencia_natural,
            revisao=configuracao.revisao_do_modelo_de_inferencia_natural,
            diretorio_de_cache=diretorio_cache,
            apenas_validar=apenas_validar,
            carregador_tokenizador=carregador_tokenizador,
            carregador_modelo=carregador_modelo,
        )
        modelo_preparado = True
        acao = "validado localmente" if apenas_validar else "preparado e validado localmente"
        mensagens.append(
            f"Modelo NLI '{configuracao.nome_do_modelo_de_inferencia_natural}' "
            f"(revisao {configuracao.revisao_do_modelo_de_inferencia_natural}) {acao} "
            f"em '{diretorio_cache}'."
        )
    else:
        mensagens.append(
            "Modo de verificacao factual simulado: download de modelo NLI nao necessario."
        )

    return ResultadoDaPreparacaoDeRecursosLocais(
        caminho_banco=caminho_banco,
        modo_do_indice_vetorial=configuracao.modo_do_indice_vetorial,
        diretorio_do_indice_vetorial=diretorio_indice,
        total_de_vetores_faiss=total_vetores,
        modo_de_verificacao_factual=configuracao.modo_de_verificacao_factual,
        modelo_nli_preparado=modelo_preparado,
        diretorio_de_cache_de_modelos=diretorio_cache,
        mensagens=mensagens,
        total_de_medicamentos_no_catalogo=total_catalogo,
        status_sincronizacao_catalogo=status_catalogo,
        backend_do_indice_vetorial=backend,
    )
