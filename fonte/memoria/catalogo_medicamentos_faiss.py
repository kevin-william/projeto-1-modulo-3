"""Extracao e sincronizacao idempotente do catalogo de medicamentos a partir do FAISS."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

from fonte.cache.manifesto_indice_faiss import validar_manifesto_faiss
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.ferramentas.ferramenta_busca_vetorial import resolver_arquivos_do_indice
from scripts.inicializar_banco_de_dados import (
    ORIGEM_CATALOGO_LEGADO,
    ORIGEM_CATALOGO_PERFIL_PRESERVADO,
    abrir_conexao_sqlite,
    inicializar_banco_de_dados,
)

T = TypeVar("T")


class ErroDeSincronizacaoDeCatalogo(RuntimeError):
    """Erro acionavel durante validacao, extracao ou sincronizacao do catalogo FAISS."""


@dataclass(frozen=True)
class ExtracaoDeNomesDoIndice:
    """Resultado deterministico da extracao de nomes a partir dos metadados do indice."""

    nomes: tuple[str, ...]
    total_de_trechos: int
    entradas_ignoradas: int


@dataclass(frozen=True)
class EstadoDaSincronizacaoPersistida:
    """Registro persistido da ultima sincronizacao bem-sucedida do catalogo."""

    modo_do_indice: str
    caminho_diretorio_indice: str
    arquivo_metadados: str
    sha256_metadados: str
    sha256_faiss: str
    quantidade_nomes_indice: int
    quantidade_total_catalogo: int
    sincronizado_em: str


@dataclass(frozen=True)
class ResultadoDaSincronizacaoDoCatalogo:
    """Resumo estruturado da tentativa de sincronizacao do catalogo de medicamentos."""

    status: Literal[
        "sincronizado",
        "reutilizado",
        "falha_com_catalogo_anterior",
        "falha_com_catalogo_legado",
    ]
    modo_do_indice: str
    diretorio_do_indice: Path | None
    identidade_dos_metadados: str
    quantidade_nomes_indice: int
    quantidade_total_catalogo: int
    entradas_ignoradas: int = 0
    mensagem: str = ""
    erro: str | None = None


def resolver_diretorio_do_indice_configurado(
    configuracao: ConfiguracaoDoSistema,
) -> tuple[Literal["amostra", "integral"], Path]:
    """Resolve modo e diretorio do indice FAISS conforme a configuracao existente."""
    modo = configuracao.modo_do_indice_vetorial
    if modo == "integral":
        diretorio = configuracao.caminho_do_indice_vetorial_integral
        if diretorio is None:
            raise ErroDeSincronizacaoDeCatalogo(
                "MODO_DO_INDICE_VETORIAL=integral exige CAMINHO_DO_INDICE_FAISS_INTEGRAL "
                "configurado. Informe o diretorio do indice integral ou utilize "
                "MODO_DO_INDICE_VETORIAL=amostra."
            )
        return "integral", Path(diretorio)
    return "amostra", Path(configuracao.caminho_do_indice_vetorial_amostra)


def extrair_nomes_de_medicamentos_dos_metadados(
    caminho_metadados: Path,
) -> ExtracaoDeNomesDoIndice:
    """Extrai nomes validos de `medicamento_normalizado` preservando o texto de origem."""
    caminho = Path(caminho_metadados)
    if not caminho.is_file():
        raise ErroDeSincronizacaoDeCatalogo(
            f"Arquivo de metadados FAISS ausente: '{caminho}'."
        )

    try:
        conteudo = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, ValueError) as erro:
        raise ErroDeSincronizacaoDeCatalogo(
            f"Nao foi possivel ler os metadados FAISS em '{caminho}' ({type(erro).__name__})."
        ) from erro

    if isinstance(conteudo, dict):
        trechos = conteudo.get("chunks")
    elif isinstance(conteudo, list):
        trechos = conteudo
    else:
        trechos = None

    if not isinstance(trechos, list) or not trechos:
        raise ErroDeSincronizacaoDeCatalogo(
            f"Estrutura de metadados FAISS invalida em '{caminho}': esperada lista nao vazia de trechos."
        )

    nomes_unicos: set[str] = set()
    entradas_ignoradas = 0
    entradas_com_campo = 0

    for item in trechos:
        if not isinstance(item, dict):
            entradas_ignoradas += 1
            continue
        if "medicamento_normalizado" not in item:
            entradas_ignoradas += 1
            continue
        entradas_com_campo += 1
        valor = item["medicamento_normalizado"]
        if not isinstance(valor, str):
            entradas_ignoradas += 1
            continue
        nome_limpo = valor.strip()
        if not nome_limpo:
            entradas_ignoradas += 1
            continue
        nomes_unicos.add(nome_limpo)

    if entradas_com_campo == 0:
        raise ErroDeSincronizacaoDeCatalogo(
            f"Metadados FAISS em '{caminho.name}' nao contem o campo 'medicamento_normalizado'."
        )
    if not nomes_unicos:
        raise ErroDeSincronizacaoDeCatalogo(
            f"Nenhum nome valido foi encontrado em 'medicamento_normalizado' no arquivo '{caminho.name}'."
        )

    return ExtracaoDeNomesDoIndice(
        nomes=tuple(sorted(nomes_unicos)),
        total_de_trechos=len(trechos),
        entradas_ignoradas=entradas_ignoradas,
    )


def consultar_estado_sincronizacao_catalogo(
    caminho_banco: Path,
) -> EstadoDaSincronizacaoPersistida | None:
    """Consulta o estado da ultima sincronizacao confirmada no SQLite, se existir."""
    caminho = Path(caminho_banco)
    if not caminho.is_file():
        return None
    conexao = abrir_conexao_sqlite(caminho)
    try:
        tabela = conexao.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'estado_sincronizacao_catalogo_medicamentos';
            """
        ).fetchone()
        if tabela is None:
            return None
        linha = conexao.execute(
            """
            SELECT
                modo_do_indice,
                caminho_diretorio_indice,
                arquivo_metadados,
                sha256_metadados,
                sha256_faiss,
                quantidade_nomes_indice,
                quantidade_total_catalogo,
                sincronizado_em
            FROM estado_sincronizacao_catalogo_medicamentos
            WHERE identificador = 1;
            """
        ).fetchone()
        if linha is None:
            return None
        return EstadoDaSincronizacaoPersistida(
            modo_do_indice=str(linha[0]),
            caminho_diretorio_indice=str(linha[1]),
            arquivo_metadados=str(linha[2]),
            sha256_metadados=str(linha[3]),
            sha256_faiss=str(linha[4]),
            quantidade_nomes_indice=int(linha[5]),
            quantidade_total_catalogo=int(linha[6]),
            sincronizado_em=str(linha[7]),
        )
    finally:
        conexao.close()


def _contar_itens_catalogo(caminho_banco: Path) -> int:
    caminho = Path(caminho_banco)
    if not caminho.is_file():
        return 0
    conexao = abrir_conexao_sqlite(caminho)
    try:
        tabela = conexao.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'catalogo_de_medicamentos_para_perfis';
            """
        ).fetchone()
        if tabela is None:
            return 0
        linha = conexao.execute(
            "SELECT COUNT(*) FROM catalogo_de_medicamentos_para_perfis;"
        ).fetchone()
        return int(linha[0]) if linha is not None else 0
    finally:
        conexao.close()


def _executar_com_retentativa_lock(
    operacao: Callable[[], T],
    *,
    tentativas: int = 5,
    atraso_inicial_segundos: float = 0.05,
) -> T:
    """Executa operacao SQLite tratando contencao transitoria de lock entre sessoes."""
    for tentativa in range(tentativas):
        try:
            return operacao()
        except sqlite3.OperationalError as erro:
            texto = str(erro).lower()
            eh_lock = "locked" in texto or "busy" in texto
            if not eh_lock or tentativa == tentativas - 1:
                raise
            time.sleep(atraso_inicial_segundos * (tentativa + 1))
    raise RuntimeError("Falha inesperada na retentativa de lock SQLite.")


def _atualizar_catalogo_atomicamente(
    caminho_banco: Path,
    *,
    modo_do_indice: Literal["amostra", "integral"],
    diretorio_resolvido: str,
    arquivo_metadados: str,
    sha256_metadados: str,
    sha256_faiss: str,
    nomes_do_indice: tuple[str, ...],
    _antes_de_confirmar: Callable[[sqlite3.Connection], None] | None = None,
) -> int:
    def _executar() -> int:
        conexao = abrir_conexao_sqlite(caminho_banco, isolation_level=None)
        try:
            conexao.execute("BEGIN IMMEDIATE;")

            nomes_legados = {
                str(linha[0])
                for linha in conexao.execute(
                    "SELECT nome_padronizado FROM medicamentos;"
                ).fetchall()
            }
            nomes_em_uso = {
                str(linha[0])
                for linha in conexao.execute(
                    "SELECT DISTINCT nome_padronizado_do_medicamento FROM medicamentos_do_paciente;"
                ).fetchall()
            }
            for tabela_fk in (
                "conciliacao_medicamentos_catalogo",
                "historico_decisoes_conciliacao",
            ):
                existe_tabela = conexao.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;",
                    (tabela_fk,),
                ).fetchone()
                if existe_tabela:
                    nomes_em_uso.update(
                        str(linha[0])
                        for linha in conexao.execute(
                            f"SELECT DISTINCT nome_do_medicamento FROM {tabela_fk};"
                        ).fetchall()
                    )
            nomes_indice_set = set(nomes_do_indice)
            nomes_uniao = nomes_legados | nomes_indice_set | nomes_em_uso
            origem_faiss = f"faiss_{modo_do_indice}"

            registros_upsert: list[tuple[str, str, str, str]] = []
            for nome in sorted(nomes_uniao):
                no_legado = nome in nomes_legados
                no_indice = nome in nomes_indice_set
                if no_legado and no_indice:
                    origem = f"legado_e_{origem_faiss}"
                    modo_linha = modo_do_indice
                    identidade_linha = sha256_metadados
                elif no_indice:
                    origem = origem_faiss
                    modo_linha = modo_do_indice
                    identidade_linha = sha256_metadados
                elif no_legado:
                    origem = ORIGEM_CATALOGO_LEGADO
                    modo_linha = ""
                    identidade_linha = ""
                else:
                    origem = ORIGEM_CATALOGO_PERFIL_PRESERVADO
                    modo_linha = ""
                    identidade_linha = ""
                registros_upsert.append((nome, origem, modo_linha, identidade_linha))

            conexao.executemany(
                """
                INSERT INTO catalogo_de_medicamentos_para_perfis (
                    nome_do_medicamento,
                    origem_do_catalogo,
                    modo_do_indice,
                    identidade_dos_metadados,
                    atualizado_em
                ) VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(nome_do_medicamento) DO UPDATE SET
                    origem_do_catalogo = excluded.origem_do_catalogo,
                    modo_do_indice = excluded.modo_do_indice,
                    identidade_dos_metadados = excluded.identidade_dos_metadados,
                    atualizado_em = CURRENT_TIMESTAMP;
                """,
                registros_upsert,
            )

            existentes = {
                str(linha[0])
                for linha in conexao.execute(
                    "SELECT nome_do_medicamento FROM catalogo_de_medicamentos_para_perfis;"
                ).fetchall()
            }
            obsoletos = sorted(existentes - nomes_uniao)
            if obsoletos:
                conexao.executemany(
                    "DELETE FROM catalogo_de_medicamentos_para_perfis WHERE nome_do_medicamento = ?;",
                    [(nome,) for nome in obsoletos],
                )

            total_catalogo = int(
                conexao.execute(
                    "SELECT COUNT(*) FROM catalogo_de_medicamentos_para_perfis;"
                ).fetchone()[0]
            )

            conexao.execute(
                """
                INSERT INTO estado_sincronizacao_catalogo_medicamentos (
                    identificador,
                    modo_do_indice,
                    caminho_diretorio_indice,
                    arquivo_metadados,
                    sha256_metadados,
                    sha256_faiss,
                    quantidade_nomes_indice,
                    quantidade_total_catalogo,
                    sincronizado_em
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(identificador) DO UPDATE SET
                    modo_do_indice = excluded.modo_do_indice,
                    caminho_diretorio_indice = excluded.caminho_diretorio_indice,
                    arquivo_metadados = excluded.arquivo_metadados,
                    sha256_metadados = excluded.sha256_metadados,
                    sha256_faiss = excluded.sha256_faiss,
                    quantidade_nomes_indice = excluded.quantidade_nomes_indice,
                    quantidade_total_catalogo = excluded.quantidade_total_catalogo,
                    sincronizado_em = CURRENT_TIMESTAMP;
                """,
                (
                    modo_do_indice,
                    diretorio_resolvido,
                    arquivo_metadados,
                    sha256_metadados,
                    sha256_faiss,
                    len(nomes_do_indice),
                    total_catalogo,
                ),
            )

            if _antes_de_confirmar is not None:
                _antes_de_confirmar(conexao)

            violacoes = conexao.execute("PRAGMA foreign_key_check;").fetchall()
            if violacoes:
                raise sqlite3.IntegrityError(
                    f"Violacao de integridade referencial detectada na sincronizacao: {violacoes}"
                )

            conexao.execute("COMMIT;")
            return total_catalogo
        except Exception:
            if conexao.in_transaction:
                conexao.execute("ROLLBACK;")
            raise
        finally:
            conexao.close()

    return _executar_com_retentativa_lock(_executar)


def sincronizar_catalogo_de_medicamentos_do_indice(
    configuracao: ConfiguracaoDoSistema,
    *,
    caminho_banco: Path | None = None,
    _extrator: Callable[[Path], ExtracaoDeNomesDoIndice] | None = None,
    _antes_de_confirmar: Callable[[sqlite3.Connection], None] | None = None,
) -> ResultadoDaSincronizacaoDoCatalogo:
    """Valida manifesto local e sincroniza nomes do indice FAISS no catalogo SQLite."""
    alvo_banco = Path(caminho_banco or configuracao.caminho_do_banco_de_dados_sqlite)
    inicializar_banco_de_dados(alvo_banco, reutilizar_se_inicializado=True)

    modo, diretorio = resolver_diretorio_do_indice_configurado(configuracao)
    caminho_faiss, caminho_metadados = resolver_arquivos_do_indice(diretorio, modo)

    resultado_manifesto = validar_manifesto_faiss(
        diretorio,
        modo,
        caminho_faiss=caminho_faiss,
        caminho_metadados=caminho_metadados,
    )
    if not resultado_manifesto.valido or resultado_manifesto.manifesto is None:
        raise ErroDeSincronizacaoDeCatalogo(
            f"Falha ao validar manifesto do indice FAISS ({modo}) em '{diretorio}': "
            f"{resultado_manifesto.motivo} Execute scripts/preparar_recursos_locais.py "
            "para validar o indice configurado."
        )

    manifesto = resultado_manifesto.manifesto
    diretorio_resolvido = str(diretorio.resolve())
    estado_atual = consultar_estado_sincronizacao_catalogo(alvo_banco)
    total_atual = _contar_itens_catalogo(alvo_banco)

    if (
        estado_atual is not None
        and total_atual > 0
        and estado_atual.modo_do_indice == modo
        and estado_atual.caminho_diretorio_indice == diretorio_resolvido
        and estado_atual.arquivo_metadados == manifesto.arquivo_metadados
        and estado_atual.sha256_metadados == manifesto.sha256_metadados
        and estado_atual.sha256_faiss == manifesto.sha256_faiss
    ):
        return ResultadoDaSincronizacaoDoCatalogo(
            status="reutilizado",
            modo_do_indice=modo,
            diretorio_do_indice=diretorio,
            identidade_dos_metadados=manifesto.sha256_metadados,
            quantidade_nomes_indice=estado_atual.quantidade_nomes_indice,
            quantidade_total_catalogo=total_atual,
            entradas_ignoradas=0,
            mensagem=(
                f"Catalogo de medicamentos reutilizado ({total_atual} nomes; "
                f"indice {modo} inalterado)."
            ),
        )

    extrator = _extrator or extrair_nomes_de_medicamentos_dos_metadados
    extracao = extrator(caminho_metadados)

    total_catalogo = _atualizar_catalogo_atomicamente(
        alvo_banco,
        modo_do_indice=modo,
        diretorio_resolvido=diretorio_resolvido,
        arquivo_metadados=manifesto.arquivo_metadados,
        sha256_metadados=manifesto.sha256_metadados,
        sha256_faiss=manifesto.sha256_faiss,
        nomes_do_indice=extracao.nomes,
        _antes_de_confirmar=_antes_de_confirmar,
    )

    return ResultadoDaSincronizacaoDoCatalogo(
        status="sincronizado",
        modo_do_indice=modo,
        diretorio_do_indice=diretorio,
        identidade_dos_metadados=manifesto.sha256_metadados,
        quantidade_nomes_indice=len(extracao.nomes),
        quantidade_total_catalogo=total_catalogo,
        entradas_ignoradas=extracao.entradas_ignoradas,
        mensagem=(
            f"Catalogo de medicamentos sincronizado com indice FAISS ({modo}): "
            f"{len(extracao.nomes)} nomes do indice, {total_catalogo} nomes disponiveis no catalogo."
        ),
    )


def sincronizar_catalogo_com_tolerancia_a_falha(
    configuracao: ConfiguracaoDoSistema,
    *,
    caminho_banco: Path | None = None,
) -> ResultadoDaSincronizacaoDoCatalogo:
    """Sincroniza o catalogo preservando a ultima versao integra ou o catalogo legado em erro."""
    alvo_banco = Path(caminho_banco or configuracao.caminho_do_banco_de_dados_sqlite)
    try:
        return sincronizar_catalogo_de_medicamentos_do_indice(
            configuracao,
            caminho_banco=alvo_banco,
        )
    except (ErroDeSincronizacaoDeCatalogo, sqlite3.Error, OSError) as erro:
        estado_anterior = consultar_estado_sincronizacao_catalogo(alvo_banco)
        total_disponivel = _contar_itens_catalogo(alvo_banco)
        modo_configurado = configuracao.modo_do_indice_vetorial
        if estado_anterior is not None and total_disponivel > 0:
            return ResultadoDaSincronizacaoDoCatalogo(
                status="falha_com_catalogo_anterior",
                modo_do_indice=estado_anterior.modo_do_indice,
                diretorio_do_indice=Path(estado_anterior.caminho_diretorio_indice),
                identidade_dos_metadados=estado_anterior.sha256_metadados,
                quantidade_nomes_indice=estado_anterior.quantidade_nomes_indice,
                quantidade_total_catalogo=total_disponivel,
                mensagem=(
                    f"Nao foi possivel atualizar o catalogo a partir do indice FAISS ({modo_configurado}). "
                    f"Exibindo a ultima versao sincronizada ({total_disponivel} nomes, modo "
                    f"{estado_anterior.modo_do_indice}). Execute scripts/preparar_recursos_locais.py "
                    "para validar o indice configurado."
                ),
                erro=str(erro),
            )
        return ResultadoDaSincronizacaoDoCatalogo(
            status="falha_com_catalogo_legado",
            modo_do_indice=modo_configurado,
            diretorio_do_indice=None,
            identidade_dos_metadados="",
            quantidade_nomes_indice=0,
            quantidade_total_catalogo=total_disponivel,
            mensagem=(
                f"Nao foi possivel sincronizar o catalogo a partir do indice FAISS ({modo_configurado}). "
                f"Exibindo apenas o catalogo legado ({total_disponivel} nomes). "
                "Execute scripts/preparar_recursos_locais.py para validar o indice configurado."
            ),
            erro=str(erro),
        )


def sincronizar_catalogo_de_medicamentos_pgvector(
    *,
    caminho_banco: Path,
    acervo: str,
    nomes_do_catalogo: tuple[str, ...],
    sha256_faiss: str,
    sha256_metadados: str,
    arquivo_metadados: str = "piloto_jev_chunks.json",
) -> ResultadoDaSincronizacaoDoCatalogo:
    """Sincroniza o catalogo SQLite a partir do catalogo remoto verificado do PGVector.

    Nao depende de arquivos FAISS locais e preserva nomes vinculados a perfis e historicos.
    """
    if not nomes_do_catalogo:
        raise ErroDeSincronizacaoDeCatalogo("Catalogo PGVector vazio nao pode sincronizar perfis.")
    alvo_banco = Path(caminho_banco)
    inicializar_banco_de_dados(alvo_banco, reutilizar_se_inicializado=True)
    nomes_unicos = tuple(sorted({nome.strip() for nome in nomes_do_catalogo if nome and nome.strip()}))
    if not nomes_unicos:
        raise ErroDeSincronizacaoDeCatalogo("Catalogo PGVector sem nomes validos para perfis.")

    origem_remota = f"pgvector:{acervo}"
    estado_atual = consultar_estado_sincronizacao_catalogo(alvo_banco)
    total_atual = _contar_itens_catalogo(alvo_banco)
    if (
        estado_atual is not None
        and total_atual > 0
        and estado_atual.modo_do_indice == "integral"
        and estado_atual.caminho_diretorio_indice == origem_remota
        and estado_atual.sha256_metadados == sha256_metadados
        and estado_atual.sha256_faiss == sha256_faiss
    ):
        return ResultadoDaSincronizacaoDoCatalogo(
            status="reutilizado",
            modo_do_indice="integral",
            diretorio_do_indice=None,
            identidade_dos_metadados=sha256_metadados,
            quantidade_nomes_indice=estado_atual.quantidade_nomes_indice,
            quantidade_total_catalogo=total_atual,
            mensagem=(
                f"Catalogo de medicamentos reutilizado ({total_atual} nomes; "
                f"acervo PGVector {acervo[:24]}... inalterado)."
            ),
        )

    total_catalogo = _atualizar_catalogo_atomicamente(
        alvo_banco,
        modo_do_indice="integral",
        diretorio_resolvido=origem_remota,
        arquivo_metadados=arquivo_metadados,
        sha256_metadados=sha256_metadados,
        sha256_faiss=sha256_faiss,
        nomes_do_indice=nomes_unicos,
    )
    return ResultadoDaSincronizacaoDoCatalogo(
        status="sincronizado",
        modo_do_indice="integral",
        diretorio_do_indice=None,
        identidade_dos_metadados=sha256_metadados,
        quantidade_nomes_indice=len(nomes_unicos),
        quantidade_total_catalogo=total_catalogo,
        mensagem=(
            f"Catalogo de medicamentos sincronizado com PGVector ({acervo[:24]}...): "
            f"{len(nomes_unicos)} nomes remotos, {total_catalogo} nomes disponiveis no catalogo."
        ),
    )
