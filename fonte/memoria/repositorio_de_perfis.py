"""Repositorio SQLite transacional para perfis sinteticos e catalogo de medicamentos."""

from __future__ import annotations

import sqlite3
import unicodedata
import uuid
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from fonte.configuracao.contratos_de_dominio import (
    CampoDeclaradoDoPerfil,
    ContextoDeclaradoDoPerfil,
    EstadoDaLeituraDePerfil,
    EstadoDeInformacaoDeclarada,
    MedicamentoDeclaradoDoPerfil,
    ResultadoDeLeituraDePerfil,
    StatusDeIdentificacaoDeMedicamento,
)

ALERGIA_PADRAO = "nenhuma alergia informada"
CONDICAO_PADRAO_LEGADA = "nenhuma condicao informada"
PROVENIENCIA_PERFIL_DECLARADO = "cadastro_sintetico_declarado"

_TEXTOS_PADRAO_LEGADOS_AUSENCIA: frozenset[str] = frozenset(
    {
        "nenhuma alergia informada",
        "nenhuma condicao informada",
        "nenhuma condicao clinica informada",
    }
)


def _normalizar_para_texto_legado(valor: str) -> str:
    sem_acentos = unicodedata.normalize("NFKD", valor).encode("ascii", "ignore").decode("ascii")
    return " ".join(sem_acentos.casefold().split())


def interpretar_campo_declarado(
    valor_bruto: str | None,
    *,
    aceitar_textos_padrao_legados: bool = True,
) -> CampoDeclaradoDoPerfil:
    """Converte um texto do banco em campo declarado sem apagar valores ambiguos."""
    original = "" if valor_bruto is None else str(valor_bruto)
    limpo = original.strip()
    if not limpo:
        return CampoDeclaradoDoPerfil(
            estado=EstadoDeInformacaoDeclarada.AUSENTE,
            valor="",
            valor_original=original,
            texto_padrao_legado=False,
        )
    if (
        aceitar_textos_padrao_legados
        and _normalizar_para_texto_legado(limpo) in _TEXTOS_PADRAO_LEGADOS_AUSENCIA
    ):
        return CampoDeclaradoDoPerfil(
            estado=EstadoDeInformacaoDeclarada.AUSENTE,
            valor="",
            valor_original=original,
            texto_padrao_legado=True,
        )
    return CampoDeclaradoDoPerfil(
        estado=EstadoDeInformacaoDeclarada.INFORMADO,
        valor=limpo,
        valor_original=original,
        texto_padrao_legado=False,
    )


class RepositorioDePerfisSqlite:
    """Consulta e persiste perfis sinteticos de demonstracao em SQLite."""

    def __init__(self, caminho_do_banco: str | Path) -> None:
        self.caminho_do_banco = Path(caminho_do_banco)

    def _abrir_conexao(self, *, isolation_level: str | None = "") -> sqlite3.Connection:
        if not self.caminho_do_banco.is_file():
            raise sqlite3.OperationalError("Banco de dados SQLite nao encontrado.")
        conexao = sqlite3.connect(
            str(self.caminho_do_banco),
            timeout=30.0,
            isolation_level=isolation_level,
        )
        try:
            conexao.execute("PRAGMA foreign_keys = ON;")
            conexao.execute("PRAGMA busy_timeout = 30000;")
        except Exception:
            conexao.close()
            raise
        return conexao

    def obter_contexto_do_perfil(
        self, identificador_do_perfil: str
    ) -> ResultadoDeLeituraDePerfil:
        """Le perfil e medicamentos por ID em snapshot consistente sem reutilizar estado anterior."""
        identificador_limpo = (
            identificador_do_perfil.strip() if isinstance(identificador_do_perfil, str) else ""
        )
        if not identificador_limpo:
            return ResultadoDeLeituraDePerfil(
                estado=EstadoDaLeituraDePerfil.INEXISTENTE,
                identificador_do_perfil="",
                perfil=None,
                mensagem_de_diagnostico="Identificador de perfil vazio ou invalido.",
            )

        try:
            with closing(self._abrir_conexao(isolation_level=None)) as conexao:
                conexao.execute("BEGIN DEFERRED;")
                try:
                    linha_perfil = conexao.execute(
                        """
                        SELECT
                            identificador_do_perfil,
                            nome_sintetico,
                            alergias_declaradas,
                            condicoes_declaradas
                        FROM perfis_de_pacientes
                        WHERE identificador_do_perfil = ?;
                        """,
                        (identificador_limpo,),
                    ).fetchone()
                    if linha_perfil is None:
                        conexao.execute("ROLLBACK;")
                        return ResultadoDeLeituraDePerfil(
                            estado=EstadoDaLeituraDePerfil.INEXISTENTE,
                            identificador_do_perfil=identificador_limpo,
                            perfil=None,
                            mensagem_de_diagnostico="Perfil sintetico nao encontrado no cadastro.",
                        )

                    tabelas_presentes = {
                        str(r[0])
                        for r in conexao.execute(
                            "SELECT name FROM sqlite_master WHERE type = 'table';"
                        ).fetchall()
                    }
                    possui_catalogo = "catalogo_de_medicamentos_para_perfis" in tabelas_presentes
                    possui_conciliacao = "conciliacao_medicamentos_catalogo" in tabelas_presentes
                    possui_ingredientes = "ingredientes_registro_medicamento" in tabelas_presentes

                    if possui_catalogo and possui_conciliacao:
                        linhas_medicamentos = conexao.execute(
                            """
                            SELECT
                                mp.nome_padronizado_do_medicamento,
                                mp.posologia_informada,
                                COALESCE(c.origem_do_catalogo, ''),
                                COALESCE(cm.status_identificacao, 'pendente'),
                                COALESCE(cm.fonte, ''),
                                COALESCE(cm.identificador_externo, ''),
                                COALESCE(cm.data_referencia, ''),
                                COALESCE(cm.situacao_regulatoria, ''),
                                cm.id_registro_fonte
                            FROM medicamentos_do_paciente AS mp
                            LEFT JOIN catalogo_de_medicamentos_para_perfis AS c
                                ON c.nome_do_medicamento = mp.nome_padronizado_do_medicamento
                            LEFT JOIN conciliacao_medicamentos_catalogo AS cm
                                ON cm.nome_do_medicamento = mp.nome_padronizado_do_medicamento
                            WHERE mp.identificador_do_perfil = ?
                            ORDER BY mp.nome_padronizado_do_medicamento ASC, mp.identificador ASC;
                            """,
                            (identificador_limpo,),
                        ).fetchall()
                    elif possui_catalogo:
                        linhas_medicamentos = [
                            (*linha, "pendente", "", "", "", "", None)
                            for linha in conexao.execute(
                                """
                                SELECT
                                    mp.nome_padronizado_do_medicamento,
                                    mp.posologia_informada,
                                    COALESCE(c.origem_do_catalogo, '')
                                FROM medicamentos_do_paciente AS mp
                                LEFT JOIN catalogo_de_medicamentos_para_perfis AS c
                                    ON c.nome_do_medicamento = mp.nome_padronizado_do_medicamento
                                WHERE mp.identificador_do_perfil = ?
                                ORDER BY mp.nome_padronizado_do_medicamento ASC, mp.identificador ASC;
                                """,
                                (identificador_limpo,),
                            ).fetchall()
                        ]
                    else:
                        linhas_medicamentos = [
                            (*linha, "", "pendente", "", "", "", "", None)
                            for linha in conexao.execute(
                                """
                                SELECT
                                    nome_padronizado_do_medicamento,
                                    posologia_informada
                                FROM medicamentos_do_paciente
                                WHERE identificador_do_perfil = ?
                                ORDER BY nome_padronizado_do_medicamento ASC, identificador ASC;
                                """,
                                (identificador_limpo,),
                            ).fetchall()
                        ]

                    # A validade pode mudar com o tempo mesmo sem novo snapshot.
                    if possui_conciliacao and "registros_fonte_medicamentos" in tabelas_presentes:
                        from fonte.memoria.repositorio_conciliacao_medicamentos import registro_ativo
                        validade = {int(i): (str(s), str(v)) for i, s, v in conexao.execute(
                            "SELECT identificador, situacao_registro, data_vencimento_registro FROM registros_fonte_medicamentos"
                        )}
                        linhas_medicamentos = [
                            (*linha[:3], "desatualizado", *linha[4:])
                            if linha[3] == "identificado" and (linha[8] not in validade or not registro_ativo(*validade[linha[8]]))
                            else linha for linha in linhas_medicamentos
                        ]

                    ingredientes_por_registro: dict[int, list[str]] = {}
                    if possui_ingredientes:
                        ids_identificados = sorted(
                            {
                                int(linha[8])
                                for linha in linhas_medicamentos
                                if str(linha[3]) == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO.value
                                and linha[8] is not None
                            }
                        )
                        if ids_identificados:
                            placeholders = ", ".join("?" for _ in ids_identificados)
                            for id_reg, nome_ing in conexao.execute(
                                f"""
                                SELECT id_registro_fonte, nome_ingrediente
                                FROM ingredientes_registro_medicamento
                                WHERE id_registro_fonte IN ({placeholders})
                                ORDER BY id_registro_fonte ASC, ordem ASC, identificador ASC;
                                """,
                                ids_identificados,
                            ).fetchall():
                                ingredientes_por_registro.setdefault(int(id_reg), []).append(str(nome_ing))
                    conexao.execute("COMMIT;")
                except Exception:
                    if conexao.in_transaction:
                        conexao.execute("ROLLBACK;")
                    raise
        except (sqlite3.Error, OSError) as erro:
            return ResultadoDeLeituraDePerfil(
                estado=EstadoDaLeituraDePerfil.ERRO_DE_ACESSO,
                identificador_do_perfil=identificador_limpo,
                perfil=None,
                mensagem_de_diagnostico=(
                    f"Falha ao acessar os dados do perfil no SQLite ({type(erro).__name__})."
                ),
            )

        medicamentos = []
        for (
            nome_med,
            posologia,
            origem_catalogo,
            status_ident,
            fonte_ident,
            id_externo,
            data_ref,
            situacao_reg,
            id_reg_fonte,
        ) in linhas_medicamentos:
            status_enum = StatusDeIdentificacaoDeMedicamento(str(status_ident or "pendente"))
            ingredientes_comp = (
                ingredientes_por_registro.get(int(id_reg_fonte), [])
                if status_enum == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO
                and id_reg_fonte is not None
                else []
            )
            medicamentos.append(
                MedicamentoDeclaradoDoPerfil(
                    nome_do_medicamento=str(nome_med),
                    posologia_informada=interpretar_campo_declarado(
                        posologia,
                        aceitar_textos_padrao_legados=False,
                    ),
                    proveniencia=PROVENIENCIA_PERFIL_DECLARADO,
                    origem_do_catalogo=str(origem_catalogo or ""),
                    status_identificacao=status_enum,
                    fonte_identificacao=str(fonte_ident or ""),
                    identificador_externo=str(id_externo or ""),
                    data_referencia_identificacao=str(data_ref or ""),
                    situacao_regulatoria=str(situacao_reg or ""),
                    ingredientes_comprovados=ingredientes_comp,
                )
            )
        perfil = ContextoDeclaradoDoPerfil(
            identificador_do_perfil=str(linha_perfil[0]),
            nome_sintetico=str(linha_perfil[1]),
            alergias=interpretar_campo_declarado(linha_perfil[2]),
            condicoes=interpretar_campo_declarado(linha_perfil[3]),
            medicamentos=medicamentos,
            estado_dos_medicamentos=(
                EstadoDeInformacaoDeclarada.INFORMADO
                if medicamentos
                else EstadoDeInformacaoDeclarada.AUSENTE
            ),
            proveniencia=PROVENIENCIA_PERFIL_DECLARADO,
        )
        return ResultadoDeLeituraDePerfil(
            estado=EstadoDaLeituraDePerfil.ENCONTRADO,
            identificador_do_perfil=perfil.identificador_do_perfil,
            perfil=perfil,
        )

    def listar_perfis(self) -> list[tuple[str, str]]:
        """Retorna `(identificador_do_perfil, nome_sintetico)` ordenados por nome e ID."""
        with closing(self._abrir_conexao()) as conexao:
            linhas = conexao.execute(
                """
                SELECT identificador_do_perfil, nome_sintetico
                FROM perfis_de_pacientes
                ORDER BY nome_sintetico ASC, identificador_do_perfil ASC;
                """
            ).fetchall()
        return [(str(identificador), str(nome)) for identificador, nome in linhas]

    def listar_medicamentos(self) -> list[str]:
        """Retorna os nomes do catalogo de selecao ordenados alfabeticamente."""
        with closing(self._abrir_conexao()) as conexao:
            linhas = conexao.execute(
                """
                SELECT nome_do_medicamento
                FROM catalogo_de_medicamentos_para_perfis
                ORDER BY nome_do_medicamento ASC;
                """
            ).fetchall()
        return [str(nome) for (nome,) in linhas]

    def obter_estados_de_identificacao_do_catalogo(self) -> dict[str, dict[str, str]]:
        """Retorna estado de identificacao, fonte e data de cada item do catalogo (inclusive legados)."""
        with closing(self._abrir_conexao()) as conexao:
            possui_conciliacao = conexao.execute(
                """
                SELECT 1
                FROM sqlite_master
                WHERE type = 'table' AND name = 'conciliacao_medicamentos_catalogo';
                """
            ).fetchone() is not None
            if not possui_conciliacao:
                linhas = conexao.execute(
                    """
                    SELECT nome_do_medicamento, origem_do_catalogo
                    FROM catalogo_de_medicamentos_para_perfis
                    ORDER BY nome_do_medicamento ASC;
                    """
                ).fetchall()
                return {
                    str(nome): {
                        "status": StatusDeIdentificacaoDeMedicamento.PENDENTE.value,
                        "fonte": "",
                        "data_referencia": "",
                        "situacao_regulatoria": "",
                        "identificador_externo": "",
                        "origem_do_catalogo": str(origem or ""),
                    }
                    for nome, origem in linhas
                }

            linhas = conexao.execute(
                """
                SELECT
                    c.nome_do_medicamento,
                    COALESCE(c.origem_do_catalogo, ''),
                    COALESCE(cm.status_identificacao, 'pendente'),
                    COALESCE(cm.fonte, ''),
                    COALESCE(cm.data_referencia, ''),
                    COALESCE(cm.situacao_regulatoria, ''),
                    COALESCE(cm.identificador_externo, ''),
                    COALESCE(r.data_vencimento_registro, '')
                FROM catalogo_de_medicamentos_para_perfis AS c
                LEFT JOIN conciliacao_medicamentos_catalogo AS cm
                    ON cm.nome_do_medicamento = c.nome_do_medicamento
                LEFT JOIN registros_fonte_medicamentos AS r ON r.identificador = cm.id_registro_fonte
                ORDER BY c.nome_do_medicamento ASC;
                """
            ).fetchall()
        from fonte.memoria.repositorio_conciliacao_medicamentos import registro_ativo
        return {
            str(nome): {
                "status": "desatualizado" if status == "identificado" and not registro_ativo(str(situacao), str(vencimento)) else str(status),
                "fonte": str(fonte),
                "data_referencia": str(data_ref),
                "situacao_regulatoria": str(situacao),
                "identificador_externo": str(id_ext),
                "origem_do_catalogo": str(origem),
            }
            for nome, origem, status, fonte, data_ref, situacao, id_ext, vencimento in linhas
        }

    def criar_perfil(
        self,
        nome: str,
        alergias: str,
        condicoes: str,
        medicamentos: Sequence[tuple[str, str]],
    ) -> str:
        """Valida e persiste um perfil sintetico e seus medicamentos em transacao unica."""
        if not isinstance(nome, str) or not nome.strip():
            raise ValueError("O nome do perfil e obrigatorio.")
        if not isinstance(alergias, str) or not isinstance(condicoes, str):
            raise ValueError("Os campos opcionais do perfil devem ser texto.")

        nome_limpo = nome.strip()
        alergias_limpas = alergias.strip() or ALERGIA_PADRAO
        condicoes_limpas = condicoes.strip()

        medicamentos_validados: list[tuple[str, str]] = []
        nomes_vistos: set[str] = set()
        for item in medicamentos:
            if not isinstance(item, tuple | list) or len(item) != 2:
                raise ValueError("Cada medicamento deve informar nome e posologia.")
            nome_medicamento, posologia = item
            if not isinstance(nome_medicamento, str) or not isinstance(posologia, str):
                raise ValueError("Nome do medicamento e posologia devem ser texto.")

            medicamento_limpo = nome_medicamento.strip()
            posologia_limpa = posologia.strip()
            if not medicamento_limpo:
                if posologia_limpa:
                    raise ValueError(
                        "Nao e permitido informar posologia sem selecionar um medicamento do catalogo."
                    )
                raise ValueError("Selecione um medicamento valido do catalogo para cada linha.")
            if medicamento_limpo in nomes_vistos:
                raise ValueError("Nao e permitido repetir o mesmo medicamento no perfil.")
            nomes_vistos.add(medicamento_limpo)
            medicamentos_validados.append((medicamento_limpo, posologia_limpa))

        identificador_do_perfil = uuid.uuid4().hex

        with closing(self._abrir_conexao()) as conexao:
            with conexao:
                if medicamentos_validados:
                    placeholders = ", ".join("?" for _ in medicamentos_validados)
                    nomes_solicitados = [med for med, _ in medicamentos_validados]
                    existentes = {
                        str(linha[0])
                        for linha in conexao.execute(
                            f"""
                            SELECT nome_do_medicamento
                            FROM catalogo_de_medicamentos_para_perfis
                            WHERE nome_do_medicamento IN ({placeholders});
                            """,
                            nomes_solicitados,
                        ).fetchall()
                    }
                    if len(existentes) != len(nomes_solicitados):
                        raise ValueError("Medicamento informado nao consta no catalogo.")

                conexao.execute(
                    """
                    INSERT INTO perfis_de_pacientes (
                        identificador_do_perfil,
                        nome_sintetico,
                        alergias_declaradas,
                        condicoes_declaradas,
                        observacoes
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        identificador_do_perfil,
                        nome_limpo,
                        alergias_limpas,
                        condicoes_limpas,
                        "",
                    ),
                )

                for medicamento_limpo, posologia_limpa in medicamentos_validados:
                    conexao.execute(
                        """
                        INSERT INTO medicamentos_do_paciente (
                            identificador_do_perfil,
                            nome_padronizado_do_medicamento,
                            posologia_informada
                        ) VALUES (?, ?, ?);
                        """,
                        (
                            identificador_do_perfil,
                            medicamento_limpo,
                            posologia_limpa,
                        ),
                    )

        return identificador_do_perfil
