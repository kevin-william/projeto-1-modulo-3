"""Inicializa e popula de forma idempotente o banco relacional SQLite do projeto."""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path

RAIZ_DO_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_DO_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_DO_PROJETO))

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema

ORIGEM_CATALOGO_LEGADO = "legado_sqlite"
ORIGEM_CATALOGO_PERFIL_PRESERVADO = "perfil_preservado"

MEDICAMENTOS_DE_REFERENCIA: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "varfarina",
        "varfarina sodica",
        "anticoagulante oral",
        "oral",
        "Bula profissional varfarina sodica (acervo de referencia)",
    ),
    (
        "ibuprofeno",
        "ibuprofeno",
        "anti-inflamatorio nao esteroidal",
        "oral",
        "Bula profissional ibuprofeno (acervo de referencia)",
    ),
    (
        "acido acetilsalicilico",
        "acido acetilsalicilico",
        "antiagregante plaquetario / analgesico",
        "oral",
        "Bula profissional acido acetilsalicilico (acervo de referencia)",
    ),
    (
        "omeprazol",
        "omeprazol",
        "inibidor da bomba de protons",
        "oral",
        "Bula profissional omeprazol (acervo de referencia)",
    ),
    (
        "clopidogrel",
        "bissulfato de clopidogrel",
        "antiagregante plaquetario",
        "oral",
        "Bula profissional clopidogrel (acervo de referencia)",
    ),
    (
        "dipirona",
        "dipirona monoidratada",
        "analgesico e antitermico",
        "oral",
        "Bula profissional dipirona monoidratada (acervo de referencia)",
    ),
    (
        "paracetamol",
        "paracetamol",
        "analgesico e antitermico",
        "oral",
        "Bula profissional paracetamol (acervo de referencia)",
    ),
    (
        "etoricoxibe",
        "etoricoxibe",
        "anti-inflamatorio inibidor seletivo da ciclo-oxigenase 2",
        "oral",
        "100290226_etoricoxibe_profissional.txt",
    ),
    (
        "desloratadina",
        "desloratadina",
        "anti-histaminico",
        "oral",
        "100290227_desloratadina_profissional.txt",
    ),
    (
        "losartana",
        "losartana potassica",
        "antagonista do receptor de angiotensina II",
        "oral",
        "Bula profissional losartana potassica (acervo de referencia)",
    ),
)

INTERACOES_DE_REFERENCIA: tuple[tuple[str, str, str, str, str, str, str, str], ...] = (
    (
        "ibuprofeno::varfarina",
        "varfarina",
        "ibuprofeno",
        "grave",
        "O uso concomitante de anti-inflamatorios nao esteroidais com varfarina aumenta o risco de sangramento gastrointestinal e potencializa o efeito anticoagulante.",
        "catalogo_sqlite",
        "Bula profissional varfarina sodica - secao Interacoes Medicamentosas",
        "Anti-inflamatorios nao esteroidais, incluindo ibuprofeno, podem aumentar o risco de hemorragia quando coadministrados com anticoagulantes cumarinicos.",
    ),
    (
        "acido acetilsalicilico::varfarina",
        "varfarina",
        "acido acetilsalicilico",
        "grave",
        "A associacao de varfarina com acido acetilsalicilico eleva de forma significativa o risco de hemorragia por acao sinergica sobre hemostasia e mucosa gastrica.",
        "catalogo_sqlite",
        "Bula profissional varfarina sodica - secao Interacoes Medicamentosas",
        "Salicilatos e antiagregantes plaquetarios aumentam o risco de sangramento em pacientes em terapia com varfarina.",
    ),
    (
        "clopidogrel::omeprazol",
        "clopidogrel",
        "omeprazol",
        "grave",
        "O omeprazol inibe a enzima CYP2C19 e reduz a conversao do clopidogrel em seu metabolito ativo, diminuindo o efeito antiagregante plaquetario.",
        "catalogo_sqlite",
        "Bula profissional clopidogrel - secao Interacoes Medicamentosas",
        "A coadministracao de omeprazol com clopidogrel deve ser evitada devido a reducao significativa da exposicao ao metabolito ativo.",
    ),
    (
        "etoricoxibe::varfarina",
        "etoricoxibe",
        "varfarina",
        "moderada",
        "O etoricoxibe pode elevar a razao normalizada internacional em pacientes estabilizados com varfarina, exigindo monitoramento laboratorial.",
        "catalogo_sqlite",
        "100290226_etoricoxibe_profissional.txt - secao Interacoes Medicamentosas",
        "Em individuos estabilizados com terapia cronica com varfarina, a administracao de etoricoxibe foi associada ao aumento do tempo de protrombina.",
    ),
    (
        "etoricoxibe::losartana",
        "etoricoxibe",
        "losartana",
        "moderada",
        "Anti-inflamatorios podem reduzir o efeito anti-hipertensivo de antagonistas da angiotensina II e aumentar o risco de comprometimento renal.",
        "catalogo_sqlite",
        "100290226_etoricoxibe_profissional.txt - secao Interacoes Medicamentosas",
        "A coadministracao de anti-inflamatorios com antagonistas da angiotensina II pode atenuar o efeito anti-hipertensivo e comprometer a funcao renal.",
    ),
    (
        "ibuprofeno::losartana",
        "ibuprofeno",
        "losartana",
        "moderada",
        "O ibuprofeno pode diminuir a eficacia anti-hipertensiva da losartana e elevar o risco de reducao da filtracao glomerular em pacientes susceptiveis.",
        "catalogo_sqlite",
        "Bula profissional losartana potassica - secao Interacoes Medicamentosas",
        "Anti-inflamatorios nao esteroidais podem reduzir o efeito anti-hipertensivo de antagonistas dos receptores de angiotensina II.",
    ),
    (
        "paracetamol::varfarina",
        "paracetamol",
        "varfarina",
        "moderada",
        "O uso regular e prolongado de paracetamol em doses elevadas pode potencializar o efeito anticoagulante da varfarina.",
        "catalogo_sqlite",
        "Bula profissional paracetamol - secao Interacoes Medicamentosas",
        "O efeito anticoagulante da varfarina pode ser aumentado pelo uso diario prolongado de paracetamol, com aumento do risco de sangramento.",
    ),
)

PERFIS_SINTETICOS_DE_DEMONSTRACAO: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "perfil_sintetico_ana",
        "Ana Sintetica",
        "dipirona",
        "fibrilacao atrial em uso de anticoagulante",
        "Perfil sintetico criado exclusivamente para testes e demonstracao academica.",
    ),
    (
        "perfil_sintetico_carlos",
        "Carlos Sintetico",
        "nenhuma alergia informada",
        "hipertensao arterial sistemica",
        "Perfil sintetico criado exclusivamente para testes e demonstracao academica.",
    ),
)

MEDICAMENTOS_DOS_PERFIS_SINTETICOS: tuple[tuple[str, str, str], ...] = (
    ("perfil_sintetico_ana", "varfarina", "5 mg uma vez ao dia"),
    ("perfil_sintetico_carlos", "losartana", "50 mg uma vez ao dia"),
)


def abrir_conexao_sqlite(
    caminho_do_banco: Path,
    *,
    isolation_level: str | None = "",
) -> sqlite3.Connection:
    """Abre conexao SQLite garantindo criacao do diretorio pai e integridade referencial."""
    caminho_do_banco.parent.mkdir(parents=True, exist_ok=True)
    conexao = sqlite3.connect(
        caminho_do_banco,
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


def criar_esquema_do_banco(conexao: sqlite3.Connection) -> None:
    """Cria as tabelas principais do sistema sem quebrar transacoes em aberto."""
    instrucoes = (
        """
        CREATE TABLE IF NOT EXISTS medicamentos (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            nome_padronizado TEXT NOT NULL UNIQUE,
            principio_ativo TEXT NOT NULL,
            classe_terapeutica TEXT NOT NULL,
            via_de_administracao TEXT NOT NULL,
            referencia_da_bula TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS interacoes_registradas (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            chave_canonica_do_par TEXT NOT NULL UNIQUE,
            medicamento_origem TEXT NOT NULL,
            medicamento_destino TEXT NOT NULL,
            nivel_de_gravidade TEXT NOT NULL,
            resumo_clinico TEXT NOT NULL,
            origem_da_evidencia TEXT NOT NULL,
            referencia_da_fonte TEXT NOT NULL,
            trecho_de_sustentacao TEXT NOT NULL,
            FOREIGN KEY (medicamento_origem) REFERENCES medicamentos (nome_padronizado),
            FOREIGN KEY (medicamento_destino) REFERENCES medicamentos (nome_padronizado)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS perfis_de_pacientes (
            identificador_do_perfil TEXT PRIMARY KEY,
            nome_sintetico TEXT NOT NULL,
            alergias_declaradas TEXT NOT NULL DEFAULT '',
            condicoes_declaradas TEXT NOT NULL DEFAULT '',
            observacoes TEXT NOT NULL DEFAULT ''
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS catalogo_de_medicamentos_para_perfis (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            nome_do_medicamento TEXT NOT NULL UNIQUE,
            origem_do_catalogo TEXT NOT NULL,
            modo_do_indice TEXT NOT NULL DEFAULT '',
            identidade_dos_metadados TEXT NOT NULL DEFAULT '',
            atualizado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS estado_sincronizacao_catalogo_medicamentos (
            identificador INTEGER PRIMARY KEY CHECK (identificador = 1),
            modo_do_indice TEXT NOT NULL,
            caminho_diretorio_indice TEXT NOT NULL,
            arquivo_metadados TEXT NOT NULL,
            sha256_metadados TEXT NOT NULL,
            sha256_faiss TEXT NOT NULL,
            quantidade_nomes_indice INTEGER NOT NULL,
            quantidade_total_catalogo INTEGER NOT NULL,
            sincronizado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS medicamentos_do_paciente (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            identificador_do_perfil TEXT NOT NULL,
            nome_padronizado_do_medicamento TEXT NOT NULL,
            posologia_informada TEXT NOT NULL DEFAULT '',
            UNIQUE (identificador_do_perfil, nome_padronizado_do_medicamento),
            FOREIGN KEY (identificador_do_perfil) REFERENCES perfis_de_pacientes (identificador_do_perfil),
            FOREIGN KEY (nome_padronizado_do_medicamento)
                REFERENCES catalogo_de_medicamentos_para_perfis (nome_do_medicamento)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS historico_de_conversas (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            identificador_do_perfil TEXT NOT NULL,
            identificador_da_sessao TEXT NOT NULL,
            identificador_do_turno TEXT NOT NULL,
            papel_da_mensagem TEXT NOT NULL,
            conteudo_da_mensagem TEXT NOT NULL,
            criado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (
                identificador_do_perfil,
                identificador_da_sessao,
                identificador_do_turno,
                papel_da_mensagem
            ),
            FOREIGN KEY (identificador_do_perfil) REFERENCES perfis_de_pacientes (identificador_do_perfil)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS snapshots_fonte_medicamentos (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            fonte TEXT NOT NULL,
            url_origem TEXT NOT NULL DEFAULT '',
            versao_ou_data TEXT NOT NULL,
            sha256_arquivo TEXT NOT NULL UNIQUE,
            quantidade_registros INTEGER NOT NULL DEFAULT 0,
            ativo INTEGER NOT NULL DEFAULT 0 CHECK (ativo IN (0, 1)),
            importado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS registros_fonte_medicamentos (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            id_snapshot INTEGER NOT NULL,
            fonte TEXT NOT NULL,
            numero_registro_produto TEXT NOT NULL,
            numero_processo TEXT NOT NULL DEFAULT '',
            nome_produto TEXT NOT NULL,
            nome_produto_normalizado TEXT NOT NULL,
            tipo_produto TEXT NOT NULL DEFAULT '',
            categoria_regulatoria TEXT NOT NULL DEFAULT '',
            classe_terapeutica TEXT NOT NULL DEFAULT '',
            empresa_detentora TEXT NOT NULL DEFAULT '',
            situacao_registro TEXT NOT NULL DEFAULT '',
            data_vencimento_registro TEXT NOT NULL DEFAULT '',
            apresentacao TEXT NOT NULL DEFAULT '',
            UNIQUE (id_snapshot, numero_registro_produto, apresentacao),
            FOREIGN KEY (id_snapshot) REFERENCES snapshots_fonte_medicamentos (identificador)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS ingredientes_registro_medicamento (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            id_registro_fonte INTEGER NOT NULL,
            nome_ingrediente TEXT NOT NULL,
            nome_ingrediente_normalizado TEXT NOT NULL,
            ordem INTEGER NOT NULL DEFAULT 0,
            UNIQUE (id_registro_fonte, nome_ingrediente_normalizado),
            FOREIGN KEY (id_registro_fonte)
                REFERENCES registros_fonte_medicamentos (identificador)
                ON DELETE CASCADE
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS conciliacao_medicamentos_catalogo (
            nome_do_medicamento TEXT PRIMARY KEY,
            status_identificacao TEXT NOT NULL CHECK (
                status_identificacao IN (
                    'pendente',
                    'identificado',
                    'ambiguo',
                    'sem_correspondencia',
                    'desatualizado'
                )
            ),
            id_registro_fonte INTEGER,
            id_snapshot INTEGER,
            fonte TEXT NOT NULL DEFAULT '',
            identificador_externo TEXT NOT NULL DEFAULT '',
            versao_ou_hash TEXT NOT NULL DEFAULT '',
            data_referencia TEXT NOT NULL DEFAULT '',
            situacao_regulatoria TEXT NOT NULL DEFAULT '',
            metodo TEXT NOT NULL DEFAULT '',
            evidencia_json TEXT NOT NULL DEFAULT '{}',
            revisor_humano TEXT NOT NULL DEFAULT '',
            atualizado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (nome_do_medicamento)
                REFERENCES catalogo_de_medicamentos_para_perfis (nome_do_medicamento),
            FOREIGN KEY (id_registro_fonte)
                REFERENCES registros_fonte_medicamentos (identificador),
            FOREIGN KEY (id_snapshot)
                REFERENCES snapshots_fonte_medicamentos (identificador)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS historico_decisoes_conciliacao (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            nome_do_medicamento TEXT NOT NULL,
            status_anterior TEXT NOT NULL DEFAULT '',
            status_novo TEXT NOT NULL CHECK (
                status_novo IN (
                    'pendente',
                    'identificado',
                    'ambiguo',
                    'sem_correspondencia',
                    'desatualizado'
                )
            ),
            id_registro_fonte INTEGER,
            id_snapshot INTEGER,
            metodo TEXT NOT NULL,
            decisao TEXT NOT NULL,
            evidencia_json TEXT NOT NULL DEFAULT '{}',
            revisor_humano TEXT NOT NULL DEFAULT '',
            justificativa TEXT NOT NULL DEFAULT '',
            registrado_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (nome_do_medicamento)
                REFERENCES catalogo_de_medicamentos_para_perfis (nome_do_medicamento),
            FOREIGN KEY (id_registro_fonte)
                REFERENCES registros_fonte_medicamentos (identificador),
            FOREIGN KEY (id_snapshot)
                REFERENCES snapshots_fonte_medicamentos (identificador)
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_registros_fonte_nome_norm
        ON registros_fonte_medicamentos (id_snapshot, nome_produto_normalizado);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_registros_fonte_num_reg
        ON registros_fonte_medicamentos (id_snapshot, numero_registro_produto);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_historico_conciliacao_nome
        ON historico_decisoes_conciliacao (nome_do_medicamento, identificador);
        """,
    )
    for instrucao in instrucoes:
        conexao.execute(instrucao)


def garantir_catalogo_legado_de_selecao(conexao: sqlite3.Connection) -> None:
    """Garante no catalogo de selecao todos os nomes legados e ja vinculados a perfis."""
    tabela_medicamentos = conexao.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'medicamentos';"
    ).fetchone()
    if tabela_medicamentos is not None:
        conexao.execute(
            """
            INSERT OR IGNORE INTO catalogo_de_medicamentos_para_perfis (
                nome_do_medicamento,
                origem_do_catalogo
            )
            SELECT nome_padronizado, ?
            FROM medicamentos;
            """,
            (ORIGEM_CATALOGO_LEGADO,),
        )

    tabela_paciente = conexao.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'medicamentos_do_paciente';"
    ).fetchone()
    if tabela_paciente is not None:
        conexao.execute(
            """
            INSERT OR IGNORE INTO catalogo_de_medicamentos_para_perfis (
                nome_do_medicamento,
                origem_do_catalogo
            )
            SELECT DISTINCT nome_padronizado_do_medicamento, ?
            FROM medicamentos_do_paciente;
            """,
            (ORIGEM_CATALOGO_PERFIL_PRESERVADO,),
        )


def tabela_medicamentos_do_paciente_referencia_catalogo(
    conexao: sqlite3.Connection,
) -> bool:
    """Verifica se `medicamentos_do_paciente` ja referencia o catalogo de selecao."""
    chaves = conexao.execute(
        "PRAGMA foreign_key_list('medicamentos_do_paciente');"
    ).fetchall()
    referencia_catalogo = False
    referencia_legado = False
    for _, _, tabela_alvo, coluna_origem, coluna_alvo, *_ in chaves:
        if coluna_origem == "nome_padronizado_do_medicamento":
            if (
                tabela_alvo == "catalogo_de_medicamentos_para_perfis"
                and coluna_alvo == "nome_do_medicamento"
            ):
                referencia_catalogo = True
            elif tabela_alvo == "medicamentos":
                referencia_legado = True
    return referencia_catalogo and not referencia_legado


def _ler_sequencia_autoincremento(
    conexao: sqlite3.Connection,
    nome_da_tabela: str,
) -> int | None:
    possui_sequencia = conexao.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence';"
    ).fetchone()
    if possui_sequencia is None:
        return None
    linha = conexao.execute(
        "SELECT seq FROM sqlite_sequence WHERE name = ?;",
        (nome_da_tabela,),
    ).fetchone()
    return int(linha[0]) if linha is not None and linha[0] is not None else None


def _preservar_sequencia_autoincremento(
    conexao: sqlite3.Connection,
    nome_da_tabela: str,
    sequencia_anterior: int | None,
) -> None:
    if sequencia_anterior is None:
        return
    possui_sequencia = conexao.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence';"
    ).fetchone()
    if possui_sequencia is None:
        return
    sequencia_atual = _ler_sequencia_autoincremento(conexao, nome_da_tabela)
    if sequencia_atual is None:
        conexao.execute(
            "INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?);",
            (nome_da_tabela, sequencia_anterior),
        )
    elif sequencia_anterior > sequencia_atual:
        conexao.execute(
            "UPDATE sqlite_sequence SET seq = ? WHERE name = ?;",
            (sequencia_anterior, nome_da_tabela),
        )


def migrar_catalogo_de_selecao_medicamentos(
    conexao: sqlite3.Connection,
    *,
    _apos_copia: Callable[[sqlite3.Connection], None] | None = None,
) -> bool:
    """Migra `medicamentos_do_paciente` para o catalogo de selecao de forma idempotente."""
    tabela_paciente = conexao.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'medicamentos_do_paciente';"
    ).fetchone()
    if tabela_paciente is None:
        return False

    criar_esquema_do_banco(conexao)
    garantir_catalogo_legado_de_selecao(conexao)

    if tabela_medicamentos_do_paciente_referencia_catalogo(conexao):
        violacoes = conexao.execute("PRAGMA foreign_key_check;").fetchall()
        if violacoes:
            raise sqlite3.IntegrityError(
                f"Violacao de integridade referencial detectada no banco: {violacoes}"
            )
        return False

    sequencia_anterior = _ler_sequencia_autoincremento(conexao, "medicamentos_do_paciente")

    conexao.execute("DROP TABLE IF EXISTS medicamentos_do_paciente__migracao;")
    conexao.execute(
        """
        CREATE TABLE medicamentos_do_paciente__migracao (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            identificador_do_perfil TEXT NOT NULL,
            nome_padronizado_do_medicamento TEXT NOT NULL,
            posologia_informada TEXT NOT NULL DEFAULT '',
            UNIQUE (identificador_do_perfil, nome_padronizado_do_medicamento),
            FOREIGN KEY (identificador_do_perfil) REFERENCES perfis_de_pacientes (identificador_do_perfil),
            FOREIGN KEY (nome_padronizado_do_medicamento)
                REFERENCES catalogo_de_medicamentos_para_perfis (nome_do_medicamento)
        );
        """
    )
    conexao.execute(
        """
        INSERT INTO medicamentos_do_paciente__migracao (
            identificador,
            identificador_do_perfil,
            nome_padronizado_do_medicamento,
            posologia_informada
        )
        SELECT
            identificador,
            identificador_do_perfil,
            nome_padronizado_do_medicamento,
            posologia_informada
        FROM medicamentos_do_paciente
        ORDER BY identificador ASC;
        """
    )

    if _apos_copia is not None:
        _apos_copia(conexao)

    conexao.execute("DROP TABLE medicamentos_do_paciente;")
    conexao.execute(
        "ALTER TABLE medicamentos_do_paciente__migracao RENAME TO medicamentos_do_paciente;"
    )
    _preservar_sequencia_autoincremento(
        conexao,
        "medicamentos_do_paciente",
        sequencia_anterior,
    )

    violacoes = conexao.execute("PRAGMA foreign_key_check;").fetchall()
    if violacoes:
        raise sqlite3.IntegrityError(
            f"Violacao de integridade referencial detectada apos migracao: {violacoes}"
        )
    return True


def migrar_banco_de_dados_para_catalogo_de_selecao(
    caminho_do_banco: Path,
    *,
    _apos_copia: Callable[[sqlite3.Connection], None] | None = None,
) -> bool:
    """Executa a migracao do catalogo de selecao em transacao unica com rollback em erro."""
    conexao = abrir_conexao_sqlite(caminho_do_banco, isolation_level=None)
    try:
        conexao.execute("BEGIN IMMEDIATE;")
        migrado = migrar_catalogo_de_selecao_medicamentos(
            conexao,
            _apos_copia=_apos_copia,
        )
        conexao.execute("COMMIT;")
        return migrado
    except Exception:
        if conexao.in_transaction:
            conexao.execute("ROLLBACK;")
        raise
    finally:
        conexao.close()


def migrar_banco_de_dados_para_conciliacao_medicamentos(
    caminho_do_banco: Path,
    *,
    _apos_esquema: Callable[[sqlite3.Connection], None] | None = None,
) -> bool:
    """Garante de forma transacional e idempotente as tabelas de conciliacao de medicamentos."""
    tabelas_alvo = {
        "snapshots_fonte_medicamentos",
        "registros_fonte_medicamentos",
        "ingredientes_registro_medicamento",
        "conciliacao_medicamentos_catalogo",
        "historico_decisoes_conciliacao",
    }
    conexao = abrir_conexao_sqlite(caminho_do_banco, isolation_level=None)
    try:
        conexao.execute("BEGIN IMMEDIATE;")
        existentes_antes = {
            str(linha[0])
            for linha in conexao.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        criar_esquema_do_banco(conexao)
        garantir_catalogo_legado_de_selecao(conexao)
        migrar_catalogo_de_selecao_medicamentos(conexao)
        if _apos_esquema is not None:
            _apos_esquema(conexao)
        violacoes = conexao.execute("PRAGMA foreign_key_check;").fetchall()
        if violacoes:
            raise sqlite3.IntegrityError(
                f"Violacao de integridade referencial detectada na migracao de conciliacao: {violacoes}"
            )
        conexao.execute("COMMIT;")
        return not tabelas_alvo.issubset(existentes_antes)
    except Exception:
        if conexao.in_transaction:
            conexao.execute("ROLLBACK;")
        raise
    finally:
        conexao.close()


def popular_medicamentos_de_referencia(conexao: sqlite3.Connection) -> None:
    """Insere medicamentos de referencia sem duplicar registros existentes."""
    conexao.executemany(
        """
        INSERT OR IGNORE INTO medicamentos (
            nome_padronizado,
            principio_ativo,
            classe_terapeutica,
            via_de_administracao,
            referencia_da_bula
        ) VALUES (?, ?, ?, ?, ?);
        """,
        MEDICAMENTOS_DE_REFERENCIA,
    )


def popular_interacoes_de_referencia(conexao: sqlite3.Connection) -> None:
    """Insere interacoes medicamentosas com proveniencia explicita sem duplicidade."""
    conexao.executemany(
        """
        INSERT OR IGNORE INTO interacoes_registradas (
            chave_canonica_do_par,
            medicamento_origem,
            medicamento_destino,
            nivel_de_gravidade,
            resumo_clinico,
            origem_da_evidencia,
            referencia_da_fonte,
            trecho_de_sustentacao
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """,
        INTERACOES_DE_REFERENCIA,
    )


def popular_perfis_sinteticos(conexao: sqlite3.Connection) -> None:
    """Insere perfis sinteticos de demonstracao e seus medicamentos continuos."""
    conexao.executemany(
        """
        INSERT OR IGNORE INTO perfis_de_pacientes (
            identificador_do_perfil,
            nome_sintetico,
            alergias_declaradas,
            condicoes_declaradas,
            observacoes
        ) VALUES (?, ?, ?, ?, ?);
        """,
        PERFIS_SINTETICOS_DE_DEMONSTRACAO,
    )
    conexao.executemany(
        """
        INSERT OR IGNORE INTO medicamentos_do_paciente (
            identificador_do_perfil,
            nome_padronizado_do_medicamento,
            posologia_informada
        ) VALUES (?, ?, ?);
        """,
        MEDICAMENTOS_DOS_PERFIS_SINTETICOS,
    )


_VERSAO_DO_ESQUEMA_SQLITE = 1


def inicializar_banco_de_dados(
    caminho_do_banco: Path | None = None,
    *,
    reutilizar_se_inicializado: bool = False,
) -> Path:
    """Cria esquema, migra catalogo de selecao e popula dados iniciais de forma idempotente."""
    caminho_alvo = caminho_do_banco
    if caminho_alvo is None:
        configuracao = carregar_configuracao_do_sistema()
        caminho_alvo = configuracao.caminho_do_banco_de_dados_sqlite

    conexao = abrir_conexao_sqlite(caminho_alvo, isolation_level=None)
    try:
        if reutilizar_se_inicializado:
            versao = conexao.execute("PRAGMA user_version;").fetchone()[0]
            if versao == _VERSAO_DO_ESQUEMA_SQLITE:
                return caminho_alvo
        conexao.execute("BEGIN IMMEDIATE;")
        criar_esquema_do_banco(conexao)
        popular_medicamentos_de_referencia(conexao)
        garantir_catalogo_legado_de_selecao(conexao)
        migrar_catalogo_de_selecao_medicamentos(conexao)
        popular_interacoes_de_referencia(conexao)
        popular_perfis_sinteticos(conexao)
        violacoes = conexao.execute("PRAGMA foreign_key_check;").fetchall()
        if violacoes:
            raise sqlite3.IntegrityError(
                f"Violacao de integridade referencial detectada na inicializacao: {violacoes}"
            )
        conexao.execute(f"PRAGMA user_version = {_VERSAO_DO_ESQUEMA_SQLITE};")
        conexao.execute("COMMIT;")
    except Exception:
        if conexao.in_transaction:
            conexao.execute("ROLLBACK;")
        raise
    finally:
        conexao.close()
    return caminho_alvo


def main() -> None:
    """Ponto de entrada de linha de comando para inicializar o banco SQLite."""
    caminho_criado = inicializar_banco_de_dados()
    print(f"Banco SQLite inicializado com sucesso em: {caminho_criado}")


if __name__ == "__main__":
    main()
