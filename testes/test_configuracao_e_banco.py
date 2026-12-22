"""Testes unitarios e de integracao local para configuracao, contratos e SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from fonte.configuracao.configuracao_do_sistema import (
    aplicar_configuracao_langsmith,
    carregar_configuracao_do_sistema,
)
from fonte.configuracao.contratos_de_dominio import (
    AnaliseDeInteracaoEstruturada,
    EstadoDaConsulta,
    EvidenciaDocumental,
    NivelDeGravidade,
    OrigemDaEvidencia,
    ResultadoDeConsultaDeFonte,
)
from scripts.inicializar_banco_de_dados import (
    INTERACOES_DE_REFERENCIA,
    MEDICAMENTOS_DE_REFERENCIA,
    inicializar_banco_de_dados,
)


@pytest.mark.unitario
def test_carregar_configuracao_com_valores_padrao() -> None:
    configuracao = carregar_configuracao_do_sistema(ambiente={}, carregar_arquivo_env=False)

    assert configuracao.backend_do_indice_vetorial == "faiss"
    assert configuracao.caminho_do_indice_vetorial_integral is None
    assert configuracao.rastreamento_langsmith_ativo is False
    assert configuracao.chave_de_api_opencode_go is None


@pytest.mark.unitario
def test_carregar_configuracao_aceita_variaveis_e_aliases_langsmith() -> None:
    ambiente_customizado = {
        "OPENCODE_GO_API_KEY": "chave-teste-opencode",
        "OPENCODE_GO_PROTOCOL": "openai",
        "CAMINHO_DO_INDICE_FAISS_INTEGRAL": "dados/indice_externo",
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": "chave-teste-langsmith",
        "LANGCHAIN_PROJECT": "projeto-avaliacao",
    }

    configuracao = carregar_configuracao_do_sistema(
        ambiente=ambiente_customizado,
        carregar_arquivo_env=False,
    )

    assert configuracao.chave_de_api_opencode_go is not None
    assert configuracao.chave_de_api_opencode_go.get_secret_value() == "chave-teste-opencode"
    assert configuracao.protocolo_opencode_go == "openai"
    assert configuracao.caminho_do_indice_vetorial_integral == Path("dados/indice_externo")
    assert configuracao.rastreamento_langsmith_ativo is True
    assert configuracao.chave_de_api_langsmith is not None
    assert configuracao.chave_de_api_langsmith.get_secret_value() == "chave-teste-langsmith"
    assert configuracao.nome_do_projeto_langsmith == "projeto-avaliacao"


@pytest.mark.unitario
def test_aplicar_configuracao_langsmith_propaga_variaveis_quando_ativo() -> None:
    configuracao = carregar_configuracao_do_sistema(
        ambiente={
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "chave-teste-langsmith",
            "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
            "LANGSMITH_PROJECT": "agente-bulas-interacoes",
            "LANGSMITH_WORKSPACE_ID": "ws-123",
        },
        carregar_arquivo_env=False,
    )
    ambiente_alvo: dict[str, str] = {}

    ativo = aplicar_configuracao_langsmith(configuracao, ambiente=ambiente_alvo)

    assert ativo is True
    assert ambiente_alvo == {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "chave-teste-langsmith",
        "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
        "LANGSMITH_PROJECT": "agente-bulas-interacoes",
        "LANGSMITH_WORKSPACE_ID": "ws-123",
    }


@pytest.mark.unitario
def test_aplicar_configuracao_langsmith_ignora_quando_desativado_ou_sem_chave() -> None:
    config_desativada = carregar_configuracao_do_sistema(
        ambiente={
            "LANGSMITH_TRACING": "false",
            "LANGSMITH_API_KEY": "chave-teste-langsmith",
        },
        carregar_arquivo_env=False,
    )
    config_sem_chave = carregar_configuracao_do_sistema(
        ambiente={"LANGSMITH_TRACING": "true"},
        carregar_arquivo_env=False,
    )
    ambiente_alvo: dict[str, str] = {}

    assert aplicar_configuracao_langsmith(config_desativada, ambiente=ambiente_alvo) is False
    assert aplicar_configuracao_langsmith(config_sem_chave, ambiente=ambiente_alvo) is False
    assert ambiente_alvo == {}


@pytest.mark.unitario
def test_contratos_de_dominio_validam_evidencia_e_analise_estruturada() -> None:
    evidencia = EvidenciaDocumental(
        identificador="ev-01",
        referencia="Bula profissional varfarina sodica",
        trecho_ou_dado="Uso concomitante com ibuprofeno aumenta risco de sangramento.",
        origem=OrigemDaEvidencia.CATALOGO_SQLITE,
    )
    resultado = ResultadoDeConsultaDeFonte(
        estado=EstadoDaConsulta.DADOS_ENCONTRADOS,
        origem=OrigemDaEvidencia.CATALOGO_SQLITE,
        evidencias=[evidencia],
    )
    analise = AnaliseDeInteracaoEstruturada(
        medicamentos_analisados=["varfarina", "ibuprofeno"],
        nivel_de_gravidade=NivelDeGravidade.GRAVE,
        resumo_da_analise="Aumento do risco hemorragico.",
        recomendacao_informativa="Consultar prescritor antes de associar os farmacos.",
        fontes_citadas=[evidencia.referencia],
    )

    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert len(resultado.evidencias) == 1
    assert analise.nivel_de_gravidade == NivelDeGravidade.GRAVE


@pytest.mark.unitario
def test_contratos_rejeitam_gravidade_invalida_e_lista_vazia() -> None:
    with pytest.raises(ValidationError):
        AnaliseDeInteracaoEstruturada(
            medicamentos_analisados=["varfarina"],
            nivel_de_gravidade="critica_inexistente",
            resumo_da_analise="Resumo",
            recomendacao_informativa="Orientacao",
        )

    with pytest.raises(ValidationError):
        AnaliseDeInteracaoEstruturada(
            medicamentos_analisados=["   "],
            nivel_de_gravidade=NivelDeGravidade.MODERADA,
            resumo_da_analise="Resumo",
            recomendacao_informativa="Orientacao",
        )


@pytest.mark.integracao_local
def test_inicializar_banco_de_dados_cria_tabelas_e_preserva_idempotencia(
    tmp_path: Path,
) -> None:
    caminho_temporario = tmp_path / "banco_teste.sqlite3"

    caminho_retornado = inicializar_banco_de_dados(caminho_temporario)
    assert caminho_retornado == caminho_temporario
    assert caminho_temporario.is_file()

    inicializar_banco_de_dados(caminho_temporario)

    conexao = sqlite3.connect(caminho_temporario)
    try:
        tabelas = {
            linha[0]
            for linha in conexao.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        assert {
            "medicamentos",
            "interacoes_registradas",
            "perfis_de_pacientes",
            "medicamentos_do_paciente",
            "historico_de_conversas",
        }.issubset(tabelas)

        total_medicamentos = conexao.execute("SELECT COUNT(*) FROM medicamentos;").fetchone()[0]
        total_interacoes = conexao.execute(
            "SELECT COUNT(*) FROM interacoes_registradas;"
        ).fetchone()[0]
        proveniencia = conexao.execute(
            """
            SELECT origem_da_evidencia, referencia_da_fonte, trecho_de_sustentacao
            FROM interacoes_registradas
            WHERE chave_canonica_do_par = 'ibuprofeno::varfarina';
            """
        ).fetchone()
    finally:
        conexao.close()

    assert total_medicamentos == len(MEDICAMENTOS_DE_REFERENCIA)
    assert total_interacoes == len(INTERACOES_DE_REFERENCIA)
    assert proveniencia is not None
    assert proveniencia[0] == "catalogo_sqlite"
    assert "varfarina" in proveniencia[1].lower()
    assert "hemorragia" in proveniencia[2].lower()


@pytest.mark.integracao_local
def test_repositorio_de_perfis_cria_lista_reabre_e_preserva_idempotencia(
    tmp_path: Path,
) -> None:
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    caminho_banco = tmp_path / "perfis_repositorio.sqlite3"
    inicializar_banco_de_dados(caminho_banco)

    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    medicamentos_catalogo = repositorio.listar_medicamentos()
    assert medicamentos_catalogo == sorted(item[0] for item in MEDICAMENTOS_DE_REFERENCIA)

    id_sem_medicamentos = repositorio.criar_perfil(
        nome="  Beatriz Sintetica  ",
        alergias="   ",
        condicoes="  asma leve  ",
        medicamentos=[],
    )
    id_com_multiplos = repositorio.criar_perfil(
        nome="Daniel Sintetico",
        alergias="  penicilina ",
        condicoes="",
        medicamentos=[
            ("varfarina", "5 mg uma vez ao dia"),
            ("losartana", "50 mg pela manha"),
        ],
    )
    id_homonimo = repositorio.criar_perfil(
        nome="Daniel Sintetico",
        alergias="",
        condicoes="hipertensao",
        medicamentos=[("omeprazol", "")],
    )

    assert len({id_sem_medicamentos, id_com_multiplos, id_homonimo}) == 3

    perfis_imediatos = repositorio.listar_perfis()
    assert perfis_imediatos == sorted(perfis_imediatos, key=lambda item: (item[1], item[0]))
    ids_listados = {item[0] for item in perfis_imediatos}
    assert {
        "perfil_sintetico_ana",
        "perfil_sintetico_carlos",
        id_sem_medicamentos,
        id_com_multiplos,
        id_homonimo,
    } == ids_listados

    # Reabrir repositorio e reexecutar inicializacao idempotente sem perder dados
    inicializar_banco_de_dados(caminho_banco)
    repositorio_reaberto = RepositorioDePerfisSqlite(caminho_banco)
    assert repositorio_reaberto.listar_perfis() == perfis_imediatos

    conexao = sqlite3.connect(caminho_banco)
    try:
        linha_sem_med = conexao.execute(
            """
            SELECT nome_sintetico, alergias_declaradas, condicoes_declaradas, observacoes
            FROM perfis_de_pacientes
            WHERE identificador_do_perfil = ?;
            """,
            (id_sem_medicamentos,),
        ).fetchone()
        assert linha_sem_med == (
            "Beatriz Sintetica",
            "nenhuma alergia informada",
            "asma leve",
            "",
        )
        meds_sem = conexao.execute(
            """
            SELECT nome_padronizado_do_medicamento, posologia_informada
            FROM medicamentos_do_paciente
            WHERE identificador_do_perfil = ?;
            """,
            (id_sem_medicamentos,),
        ).fetchall()
        assert meds_sem == []

        meds_multiplos = conexao.execute(
            """
            SELECT nome_padronizado_do_medicamento, posologia_informada
            FROM medicamentos_do_paciente
            WHERE identificador_do_perfil = ?
            ORDER BY nome_padronizado_do_medicamento;
            """,
            (id_com_multiplos,),
        ).fetchall()
        assert meds_multiplos == [
            ("losartana", "50 mg pela manha"),
            ("varfarina", "5 mg uma vez ao dia"),
        ]

        meds_homonimo = conexao.execute(
            """
            SELECT nome_padronizado_do_medicamento, posologia_informada
            FROM medicamentos_do_paciente
            WHERE identificador_do_perfil = ?;
            """,
            (id_homonimo,),
        ).fetchall()
        assert meds_homonimo == [("omeprazol", "")]
    finally:
        conexao.close()


@pytest.mark.integracao_local
@pytest.mark.parametrize(
    ("nome", "medicamentos"),
    [
        ("   ", []),
        ("Perfil Valido", [("", "")]),
        ("Perfil Valido", [("   ", "10 mg ao dia")]),
        ("Perfil Valido", [("varfarina", "5 mg"), (" varfarina ", "2 mg")]),
        ("Perfil Valido", [("medicamento_fora_do_catalogo", "1 comprimido")]),
        ("Perfil Valido", [("Varfarina", "5 mg")]),
    ],
)
def test_repositorio_de_perfis_rejeita_entradas_invalidas_sem_persistir(
    tmp_path: Path,
    nome: str,
    medicamentos: list[tuple[str, str]],
) -> None:
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    caminho_banco = tmp_path / "perfis_invalidos.sqlite3"
    inicializar_banco_de_dados(caminho_banco)
    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    perfis_antes = repositorio.listar_perfis()

    with pytest.raises(ValueError) as exc_info:
        repositorio.criar_perfil(
            nome=nome,
            alergias="alergia_sensivel_teste",
            condicoes="condicao_sensivel_teste",
            medicamentos=medicamentos,
        )

    mensagem_erro = str(exc_info.value).lower()
    assert "alergia_sensivel_teste" not in mensagem_erro
    assert "condicao_sensivel_teste" not in mensagem_erro
    assert "medicamento_fora_do_catalogo" not in mensagem_erro
    assert repositorio.listar_perfis() == perfis_antes


@pytest.mark.integracao_local
def test_repositorio_de_perfis_faz_rollback_integral_em_falha_no_segundo_medicamento(
    tmp_path: Path,
) -> None:
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    caminho_banco = tmp_path / "perfis_rollback.sqlite3"
    inicializar_banco_de_dados(caminho_banco)

    conexao = sqlite3.connect(caminho_banco)
    try:
        with conexao:
            conexao.execute(
                """
                CREATE TRIGGER falhar_no_segundo_medicamento
                BEFORE INSERT ON medicamentos_do_paciente
                WHEN NEW.nome_padronizado_do_medicamento = 'losartana'
                BEGIN
                    SELECT RAISE(ABORT, 'falha controlada no segundo medicamento');
                END;
                """
            )
    finally:
        conexao.close()

    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    perfis_antes = repositorio.listar_perfis()

    with pytest.raises(sqlite3.IntegrityError):
        repositorio.criar_perfil(
            nome="Perfil Rollback",
            alergias="nenhuma",
            condicoes="teste",
            medicamentos=[
                ("varfarina", "5 mg"),
                ("losartana", "50 mg"),
            ],
        )

    assert repositorio.listar_perfis() == perfis_antes
    conexao = sqlite3.connect(caminho_banco)
    try:
        total_perfis_rollback = conexao.execute(
            "SELECT COUNT(*) FROM perfis_de_pacientes WHERE nome_sintetico = 'Perfil Rollback';"
        ).fetchone()[0]
        total_meds_extras = conexao.execute(
            """
            SELECT COUNT(*) FROM medicamentos_do_paciente
            WHERE identificador_do_perfil NOT IN ('perfil_sintetico_ana', 'perfil_sintetico_carlos');
            """
        ).fetchone()[0]
    finally:
        conexao.close()

    assert total_perfis_rollback == 0
    assert total_meds_extras == 0


@pytest.mark.integracao_local
def test_repositorio_de_perfis_propaga_erro_em_banco_ausente_ou_sem_esquema(
    tmp_path: Path,
) -> None:
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    caminho_ausente = tmp_path / "inexistente.sqlite3"
    repositorio_ausente = RepositorioDePerfisSqlite(caminho_ausente)

    with pytest.raises(sqlite3.Error):
        repositorio_ausente.listar_perfis()
    with pytest.raises(sqlite3.Error):
        repositorio_ausente.listar_medicamentos()
    assert not caminho_ausente.exists()

    caminho_vazio = tmp_path / "sem_esquema.sqlite3"
    conexao = sqlite3.connect(caminho_vazio)
    conexao.close()

    repositorio_sem_esquema = RepositorioDePerfisSqlite(caminho_vazio)
    with pytest.raises(sqlite3.OperationalError):
        repositorio_sem_esquema.listar_perfis()
    with pytest.raises(sqlite3.OperationalError):
        repositorio_sem_esquema.listar_medicamentos()
    with pytest.raises(sqlite3.OperationalError):
        repositorio_sem_esquema.criar_perfil("Teste", "", "", [])


def _criar_banco_legado_para_teste(caminho: Path) -> None:
    """Cria banco no formato legado (FK de medicamentos_do_paciente -> medicamentos)."""
    conexao = sqlite3.connect(caminho)
    try:
        conexao.execute("PRAGMA foreign_keys = ON;")
        conexao.executescript(
            """
            CREATE TABLE medicamentos (
                identificador INTEGER PRIMARY KEY AUTOINCREMENT,
                nome_padronizado TEXT NOT NULL UNIQUE,
                principio_ativo TEXT NOT NULL,
                classe_terapeutica TEXT NOT NULL,
                via_de_administracao TEXT NOT NULL,
                referencia_da_bula TEXT NOT NULL
            );

            CREATE TABLE interacoes_registradas (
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

            CREATE TABLE perfis_de_pacientes (
                identificador_do_perfil TEXT PRIMARY KEY,
                nome_sintetico TEXT NOT NULL,
                alergias_declaradas TEXT NOT NULL DEFAULT '',
                condicoes_declaradas TEXT NOT NULL DEFAULT '',
                observacoes TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE medicamentos_do_paciente (
                identificador INTEGER PRIMARY KEY AUTOINCREMENT,
                identificador_do_perfil TEXT NOT NULL,
                nome_padronizado_do_medicamento TEXT NOT NULL,
                posologia_informada TEXT NOT NULL DEFAULT '',
                UNIQUE (identificador_do_perfil, nome_padronizado_do_medicamento),
                FOREIGN KEY (identificador_do_perfil) REFERENCES perfis_de_pacientes (identificador_do_perfil),
                FOREIGN KEY (nome_padronizado_do_medicamento) REFERENCES medicamentos (nome_padronizado)
            );

            CREATE TABLE historico_de_conversas (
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
            """
        )
        with conexao:
            conexao.executemany(
                """
                INSERT INTO medicamentos (
                    nome_padronizado, principio_ativo, classe_terapeutica,
                    via_de_administracao, referencia_da_bula
                ) VALUES (?, ?, ?, ?, ?);
                """,
                MEDICAMENTOS_DE_REFERENCIA,
            )
            conexao.executemany(
                """
                INSERT INTO interacoes_registradas (
                    chave_canonica_do_par, medicamento_origem, medicamento_destino,
                    nivel_de_gravidade, resumo_clinico, origem_da_evidencia,
                    referencia_da_fonte, trecho_de_sustentacao
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                INTERACOES_DE_REFERENCIA,
            )
            conexao.execute(
                """
                INSERT INTO perfis_de_pacientes (
                    identificador_do_perfil, nome_sintetico,
                    alergias_declaradas, condicoes_declaradas, observacoes
                ) VALUES (?, ?, ?, ?, ?);
                """,
                ("perfil_legado_1", "Paciente Legado 1", "dipirona", "hipertensao", "obs"),
            )
            conexao.execute(
                """
                INSERT INTO perfis_de_pacientes (
                    identificador_do_perfil, nome_sintetico,
                    alergias_declaradas, condicoes_declaradas, observacoes
                ) VALUES (?, ?, ?, ?, ?);
                """,
                ("perfil_legado_2", "Paciente Legado 2", "nenhuma alergia informada", "", ""),
            )
            # Insere IDs nao contiguos para validar preservacao de IDs e sqlite_sequence
            conexao.execute(
                """
                INSERT INTO medicamentos_do_paciente (
                    identificador, identificador_do_perfil,
                    nome_padronizado_do_medicamento, posologia_informada
                ) VALUES (10, 'perfil_legado_1', 'varfarina', '5 mg noite');
                """
            )
            conexao.execute(
                """
                INSERT INTO medicamentos_do_paciente (
                    identificador, identificador_do_perfil,
                    nome_padronizado_do_medicamento, posologia_informada
                ) VALUES (25, 'perfil_legado_1', 'losartana', '50 mg manha');
                """
            )
            conexao.execute(
                """
                INSERT INTO medicamentos_do_paciente (
                    identificador, identificador_do_perfil,
                    nome_padronizado_do_medicamento, posologia_informada
                ) VALUES (40, 'perfil_legado_2', 'varfarina', '2,5 mg noite');
                """
            )
            # Simula exclusao previa deixando sqlite_sequence acima do MAX(identificador)
            conexao.execute(
                "UPDATE sqlite_sequence SET seq = 99 WHERE name = 'medicamentos_do_paciente';"
            )
            conexao.execute(
                """
                INSERT INTO historico_de_conversas (
                    identificador_do_perfil, identificador_da_sessao,
                    identificador_do_turno, papel_da_mensagem, conteudo_da_mensagem
                ) VALUES (
                    'perfil_legado_1', 'streamlit:simulado:sessao_1',
                    'turno_1', 'usuario', 'Pergunta preservada'
                );
                """
            )
    finally:
        conexao.close()


def _snapshot_tabelas_legadas(caminho: Path) -> dict[str, list[tuple]]:
    conexao = sqlite3.connect(caminho)
    try:
        return {
            "medicamentos": conexao.execute(
                "SELECT * FROM medicamentos ORDER BY identificador;"
            ).fetchall(),
            "interacoes_registradas": conexao.execute(
                "SELECT * FROM interacoes_registradas ORDER BY identificador;"
            ).fetchall(),
            "perfis_de_pacientes": conexao.execute(
                "SELECT * FROM perfis_de_pacientes ORDER BY identificador_do_perfil;"
            ).fetchall(),
            "medicamentos_do_paciente": conexao.execute(
                "SELECT * FROM medicamentos_do_paciente ORDER BY identificador;"
            ).fetchall(),
            "historico_de_conversas": conexao.execute(
                "SELECT * FROM historico_de_conversas ORDER BY identificador;"
            ).fetchall(),
        }
    finally:
        conexao.close()


@pytest.mark.integracao_local
def test_migracao_banco_legado_preserva_dados_ids_sequencia_fks_e_idempotencia(
    tmp_path: Path,
) -> None:
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite
    from scripts.inicializar_banco_de_dados import (
        migrar_banco_de_dados_para_catalogo_de_selecao,
        tabela_medicamentos_do_paciente_referencia_catalogo,
    )

    caminho_banco = tmp_path / "legado.sqlite3"
    _criar_banco_legado_para_teste(caminho_banco)
    antes = _snapshot_tabelas_legadas(caminho_banco)

    migrado_primeira = migrar_banco_de_dados_para_catalogo_de_selecao(caminho_banco)
    assert migrado_primeira is True

    # Repetir migracao deve ser no-op idempotente
    migrado_segunda = migrar_banco_de_dados_para_catalogo_de_selecao(caminho_banco)
    assert migrado_segunda is False

    depois = _snapshot_tabelas_legadas(caminho_banco)
    assert depois == antes

    conexao = sqlite3.connect(caminho_banco)
    try:
        conexao.execute("PRAGMA foreign_keys = ON;")
        assert tabela_medicamentos_do_paciente_referencia_catalogo(conexao) is True
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
        seq = conexao.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'medicamentos_do_paciente';"
        ).fetchone()[0]
        assert seq == 99

        # Insere medicamento apenas no catalogo de selecao (sem inventar linha em `medicamentos`)
        with conexao:
            conexao.execute(
                """
                INSERT INTO catalogo_de_medicamentos_para_perfis (
                    nome_do_medicamento, origem_do_catalogo, modo_do_indice, identidade_dos_metadados
                ) VALUES ('noctal', 'faiss_amostra', 'amostra', 'hash_teste');
                """
            )
    finally:
        conexao.close()

    # Gravar novo perfil usando medicamento legado e medicamento novo do catalogo
    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    assert "noctal" in repositorio.listar_medicamentos()
    id_novo = repositorio.criar_perfil(
        nome="Perfil Pos Migracao",
        alergias="",
        condicoes="",
        medicamentos=[
            ("varfarina", "5 mg"),
            ("noctal", "1 comprimido a noite"),
        ],
    )
    id_segundo = repositorio.criar_perfil(
        nome="Outro Perfil Mesmo Med",
        alergias="",
        condicoes="",
        medicamentos=[("noctal", "meio comprimido")],
    )
    assert id_novo != id_segundo

    # Verificar tabela clinica `medicamentos` inalterada e sequencia preservada (> 99)
    conexao = sqlite3.connect(caminho_banco)
    try:
        assert conexao.execute("SELECT COUNT(*) FROM medicamentos;").fetchone()[0] == len(
            MEDICAMENTOS_DE_REFERENCIA
        )
        assert conexao.execute(
            "SELECT COUNT(*) FROM medicamentos WHERE nome_padronizado = 'noctal';"
        ).fetchone()[0] == 0
        novo_id_linha = conexao.execute(
            """
            SELECT MIN(identificador) FROM medicamentos_do_paciente
            WHERE identificador_do_perfil = ?;
            """,
            (id_novo,),
        ).fetchone()[0]
        assert novo_id_linha > 99
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        conexao.close()


@pytest.mark.integracao_local
def test_migracao_faz_rollback_integral_em_falha_apos_copia_e_permite_reexecucao(
    tmp_path: Path,
) -> None:
    from scripts.inicializar_banco_de_dados import (
        migrar_banco_de_dados_para_catalogo_de_selecao,
        tabela_medicamentos_do_paciente_referencia_catalogo,
    )

    caminho_banco = tmp_path / "legado_falha.sqlite3"
    _criar_banco_legado_para_teste(caminho_banco)
    antes = _snapshot_tabelas_legadas(caminho_banco)

    def simular_interrupcao(_conexao: sqlite3.Connection) -> None:
        raise RuntimeError("falha simulada apos copia e antes de confirmar")

    with pytest.raises(RuntimeError, match="falha simulada"):
        migrar_banco_de_dados_para_catalogo_de_selecao(
            caminho_banco,
            _apos_copia=simular_interrupcao,
        )

    # Apos rollback, dados originais e esquema legado permanecem intactos e utilizaveis
    assert _snapshot_tabelas_legadas(caminho_banco) == antes
    conexao = sqlite3.connect(caminho_banco)
    try:
        conexao.execute("PRAGMA foreign_keys = ON;")
        assert tabela_medicamentos_do_paciente_referencia_catalogo(conexao) is False
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
        tabela_temp = conexao.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'medicamentos_do_paciente__migracao';"
        ).fetchone()
        assert tabela_temp is None
    finally:
        conexao.close()

    # Reexecucao posterior conclui com sucesso
    assert migrar_banco_de_dados_para_catalogo_de_selecao(caminho_banco) is True
    assert _snapshot_tabelas_legadas(caminho_banco) == antes
    conexao = sqlite3.connect(caminho_banco)
    try:
        assert tabela_medicamentos_do_paciente_referencia_catalogo(conexao) is True
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        conexao.close()


@pytest.mark.integracao_local
def test_obter_contexto_do_perfil_le_campos_legados_ambiguos_ausencia_e_multiplos_perfis(
    tmp_path: Path,
) -> None:
    from fonte.configuracao.contratos_de_dominio import (
        EstadoDaLeituraDePerfil,
        EstadoDeInformacaoDeclarada,
    )
    from fonte.configuracao.protocolos_de_dominio import RepositorioDePerfis
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    caminho_banco = tmp_path / "contexto_perfis.sqlite3"
    inicializar_banco_de_dados(caminho_banco)
    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    assert isinstance(repositorio, RepositorioDePerfis)

    # Perfil legado com alergia padrao ("nenhuma alergia informada") e condicao informada
    leitura_carlos = repositorio.obter_contexto_do_perfil("perfil_sintetico_carlos")
    assert leitura_carlos.estado == EstadoDaLeituraDePerfil.ENCONTRADO
    assert leitura_carlos.perfil is not None
    assert leitura_carlos.perfil.nome_sintetico == "Carlos Sintetico"
    assert leitura_carlos.perfil.alergias.estado == EstadoDeInformacaoDeclarada.AUSENTE
    assert leitura_carlos.perfil.alergias.valor == ""
    assert leitura_carlos.perfil.alergias.valor_original == "nenhuma alergia informada"
    assert leitura_carlos.perfil.alergias.texto_padrao_legado is True
    assert leitura_carlos.perfil.condicoes.estado == EstadoDeInformacaoDeclarada.INFORMADO
    assert leitura_carlos.perfil.condicoes.valor == "hipertensao arterial sistemica"
    assert leitura_carlos.perfil.estado_dos_medicamentos == EstadoDeInformacaoDeclarada.INFORMADO
    assert [m.nome_do_medicamento for m in leitura_carlos.perfil.medicamentos] == ["losartana"]
    assert leitura_carlos.perfil.medicamentos[0].posologia_informada.estado == EstadoDeInformacaoDeclarada.INFORMADO
    assert leitura_carlos.perfil.medicamentos[0].posologia_informada.valor == "50 mg uma vez ao dia"
    assert leitura_carlos.perfil.proveniencia == "cadastro_sintetico_declarado"

    # Perfil criado com texto ambiguo preservado e multiplos medicamentos (um sem posologia)
    id_ambiguo = repositorio.criar_perfil(
        nome="Helena Sintetica",
        alergias="nega alergias conhecidas",
        condicoes="   ",
        medicamentos=[
            ("varfarina", "5 mg a noite"),
            ("omeprazol", ""),
        ],
    )
    leitura_helena = repositorio.obter_contexto_do_perfil(id_ambiguo)
    assert leitura_helena.estado == EstadoDaLeituraDePerfil.ENCONTRADO
    assert leitura_helena.perfil is not None
    assert leitura_helena.perfil.alergias.estado == EstadoDeInformacaoDeclarada.INFORMADO
    assert leitura_helena.perfil.alergias.valor == "nega alergias conhecidas"
    assert leitura_helena.perfil.alergias.valor_original == "nega alergias conhecidas"
    assert leitura_helena.perfil.alergias.texto_padrao_legado is False
    assert leitura_helena.perfil.condicoes.estado == EstadoDeInformacaoDeclarada.AUSENTE
    assert leitura_helena.perfil.condicoes.texto_padrao_legado is False
    assert [m.nome_do_medicamento for m in leitura_helena.perfil.medicamentos] == [
        "omeprazol",
        "varfarina",
    ]
    assert leitura_helena.perfil.medicamentos[0].posologia_informada.estado == EstadoDeInformacaoDeclarada.AUSENTE
    assert leitura_helena.perfil.medicamentos[1].posologia_informada.valor == "5 mg a noite"

    # Perfil sem medicamentos e sem alergias/condicoes
    id_vazio = repositorio.criar_perfil(
        nome="Marcos Sintetico",
        alergias="",
        condicoes="",
        medicamentos=[],
    )
    leitura_marcos = repositorio.obter_contexto_do_perfil(id_vazio)
    assert leitura_marcos.estado == EstadoDaLeituraDePerfil.ENCONTRADO
    assert leitura_marcos.perfil is not None
    assert leitura_marcos.perfil.alergias.estado == EstadoDeInformacaoDeclarada.AUSENTE
    assert leitura_marcos.perfil.condicoes.estado == EstadoDeInformacaoDeclarada.AUSENTE
    assert leitura_marcos.perfil.estado_dos_medicamentos == EstadoDeInformacaoDeclarada.AUSENTE
    assert leitura_marcos.perfil.medicamentos == []

    # Leitura nao altera dados persistidos no banco
    conexao = sqlite3.connect(caminho_banco)
    try:
        alergia_carlos = conexao.execute(
            "SELECT alergias_declaradas FROM perfis_de_pacientes WHERE identificador_do_perfil = ?;",
            ("perfil_sintetico_carlos",),
        ).fetchone()
        assert alergia_carlos == ("nenhuma alergia informada",)
    finally:
        conexao.close()


@pytest.mark.integracao_local
def test_obter_contexto_do_perfil_trata_inexistente_erro_sqlite_e_snapshot_consistente(
    tmp_path: Path,
) -> None:
    from fonte.configuracao.contratos_de_dominio import EstadoDaLeituraDePerfil
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    caminho_banco = tmp_path / "contexto_erros.sqlite3"
    inicializar_banco_de_dados(caminho_banco)
    repositorio = RepositorioDePerfisSqlite(caminho_banco)

    # Leitura valida seguida de perfil inexistente nao reutiliza contexto anterior
    valida = repositorio.obter_contexto_do_perfil("perfil_sintetico_ana")
    assert valida.estado == EstadoDaLeituraDePerfil.ENCONTRADO
    assert valida.perfil is not None

    inexistente = repositorio.obter_contexto_do_perfil("perfil_que_nao_existe")
    assert inexistente.estado == EstadoDaLeituraDePerfil.INEXISTENTE
    assert inexistente.perfil is None

    vazio = repositorio.obter_contexto_do_perfil("   ")
    assert vazio.estado == EstadoDaLeituraDePerfil.INEXISTENTE
    assert vazio.perfil is None

    # Banco ausente -> ERRO_DE_ACESSO
    repo_ausente = RepositorioDePerfisSqlite(tmp_path / "nao_existe.sqlite3")
    erro_ausente = repo_ausente.obter_contexto_do_perfil("perfil_sintetico_ana")
    assert erro_ausente.estado == EstadoDaLeituraDePerfil.ERRO_DE_ACESSO
    assert erro_ausente.perfil is None

    # Erro de esquema SQLite -> ERRO_DE_ACESSO
    caminho_corrompido = tmp_path / "corrompido.sqlite3"
    caminho_corrompido.write_bytes(b"nao e um banco sqlite valido")
    repo_corrompido = RepositorioDePerfisSqlite(caminho_corrompido)
    erro_corrompido = repo_corrompido.obter_contexto_do_perfil("perfil_sintetico_ana")
    assert erro_corrompido.estado == EstadoDaLeituraDePerfil.ERRO_DE_ACESSO
    assert erro_corrompido.perfil is None

    # Verifica que as leituras ocorrem na mesma transacao (snapshot consistente)
    comandos_executados: list[str] = []

    class _ConexaoMonitorada:
        def __init__(self, conexao_real: sqlite3.Connection) -> None:
            self._real = conexao_real

        @property
        def in_transaction(self) -> bool:
            return self._real.in_transaction

        def execute(self, sql: str, params: tuple[object, ...] = ()):
            comandos_executados.append(" ".join(sql.split()))
            return self._real.execute(sql, params)

        def close(self) -> None:
            self._real.close()

    abrir_original = repositorio._abrir_conexao
    repositorio._abrir_conexao = lambda *, isolation_level="": _ConexaoMonitorada(  # type: ignore[assignment]
        abrir_original(isolation_level=isolation_level)
    )
    snapshot = repositorio.obter_contexto_do_perfil("perfil_sintetico_ana")
    assert snapshot.estado == EstadoDaLeituraDePerfil.ENCONTRADO
    assert comandos_executados[0] == "BEGIN DEFERRED;"
    assert comandos_executados[-1] == "COMMIT;"
    assert any("FROM perfis_de_pacientes" in cmd for cmd in comandos_executados)
    assert any("FROM medicamentos_do_paciente" in cmd for cmd in comandos_executados)


@pytest.mark.integracao_local
def test_migracao_conciliacao_em_banco_legado_idempotencia_rollback_e_preservacao(
    tmp_path: Path,
) -> None:
    from scripts.inicializar_banco_de_dados import (
        migrar_banco_de_dados_para_conciliacao_medicamentos,
    )

    caminho_banco = tmp_path / "legado_conciliacao.sqlite3"
    _criar_banco_legado_para_teste(caminho_banco)
    antes = _snapshot_tabelas_legadas(caminho_banco)

    # Falha intermediaria faz rollback integral sem deixar tabelas parciais
    def falhar_apos_esquema(_conexao: sqlite3.Connection) -> None:
        raise RuntimeError("falha simulada na migracao de conciliacao")

    with pytest.raises(RuntimeError, match="falha simulada"):
        migrar_banco_de_dados_para_conciliacao_medicamentos(
            caminho_banco,
            _apos_esquema=falhar_apos_esquema,
        )
    assert _snapshot_tabelas_legadas(caminho_banco) == antes

    # Execucao normal migra e e idempotente na reexecucao
    assert migrar_banco_de_dados_para_conciliacao_medicamentos(caminho_banco) is True
    assert migrar_banco_de_dados_para_conciliacao_medicamentos(caminho_banco) is False
    assert _snapshot_tabelas_legadas(caminho_banco) == antes

    conexao = sqlite3.connect(caminho_banco)
    try:
        conexao.execute("PRAGMA foreign_keys = ON;")
        tabelas = {
            str(r[0])
            for r in conexao.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        assert {
            "snapshots_fonte_medicamentos",
            "registros_fonte_medicamentos",
            "ingredientes_registro_medicamento",
            "conciliacao_medicamentos_catalogo",
            "historico_decisoes_conciliacao",
        }.issubset(tabelas)
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        conexao.close()


@pytest.mark.integracao_local
def test_repositorio_conciliacao_persiste_entidades_historico_regras_e_concorrencia(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from fonte.configuracao.contratos_de_dominio import (
        RegistroDeFonteDeMedicamento,
        StatusDeIdentificacaoDeMedicamento,
    )
    from fonte.memoria.repositorio_conciliacao_medicamentos import (
        RepositorioDeConciliacaoDeMedicamentosSqlite,
        normalizar_termo_regulatorio,
    )

    caminho_banco = tmp_path / "conciliacao_repo.sqlite3"
    inicializar_banco_de_dados(caminho_banco)
    repo = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_banco)

    snapshot = repo.registrar_snapshot(
        fonte="anvisa_dados_abertos",
        url_origem="https://dados.anvisa.gov.br/dados/DADOS_ABERTOS_MEDICAMENTOS.csv",
        versao_ou_data="2026-12-11",
        sha256_arquivo="a" * 64,
        quantidade_registros=1,
        ativar=True,
    )
    assert snapshot.identificador is not None
    assert snapshot.ativo is True
    assert repo.obter_snapshot_ativo() == snapshot

    id_reg = repo.inserir_registro_fonte(
        RegistroDeFonteDeMedicamento(
            id_snapshot=snapshot.identificador,
            fonte="anvisa_dados_abertos",
            numero_registro_produto="105830681",
            nome_produto="VARFARINA SODICA",
            nome_produto_normalizado=normalizar_termo_regulatorio("VARFARINA SODICA"),
            tipo_produto="MEDICAMENTO",
            categoria_regulatoria="Generico",
            classe_terapeutica="ANTICOAGULANTES",
            situacao_registro="Ativo",
            ingredientes=["varfarina sodica"],
        )
    )

    # Proibe aprovacao automatica por LLM ou candidato textual sem revisor humano
    with pytest.raises(ValueError, match="Aprovacao automatica"):
        repo.registrar_vinculo_e_decisao(
            nome_do_medicamento="varfarina",
            status_novo=StatusDeIdentificacaoDeMedicamento.IDENTIFICADO,
            metodo="llm",
            decisao="aprovar",
            id_registro_fonte=id_reg,
            id_snapshot=snapshot.identificador,
            identificador_externo="105830681",
        )

    # Transicao auditavel: ambiguo -> identificado por revisao humana -> desatualizado
    repo.registrar_vinculo_e_decisao(
        nome_do_medicamento="varfarina",
        status_novo=StatusDeIdentificacaoDeMedicamento.AMBIGUO,
        metodo="candidato_textual",
        decisao="marcar_ambiguo",
        id_snapshot=snapshot.identificador,
        fonte="anvisa_dados_abertos",
        versao_ou_hash="a" * 64,
        data_referencia="2026-12-11",
        evidencia={"candidatos": ["105830681", "105830682"]},
    )
    vinculo = repo.registrar_vinculo_e_decisao(
        nome_do_medicamento="varfarina",
        status_novo=StatusDeIdentificacaoDeMedicamento.IDENTIFICADO,
        metodo="revisao_humana",
        decisao="aprovar",
        id_registro_fonte=id_reg,
        id_snapshot=snapshot.identificador,
        fonte="anvisa_dados_abertos",
        identificador_externo="105830681",
        versao_ou_hash="a" * 64,
        data_referencia="2026-12-11",
        situacao_regulatoria="Ativo",
        revisor_humano="farmaceutico_revisor_1",
        justificativa="Registro confirmado na base oficial.",
    )
    assert vinculo.status_identificacao == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO
    assert vinculo.identificador_externo == "105830681"
    historico = repo.listar_historico_decisoes("varfarina")
    assert [h.status_novo for h in historico] == [
        StatusDeIdentificacaoDeMedicamento.AMBIGUO,
        StatusDeIdentificacaoDeMedicamento.IDENTIFICADO,
    ]

    # Escrita concorrente em diferentes medicamentos preserva integridade referencial
    def gravar_pendente(nome_med: str) -> None:
        RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_banco).registrar_vinculo_e_decisao(
            nome_do_medicamento=nome_med,
            status_novo=StatusDeIdentificacaoDeMedicamento.PENDENTE,
            metodo="inicializacao",
            decisao="registrar_pendente",
            id_snapshot=snapshot.identificador,
            fonte="anvisa_dados_abertos",
        )

    nomes_concorrentes = ["ibuprofeno", "dipirona", "omeprazol", "losartana"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(gravar_pendente, nomes_concorrentes))

    vinculos = {v.nome_do_medicamento: v.status_identificacao for v in repo.listar_vinculos()}
    assert vinculos["varfarina"] == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO
    for nome_med in nomes_concorrentes:
        assert vinculos[nome_med] == StatusDeIdentificacaoDeMedicamento.PENDENTE

    # Tabela clinica `medicamentos` e `interacoes_registradas` permanecem intocadas
    conexao = sqlite3.connect(caminho_banco)
    try:
        assert conexao.execute("SELECT COUNT(*) FROM medicamentos;").fetchone()[0] == len(
            MEDICAMENTOS_DE_REFERENCIA
        )
        assert conexao.execute("SELECT COUNT(*) FROM interacoes_registradas;").fetchone()[0] == len(
            INTERACOES_DE_REFERENCIA
        )
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        conexao.close()


@pytest.mark.unitario
def test_defaults_de_conexao_preservam_visibilidade_transacional(tmp_path: Path) -> None:
    from contextlib import closing

    from fonte.memoria.repositorio_conciliacao_medicamentos import (
        RepositorioDeConciliacaoDeMedicamentosSqlite,
    )
    from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite

    banco = tmp_path / "defaults.sqlite3"
    with closing(sqlite3.connect(banco)) as inicial, inicial:
        inicial.execute("CREATE TABLE registros (valor TEXT)")

    with closing(sqlite3.connect(banco)) as observadora:
        with closing(RepositorioDePerfisSqlite(banco)._abrir_conexao()) as conexao:
            conexao.execute("INSERT INTO registros VALUES ('perfil')")
            assert observadora.execute("SELECT valor FROM registros").fetchall() == []
            conexao.commit()
            assert observadora.execute("SELECT valor FROM registros").fetchall() == [("perfil",)]

        with closing(RepositorioDeConciliacaoDeMedicamentosSqlite(banco)._abrir_conexao()) as conexao:
            conexao.execute("INSERT INTO registros VALUES ('conciliacao')")
            assert observadora.execute("SELECT valor FROM registros ORDER BY valor").fetchall() == [
                ("conciliacao",), ("perfil",)
            ]
            conexao.commit()
            assert observadora.execute("SELECT COUNT(*) FROM registros").fetchone() == (2,)
