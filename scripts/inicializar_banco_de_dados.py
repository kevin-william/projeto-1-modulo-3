"""Inicializa e popula de forma idempotente o banco relacional SQLite do projeto."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

RAIZ_DO_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_DO_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_DO_PROJETO))

from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema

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


def abrir_conexao_sqlite(caminho_do_banco: Path) -> sqlite3.Connection:
    """Abre conexao SQLite garantindo criacao do diretorio pai e integridade referencial."""
    caminho_do_banco.parent.mkdir(parents=True, exist_ok=True)
    conexao = sqlite3.connect(caminho_do_banco)
    conexao.execute("PRAGMA foreign_keys = ON;")
    return conexao


def criar_esquema_do_banco(conexao: sqlite3.Connection) -> None:
    """Cria as cinco tabelas principais do sistema com chaves e restricoes de unicidade."""
    conexao.executescript(
        """
        CREATE TABLE IF NOT EXISTS medicamentos (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            nome_padronizado TEXT NOT NULL UNIQUE,
            principio_ativo TEXT NOT NULL,
            classe_terapeutica TEXT NOT NULL,
            via_de_administracao TEXT NOT NULL,
            referencia_da_bula TEXT NOT NULL
        );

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

        CREATE TABLE IF NOT EXISTS perfis_de_pacientes (
            identificador_do_perfil TEXT PRIMARY KEY,
            nome_sintetico TEXT NOT NULL,
            alergias_declaradas TEXT NOT NULL DEFAULT '',
            condicoes_declaradas TEXT NOT NULL DEFAULT '',
            observacoes TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS medicamentos_do_paciente (
            identificador INTEGER PRIMARY KEY AUTOINCREMENT,
            identificador_do_perfil TEXT NOT NULL,
            nome_padronizado_do_medicamento TEXT NOT NULL,
            posologia_informada TEXT NOT NULL DEFAULT '',
            UNIQUE (identificador_do_perfil, nome_padronizado_do_medicamento),
            FOREIGN KEY (identificador_do_perfil) REFERENCES perfis_de_pacientes (identificador_do_perfil),
            FOREIGN KEY (nome_padronizado_do_medicamento) REFERENCES medicamentos (nome_padronizado)
        );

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
        """
    )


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


def inicializar_banco_de_dados(caminho_do_banco: Path | None = None) -> Path:
    """Cria esquema e popula dados iniciais de referencia de forma idempotente."""
    caminho_alvo = caminho_do_banco
    if caminho_alvo is None:
        configuracao = carregar_configuracao_do_sistema()
        caminho_alvo = configuracao.caminho_do_banco_de_dados_sqlite

    conexao = abrir_conexao_sqlite(caminho_alvo)
    try:
        with conexao:
            criar_esquema_do_banco(conexao)
            popular_medicamentos_de_referencia(conexao)
            popular_interacoes_de_referencia(conexao)
            popular_perfis_sinteticos(conexao)
    finally:
        conexao.close()
    return caminho_alvo


def main() -> None:
    """Ponto de entrada de linha de comando para inicializar o banco SQLite."""
    caminho_criado = inicializar_banco_de_dados()
    print(f"Banco SQLite inicializado com sucesso em: {caminho_criado}")


if __name__ == "__main__":
    main()
