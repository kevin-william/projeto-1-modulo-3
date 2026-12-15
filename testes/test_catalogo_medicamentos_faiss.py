"""Testes de extracao e sincronizacao do catalogo de medicamentos a partir do FAISS."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
import pytest

from fonte.adaptadores.vetorizador_compativel import DIMENSAO_DO_VETOR
from fonte.cache.manifesto_indice_faiss import (
    gerar_e_salvar_manifesto_faiss,
    resolver_caminho_do_manifesto,
)
from fonte.configuracao.configuracao_do_sistema import ConfiguracaoDoSistema
from fonte.ferramentas.ferramenta_busca_vetorial import resolver_arquivos_do_indice
from fonte.memoria.catalogo_medicamentos_faiss import (
    ErroDeSincronizacaoDeCatalogo,
    consultar_estado_sincronizacao_catalogo,
    extrair_nomes_de_medicamentos_dos_metadados,
    sincronizar_catalogo_com_tolerancia_a_falha,
    sincronizar_catalogo_de_medicamentos_do_indice,
)
from fonte.memoria.repositorio_de_perfis import RepositorioDePerfisSqlite
from fonte.preparacao.recursos_locais import preparar_recursos_locais
from scripts.inicializar_banco_de_dados import (
    MEDICAMENTOS_DE_REFERENCIA,
    inicializar_banco_de_dados,
)


def _criar_fixture_indice_faiss(
    diretorio: Path,
    modo: Literal["amostra", "integral"],
    conteudo_json: object,
    *,
    gerar_manifesto: bool = True,
) -> tuple[Path, Path]:
    diretorio.mkdir(parents=True, exist_ok=True)
    caminho_faiss, caminho_json = resolver_arquivos_do_indice(diretorio, modo)

    trechos = conteudo_json["chunks"] if isinstance(conteudo_json, dict) else conteudo_json
    quantidade = max(1, len(trechos)) if isinstance(trechos, list) else 1
    indice = faiss.IndexFlatIP(DIMENSAO_DO_VETOR)
    vetores = np.zeros((quantidade, DIMENSAO_DO_VETOR), dtype=np.float32)
    vetores[:, 0] = 1.0
    indice.add(vetores)
    faiss.write_index(indice, str(caminho_faiss))

    caminho_json.write_text(
        json.dumps(conteudo_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if gerar_manifesto:
        gerar_e_salvar_manifesto_faiss(
            diretorio,
            modo,
            caminho_faiss=caminho_faiss,
            caminho_metadados=caminho_json,
            quantidade_de_vetores=quantidade,
        )
    return caminho_faiss, caminho_json


@pytest.mark.unitario
@pytest.mark.parametrize("formato_wrapper", ["dict_chunks", "lista_raiz"])
def test_extracao_suporta_dois_formatos_preserva_acentos_e_deduplica_exatamente(
    tmp_path: Path,
    formato_wrapper: str,
) -> None:
    itens = [
        {"posicao_faiss": 0, "medicamento_normalizado": "  ácido acetilsalicílico  "},
        {"posicao_faiss": 1, "medicamento_normalizado": "ácido acetilsalicílico"},
        {"posicao_faiss": 2, "medicamento_normalizado": "amoxicilina + clavulanato de potássio"},
        {"posicao_faiss": 3, "medicamento_normalizado": "Tylenol"},
        {"posicao_faiss": 4, "medicamento_normalizado": "paracetamol"},
        {"posicao_faiss": 5, "medicamento_normalizado": ""},
        {"posicao_faiss": 6, "medicamento_normalizado": "   "},
        {"posicao_faiss": 7, "medicamento_normalizado": None},
        {"posicao_faiss": 8, "medicamento_normalizado": 12345},
        {"posicao_faiss": 9, "outro_campo": "sem nome"},
        "entrada_invalida_nao_dict",
    ]
    payload = {"chunks": itens} if formato_wrapper == "dict_chunks" else itens
    caminho_json = tmp_path / f"fixture_{formato_wrapper}.json"
    caminho_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    extracao = extrair_nomes_de_medicamentos_dos_metadados(caminho_json)

    assert extracao.nomes == (
        "Tylenol",
        "amoxicilina + clavulanato de potássio",
        "paracetamol",
        "ácido acetilsalicílico",
    )
    assert extracao.total_de_trechos == len(itens)
    assert extracao.entradas_ignoradas == 6


@pytest.mark.unitario
@pytest.mark.parametrize(
    "payload",
    [
        "{json invalido",
        {"sem_chunks": []},
        {"chunks": []},
        [],
        {"chunks": [{"texto": "sem campo medicamento"}]},
        {"chunks": [{"medicamento_normalizado": "   "}, {"medicamento_normalizado": None}]},
    ],
)
def test_extracao_rejeita_estrutura_ou_campo_ausente_com_erro_acionavel(
    tmp_path: Path,
    payload: object,
) -> None:
    caminho_json = tmp_path / "invalido.json"
    if isinstance(payload, str):
        caminho_json.write_text(payload, encoding="utf-8")
    else:
        caminho_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ErroDeSincronizacaoDeCatalogo):
        extrair_nomes_de_medicamentos_dos_metadados(caminho_json)


@pytest.mark.integracao_local
def test_sincronizacao_reutiliza_sem_reparsear_reage_a_troca_e_preserva_nomes_em_uso(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "catalogo_sync.sqlite3"
    dir_amostra = tmp_path / "indice_amostra"
    dir_integral = tmp_path / "indice_integral"

    _criar_fixture_indice_faiss(
        dir_amostra,
        "amostra",
        {
            "chunks": [
                {"posicao_faiss": 0, "medicamento_normalizado": "etoricoxibe"},
                {"posicao_faiss": 1, "medicamento_normalizado": "noctal"},
                {"posicao_faiss": 2, "medicamento_normalizado": "solu medrol"},
            ]
        },
    )

    cfg_amostra = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_amostra,
    )

    chamadas_extracao = 0

    def extrator_espiao(caminho: Path):
        nonlocal chamadas_extracao
        chamadas_extracao += 1
        return extrair_nomes_de_medicamentos_dos_metadados(caminho)

    # 1. Primeira sincronizacao
    r1 = sincronizar_catalogo_de_medicamentos_do_indice(
        cfg_amostra,
        _extrator=extrator_espiao,
    )
    assert r1.status == "sincronizado"
    assert r1.quantidade_nomes_indice == 3
    assert chamadas_extracao == 1

    # 2. Repeticao com mesmo indice deve reutilizar sem reprocessar JSON
    r2 = sincronizar_catalogo_de_medicamentos_do_indice(
        cfg_amostra,
        _extrator=extrator_espiao,
    )
    assert r2.status == "reutilizado"
    assert chamadas_extracao == 1

    # Verificar proveniencia e que tabela clinica `medicamentos` nao ganhou linhas ficticias
    conexao = sqlite3.connect(caminho_banco)
    try:
        origens = dict(
            conexao.execute(
                """
                SELECT nome_do_medicamento, origem_do_catalogo
                FROM catalogo_de_medicamentos_para_perfis
                WHERE nome_do_medicamento IN ('varfarina', 'etoricoxibe', 'noctal');
                """
            ).fetchall()
        )
        total_clinicos = conexao.execute("SELECT COUNT(*) FROM medicamentos;").fetchone()[0]
    finally:
        conexao.close()

    assert origens == {
        "varfarina": "legado_sqlite",
        "etoricoxibe": "legado_e_faiss_amostra",
        "noctal": "faiss_amostra",
    }
    assert total_clinicos == len(MEDICAMENTOS_DE_REFERENCIA)

    # Vincular 'noctal' a um perfil antes de trocar o indice (onde 'noctal' sera removido)
    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    repositorio.criar_perfil(
        nome="Perfil Com Noctal",
        alergias="",
        condicoes="",
        medicamentos=[("noctal", "1 comprimido")],
    )

    # 3. Troca para modo integral com conjunto diferente (sem 'noctal' e sem 'solu medrol')
    _criar_fixture_indice_faiss(
        dir_integral,
        "integral",
        {
            "chunks": [
                {"posicao_faiss": 0, "medicamento_normalizado": "xultophy"},
                {"posicao_faiss": 1, "medicamento_normalizado": "ácido fólico"},
            ]
        },
    )
    cfg_integral = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="integral",
        caminho_do_indice_vetorial_amostra=dir_amostra,
        caminho_do_indice_vetorial_integral=dir_integral,
    )
    r3 = sincronizar_catalogo_de_medicamentos_do_indice(
        cfg_integral,
        _extrator=extrator_espiao,
    )
    assert r3.status == "sincronizado"
    assert chamadas_extracao == 2

    catalogo_pos_troca = set(repositorio.listar_medicamentos())
    assert "xultophy" in catalogo_pos_troca
    assert "ácido fólico" in catalogo_pos_troca
    assert "noctal" in catalogo_pos_troca  # preservado por estar vinculado a perfil
    assert "solu medrol" not in catalogo_pos_troca  # removido pois nao estava em uso nem no legado
    assert "varfarina" in catalogo_pos_troca  # legado preservado

    conexao = sqlite3.connect(caminho_banco)
    try:
        origem_noctal = conexao.execute(
            "SELECT origem_do_catalogo FROM catalogo_de_medicamentos_para_perfis WHERE nome_do_medicamento = 'noctal';"
        ).fetchone()[0]
        assert origem_noctal == "perfil_preservado"
        assert conexao.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        conexao.close()


@pytest.mark.integracao_local
def test_sincronizacao_faz_rollback_em_falha_no_meio_e_recupera_depois(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "rollback_sync.sqlite3"
    dir_v1 = tmp_path / "v1"
    dir_v2 = tmp_path / "v2"

    _criar_fixture_indice_faiss(
        dir_v1,
        "amostra",
        {"chunks": [{"posicao_faiss": 0, "medicamento_normalizado": "med_v1"}]},
    )
    _criar_fixture_indice_faiss(
        dir_v2,
        "amostra",
        {"chunks": [{"posicao_faiss": 0, "medicamento_normalizado": "med_v2"}]},
    )

    cfg_v1 = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_v1,
    )
    sincronizar_catalogo_de_medicamentos_do_indice(cfg_v1)
    estado_v1 = consultar_estado_sincronizacao_catalogo(caminho_banco)
    assert estado_v1 is not None

    cfg_v2 = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_v2,
    )

    def falhar_antes_de_confirmar(_conexao: sqlite3.Connection) -> None:
        raise RuntimeError("falha simulada na sincronizacao")

    with pytest.raises(RuntimeError, match="falha simulada"):
        sincronizar_catalogo_de_medicamentos_do_indice(
            cfg_v2,
            _antes_de_confirmar=falhar_antes_de_confirmar,
        )

    # Versao v1 deve permanecer integra
    repositorio = RepositorioDePerfisSqlite(caminho_banco)
    nomes_pos_falha = set(repositorio.listar_medicamentos())
    assert "med_v1" in nomes_pos_falha
    assert "med_v2" not in nomes_pos_falha
    estado_pos_falha = consultar_estado_sincronizacao_catalogo(caminho_banco)
    assert estado_pos_falha == estado_v1

    # Recuperacao posterior funciona
    r_recuperacao = sincronizar_catalogo_de_medicamentos_do_indice(cfg_v2)
    assert r_recuperacao.status == "sincronizado"
    nomes_recuperados = set(repositorio.listar_medicamentos())
    assert "med_v2" in nomes_recuperados
    assert "med_v1" not in nomes_recuperados


@pytest.mark.integracao_local
def test_manifesto_ausente_ou_invalido_nao_reescreve_manifesto_e_preserva_catalogo(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "tolerancia.sqlite3"
    inicializar_banco_de_dados(caminho_banco)

    # 1. Sem sincronizacao previa e manifesto ausente -> falha com catalogo legado preservado
    dir_sem_manifesto = tmp_path / "sem_manifesto"
    _criar_fixture_indice_faiss(
        dir_sem_manifesto,
        "amostra",
        {"chunks": [{"posicao_faiss": 0, "medicamento_normalizado": "med_sem_manifesto"}]},
        gerar_manifesto=False,
    )
    cfg_sem_manifesto = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_sem_manifesto,
    )
    res_legado = sincronizar_catalogo_com_tolerancia_a_falha(cfg_sem_manifesto)
    assert res_legado.status == "falha_com_catalogo_legado"
    assert res_legado.erro is not None
    assert not resolver_caminho_do_manifesto(dir_sem_manifesto, "amostra").exists()
    assert len(RepositorioDePerfisSqlite(caminho_banco).listar_medicamentos()) == len(
        MEDICAMENTOS_DE_REFERENCIA
    )

    # 2. Sincroniza uma versao valida
    dir_valido = tmp_path / "valido"
    _, caminho_json_valido = _criar_fixture_indice_faiss(
        dir_valido,
        "amostra",
        {"chunks": [{"posicao_faiss": 0, "medicamento_normalizado": "med_sincronizado"}]},
        gerar_manifesto=True,
    )
    cfg_valido = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_valido,
    )
    res_ok = sincronizar_catalogo_com_tolerancia_a_falha(cfg_valido)
    assert res_ok.status == "sincronizado"

    # 3. Corrompe metadados (hash divergente) -> falha preserva ultima versao sincronizada
    caminho_json_valido.write_text(
        json.dumps({"chunks": [{"posicao_faiss": 0, "medicamento_normalizado": "adulterado"}]}),
        encoding="utf-8",
    )
    res_anterior = sincronizar_catalogo_com_tolerancia_a_falha(cfg_valido)
    assert res_anterior.status == "falha_com_catalogo_anterior"
    assert res_anterior.erro is not None
    nomes_preservados = set(RepositorioDePerfisSqlite(caminho_banco).listar_medicamentos())
    assert "med_sincronizado" in nomes_preservados
    assert "adulterado" not in nomes_preservados


@pytest.mark.integracao_local
def test_preparar_recursos_locais_sincroniza_catalogo_do_banco_configurado(
    tmp_path: Path,
) -> None:
    caminho_banco = tmp_path / "prep_catalogo.sqlite3"
    dir_amostra = tmp_path / "amostra_prep"
    _criar_fixture_indice_faiss(
        dir_amostra,
        "amostra",
        {
            "chunks": [
                {
                    "posicao_faiss": 0,
                    "texto": "Texto de bula para preparo.",
                    "nome_arquivo": "bula_teste.txt",
                    "medicamento_normalizado": "medicamento_via_prep",
                }
            ]
        },
        gerar_manifesto=True,
    )
    cfg = ConfiguracaoDoSistema(
        caminho_do_banco_de_dados_sqlite=caminho_banco,
        modo_do_indice_vetorial="amostra",
        caminho_do_indice_vetorial_amostra=dir_amostra,
        modo_de_verificacao_factual="simulado",
        diretorio_de_cache_de_modelos=tmp_path / "cache",
    )

    resultado = preparar_recursos_locais(cfg)
    assert resultado.status_sincronizacao_catalogo == "sincronizado"
    assert resultado.total_de_medicamentos_no_catalogo == len(MEDICAMENTOS_DE_REFERENCIA) + 1
    assert "medicamento_via_prep" in RepositorioDePerfisSqlite(caminho_banco).listar_medicamentos()


def _escrever_csv_anvisa_fixture(caminho: Path, linhas: list[dict[str, str]]) -> Path:
    colunas = [
        "TIPO_PRODUTO",
        "NOME_PRODUTO",
        "DATA_FINALIZACAO_PROCESSO",
        "CATEGORIA_REGULATORIA",
        "NUMERO_REGISTRO_PRODUTO",
        "DATA_VENCIMENTO_REGISTRO",
        "NUMERO_PROCESSO",
        "CLASSE_TERAPEUTICA",
        "EMPRESA_DETENTORA_REGISTRO",
        "SITUACAO_REGISTRO",
        "PRINCIPIO_ATIVO",
        "APRESENTACAO",
    ]
    partes = [";".join(colunas)]
    for item in linhas:
        partes.append(";".join(f'"{item.get(col, "")}"' for col in colunas))
    caminho.write_text("\n".join(partes) + "\n", encoding="latin-1")
    return caminho


def test_snapshot_rejeita_registros_conflitantes_sem_ativar(tmp_path: Path) -> None:
    from fonte.memoria.conciliador_medicamentos_snapshot import (
        ErroDeSnapshotDeMedicamentos, importar_snapshot_anvisa_csv,
    )
    from fonte.memoria.repositorio_conciliacao_medicamentos import RepositorioDeConciliacaoDeMedicamentosSqlite

    banco = tmp_path / "banco.sqlite3"
    inicializar_banco_de_dados(banco)
    base = {"TIPO_PRODUTO": "MEDICAMENTO", "NOME_PRODUTO": "PRODUTO",
            "NUMERO_REGISTRO_PRODUTO": "123456789", "SITUACAO_REGISTRO": "Ativo",
            "PRINCIPIO_ATIVO": "ingrediente a"}
    arquivo = _escrever_csv_anvisa_fixture(tmp_path / "conflito.csv", [base, {**base, "PRINCIPIO_ATIVO": "ingrediente b"}])
    with pytest.raises(ErroDeSnapshotDeMedicamentos, match="conflitantes"):
        importar_snapshot_anvisa_csv(banco, arquivo)
    assert RepositorioDeConciliacaoDeMedicamentosSqlite(banco).obter_snapshot_ativo() is None


def test_validade_registro_trata_data_expirada_e_invalida() -> None:
    from fonte.memoria.repositorio_conciliacao_medicamentos import registro_ativo

    assert registro_ativo("Ativo", "31/12/2999")
    assert not registro_ativo("Ativo", "01/01/2000")
    assert not registro_ativo("Ativo", "data invalida")
    assert not registro_ativo("Inativo", "31/12/2999")


@pytest.mark.integracao_local
def test_conciliacao_snapshot_cobre_regras_ambiguidade_combinacao_revisao_revogacao_e_versoes(
    tmp_path: Path,
) -> None:
    from fonte.configuracao.contratos_de_dominio import StatusDeIdentificacaoDeMedicamento
    from fonte.memoria.conciliador_medicamentos_snapshot import (
        ErroDeSnapshotDeMedicamentos,
        aprovar_conciliacao_por_revisao_humana,
        calcular_sha256_arquivo,
        conciliar_catalogo_com_snapshot_ativo,
        importar_snapshot_anvisa_csv,
        revogar_conciliacao,
    )
    from fonte.memoria.repositorio_conciliacao_medicamentos import (
        RepositorioDeConciliacaoDeMedicamentosSqlite,
    )

    caminho_banco = tmp_path / "conciliacao_snapshot.sqlite3"
    inicializar_banco_de_dados(caminho_banco)

    # Adiciona nomes extras sinteticos no catalogo (simulando marcas, combinacoes e ausentes)
    conexao = sqlite3.connect(caminho_banco)
    try:
        for nome_extra in ("marca_multipla", "combinacao_ab", "produto_ausente", "registro_expirado"):
            conexao.execute(
                """
                INSERT OR IGNORE INTO catalogo_de_medicamentos_para_perfis (
                    nome_do_medicamento, origem_do_catalogo
                ) VALUES (?, 'indice_faiss_amostra');
                """,
                (nome_extra,),
            )
        conexao.commit()
    finally:
        conexao.close()

    csv_v1 = _escrever_csv_anvisa_fixture(
        tmp_path / "anvisa_v1.csv",
        [
            # Unico por nome (sem ID verificado -> PENDENTE, nao IDENTIFICADO)
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "VARFARINA",
                "NUMERO_REGISTRO_PRODUTO": "100000001",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "varfarina sodica",
            },
            # Homonimo / multiplos registros -> AMBIGUO
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "PARACETAMOL",
                "NUMERO_REGISTRO_PRODUTO": "100000002",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "paracetamol",
            },
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "PARACETAMOL",
                "NUMERO_REGISTRO_PRODUTO": "100000003",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "paracetamol",
            },
            # Marca com multiplas apresentacoes -> AMBIGUO mesmo com ID
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "MARCA_MULTIPLA",
                "NUMERO_REGISTRO_PRODUTO": "100000004",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "dipirona monoidratada",
                "APRESENTACAO": "500 mg comprimido",
            },
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "MARCA_MULTIPLA",
                "NUMERO_REGISTRO_PRODUTO": "100000004",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "dipirona monoidratada",
                "APRESENTACAO": "1 g gotas",
            },
            # Combinacao multi-ingrediente (identificavel apenas com ID verificavel unico)
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "COMBINACAO_AB",
                "NUMERO_REGISTRO_PRODUTO": "100000005",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "losartana potassica, hidroclorotiazida",
            },
            # Registro inativo/expirado -> DESATUALIZADO
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "REGISTRO_EXPIRADO",
                "NUMERO_REGISTRO_PRODUTO": "100000006",
                "SITUACAO_REGISTRO": "Inativo",
                "PRINCIPIO_ATIVO": "omeprazol",
            },
            # Linha incompleta (sem numero de registro) -> ignorada
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "INCOMPLETO",
                "NUMERO_REGISTRO_PRODUTO": "",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "",
            },
            # Fora do recorte (nao e medicamento) -> ignorada
            {
                "TIPO_PRODUTO": "COSMETICO",
                "NOME_PRODUTO": "CREME",
                "NUMERO_REGISTRO_PRODUTO": "999999999",
                "SITUACAO_REGISTRO": "Ativo",
                "PRINCIPIO_ATIVO": "",
            },
        ],
    )

    # Rejeita hash divergente
    with pytest.raises(ErroDeSnapshotDeMedicamentos, match="SHA-256"):
        importar_snapshot_anvisa_csv(caminho_banco, csv_v1, sha256_esperado="0" * 64)

    imp_v1 = importar_snapshot_anvisa_csv(
        caminho_banco,
        csv_v1,
        versao_ou_data="2026-12-11",
        sha256_esperado=calcular_sha256_arquivo(csv_v1),
    )
    assert imp_v1.registros_importados == 7
    assert imp_v1.linhas_ignoradas_incompletas == 1
    assert imp_v1.linhas_fora_do_recorte == 1

    res_v1 = conciliar_catalogo_com_snapshot_ativo(
        caminho_banco,
        identificadores_verificados={
            "combinacao_ab": "100000005",
            "marca_multipla": "100000004",
            "registro_expirado": "100000006",
        },
    )
    assert res_v1.total_processado >= 14

    repo = RepositorioDeConciliacaoDeMedicamentosSqlite(caminho_banco)
    # Nome exato sozinho -> PENDENTE (nunca IDENTIFICADO!)
    v_varfarina = repo.obter_vinculo("varfarina")
    assert v_varfarina is not None
    assert v_varfarina.status_identificacao == StatusDeIdentificacaoDeMedicamento.PENDENTE
    # Homonimo -> AMBIGUO preservando alternativas na evidencia
    v_paracetamol = repo.obter_vinculo("paracetamol")
    assert v_paracetamol is not None
    assert v_paracetamol.status_identificacao == StatusDeIdentificacaoDeMedicamento.AMBIGUO
    assert len(json.loads(v_paracetamol.evidencia_json)["candidatos"]) == 2
    # Marca com multiplas apresentacoes -> AMBIGUO
    v_marca = repo.obter_vinculo("marca_multipla")
    assert v_marca is not None
    assert v_marca.status_identificacao == StatusDeIdentificacaoDeMedicamento.AMBIGUO
    # Combinacao com ID unico e ativo -> IDENTIFICADO
    v_comb = repo.obter_vinculo("combinacao_ab")
    assert v_comb is not None
    assert v_comb.status_identificacao == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO
    assert v_comb.identificador_externo == "100000005"
    # Um registro pode vencer sem que um novo snapshot seja importado.
    conexao = sqlite3.connect(caminho_banco)
    try:
        conexao.execute("UPDATE registros_fonte_medicamentos SET data_vencimento_registro = '01/01/2000' WHERE identificador = ?", (v_comb.id_registro_fonte,))
        conexao.commit()
        assert RepositorioDePerfisSqlite(caminho_banco).obter_estados_de_identificacao_do_catalogo()["combinacao_ab"]["status"] == "desatualizado"
        conexao.execute("UPDATE registros_fonte_medicamentos SET data_vencimento_registro = '' WHERE identificador = ?", (v_comb.id_registro_fonte,))
        conexao.commit()
    finally:
        conexao.close()
    # Registro inativo -> DESATUALIZADO
    v_exp = repo.obter_vinculo("registro_expirado")
    assert v_exp is not None
    assert v_exp.status_identificacao == StatusDeIdentificacaoDeMedicamento.DESATUALIZADO
    # Produto ausente -> SEM_CORRESPONDENCIA
    v_aus = repo.obter_vinculo("produto_ausente")
    assert v_aus is not None
    assert v_aus.status_identificacao == StatusDeIdentificacaoDeMedicamento.SEM_CORRESPONDENCIA

    # Revisao humana aprova candidato de varfarina e depois revoga preservando historico
    id_reg_varfarina = json.loads(v_varfarina.evidencia_json)["candidatos"][0]["id_registro_fonte"]
    aprovado = aprovar_conciliacao_por_revisao_humana(
        caminho_banco,
        nome_do_medicamento="varfarina",
        id_registro_fonte=id_reg_varfarina,
        revisor_humano="crf_revisor_01",
        justificativa="Conferencia documental realizada.",
    )
    assert aprovado.status_identificacao == StatusDeIdentificacaoDeMedicamento.IDENTIFICADO
    revogado = revogar_conciliacao(
        caminho_banco,
        nome_do_medicamento="varfarina",
        revisor_humano="crf_revisor_01",
        justificativa="Revisao pendente de apresentacao.",
    )
    assert revogado.status_identificacao == StatusDeIdentificacaoDeMedicamento.PENDENTE
    hist_varf = repo.listar_historico_decisoes("varfarina")
    assert [h.status_novo for h in hist_varf] == [
        StatusDeIdentificacaoDeMedicamento.PENDENTE,
        StatusDeIdentificacaoDeMedicamento.IDENTIFICADO,
        StatusDeIdentificacaoDeMedicamento.PENDENTE,
    ]
    conciliar_catalogo_com_snapshot_ativo(caminho_banco)
    assert repo.obter_vinculo("varfarina").metodo == "revogacao"

    # Falha intermediaria na importacao de v2 faz rollback e preserva snapshot v1 ativo
    csv_v2 = _escrever_csv_anvisa_fixture(
        tmp_path / "anvisa_v2.csv",
        [
            {
                "TIPO_PRODUTO": "MEDICAMENTO",
                "NOME_PRODUTO": "COMBINACAO_AB",
                "NUMERO_REGISTRO_PRODUTO": "100000005",
                "SITUACAO_REGISTRO": "Inativo",
                "PRINCIPIO_ATIVO": "losartana potassica, hidroclorotiazida",
            },
        ],
    )
    with pytest.raises(RuntimeError, match="falha simulada v2"):
        importar_snapshot_anvisa_csv(
            caminho_banco,
            csv_v2,
            versao_ou_data="2026-12-14",
            _apos_registros=lambda _c: (_ for _ in ()).throw(RuntimeError("falha simulada v2")),
        )
    assert repo.obter_snapshot_ativo() == imp_v1.snapshot

    # Importacao limpa de v2 onde combinacao_ab passou para Inativo -> reavaliacao marca DESATUALIZADO
    importar_snapshot_anvisa_csv(caminho_banco, csv_v2, versao_ou_data="2026-12-14")
    # A invalidacao e atomica com a ativacao, antes de qualquer conciliacao.
    assert repo.obter_vinculo("combinacao_ab").status_identificacao == StatusDeIdentificacaoDeMedicamento.DESATUALIZADO
    conciliar_catalogo_com_snapshot_ativo(caminho_banco)
    v_comb_v2 = repo.obter_vinculo("combinacao_ab")
    assert v_comb_v2 is not None
    assert v_comb_v2.status_identificacao == StatusDeIdentificacaoDeMedicamento.DESATUALIZADO

    # Tabela clinica `medicamentos` permanece inalterada
    conexao = sqlite3.connect(caminho_banco)
    try:
        assert conexao.execute("SELECT COUNT(*) FROM medicamentos;").fetchone()[0] == len(
            MEDICAMENTOS_DE_REFERENCIA
        )
    finally:
        conexao.close()
