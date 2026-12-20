"""Testes de Text-to-Query seguro, busca FAISS (amostra e integral) e transformacao de consulta."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

from fonte.adaptadores import AdaptadorModeloSimulado, VetorizadorCompativelComBulas
from fonte.configuracao import EstadoDaConsulta, OrigemDaEvidencia, ResultadoDeConsultaDeFonte
from fonte.configuracao.configuracao_do_sistema import carregar_configuracao_do_sistema
from fonte.configuracao.protocolos_de_dominio import BuscadorVetorialDeBulas, ConsultorSqlSeguro
from fonte.ferramentas import (
    BuscadorVetorialFaiss,
    ConsultorSqlSeguroEmSqlite,
    ErroDeConsultaSqlNaoAutorizada,
    ErroDeIndiceVetorial,
    buscar_com_transformacao_de_consulta,
    construir_ferramenta_busca_vetorial,
    construir_ferramenta_consulta_sql,
    transformar_consulta_clinica,
)
from fonte.ferramentas.ferramenta_consulta_sql import traduzir_pergunta_para_sql_seguro
from scripts.gerar_amostra_portatil_faiss import gerar_indice_amostra_portatil
from scripts.inicializar_banco_de_dados import inicializar_banco_de_dados
from testes.dubles.dubles_de_dominio import (
    DubleDeBuscadorVetorialDeBulas,
    DubleDeConsultorSqlSeguro,
)


@pytest.mark.integracao_local
def test_consultor_sql_executa_select_autorizado_em_tabelas_permitidas(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "banco_sql.sqlite3")
    consultor = ConsultorSqlSeguroEmSqlite(
        caminho_do_banco=banco,
        modelo_de_linguagem=AdaptadorModeloSimulado(),
    )
    assert isinstance(consultor, ConsultorSqlSeguro)

    resultado = consultor.consultar_dados_estruturados(
        "Qual a interacao entre varfarina e ibuprofeno?"
    )
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.CATALOGO_SQLITE
    assert "sangramento" in resultado.evidencias[0].trecho_ou_dado.lower()


@pytest.mark.integracao_local
def test_consultor_gera_sql_parametrizado_a_partir_de_filtros_do_modelo(tmp_path: Path) -> None:
    resposta = json.dumps({
        "tabela": "interacoes_registradas",
        "medicamento": "etoricoxibe",
        "nivel_de_gravidade": "moderada",
    })
    pergunta = "Quais interacoes moderadas aparecem no catalogo?"
    modelo = AdaptadorModeloSimulado(respostas_roteirizadas=[resposta])

    consulta, parametros = traduzir_pergunta_para_sql_seguro(pergunta, modelo)

    assert consulta.count("?") == 3
    assert "etoricoxibe" not in consulta and "moderada" not in consulta
    assert parametros == ("etoricoxibe", "etoricoxibe", "moderada")

    banco = inicializar_banco_de_dados(tmp_path / "banco_filtros.sqlite3")
    consultor = ConsultorSqlSeguroEmSqlite(banco, modelo_de_linguagem=modelo)
    resultado = consultor.consultar_dados_estruturados(pergunta)
    linhas = [json.loads(evidencia.trecho_ou_dado) for evidencia in resultado.evidencias]
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert linhas
    assert all(linha["nivel_de_gravidade"] == "moderada" for linha in linhas)
    assert all("etoricoxibe" in linha["chave_canonica_do_par"] for linha in linhas)


@pytest.mark.unitario
def test_tradutor_ignora_sql_textual_em_resposta_do_modelo() -> None:
    sql_textual = "SELECT nome_padronizado FROM medicamentos"
    modelo = AdaptadorModeloSimulado(respostas_roteirizadas=[sql_textual])

    consulta, parametros = traduzir_pergunta_para_sql_seguro("Liste o catalogo", modelo)

    assert modelo.posicao_na_roteirizacao == 1
    assert consulta != sql_textual
    assert "principio_ativo" in consulta
    assert parametros == ()


@pytest.mark.integracao_local
@pytest.mark.parametrize(
    "consulta_proibida",
    [
        "SELECT * FROM perfis_de_pacientes",
        "SELECT * FROM medicamentos_do_paciente",
        "SELECT * FROM historico_de_conversas",
        "SELECT name FROM sqlite_master",
        "DELETE FROM medicamentos",
        "DROP TABLE medicamentos",
        "INSERT INTO medicamentos (nome_padronizado) VALUES ('x')",
        "SELECT * FROM medicamentos; DROP TABLE medicamentos",
    ],
)
def test_consultor_sql_bloqueia_tabelas_privadas_e_escrita(
    tmp_path: Path, consulta_proibida: str
) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "banco_seguro.sqlite3")
    consultor = ConsultorSqlSeguroEmSqlite(caminho_do_banco=banco)

    with pytest.raises(ErroDeConsultaSqlNaoAutorizada):
        consultor.executar_consulta_sql_autorizada(consulta_proibida)


@pytest.mark.integracao_local
def test_consultor_sql_interrompe_consulta_que_excede_orcamento(tmp_path: Path) -> None:
    banco = inicializar_banco_de_dados(tmp_path / "banco_lento.sqlite3")
    consultor = ConsultorSqlSeguroEmSqlite(
        caminho_do_banco=banco,
        tempo_limite_em_segundos=0.001,
        passos_por_verificacao=1,
    )
    consulta_pesada = (
        "SELECT COUNT(*) AS total FROM medicamentos a, medicamentos b, medicamentos c, "
        "medicamentos d, medicamentos e, medicamentos f"
    )
    resultado = consultor.executar_consulta_sql_autorizada(consulta_pesada)
    assert resultado.estado == EstadoDaConsulta.INDISPONIVEL
    assert "interrompida" in resultado.mensagem_de_diagnostico.lower()


@pytest.mark.integracao_local
def test_buscador_faiss_amostra_portatil_identifica_origem_e_funciona_em_copia_limpa(
    tmp_path: Path,
) -> None:
    trechos_origem = Path("dados/indice_vetorial_amostra/amostra_bulas_chunks.json")
    copia_trechos = tmp_path / "trechos_amostra.json"
    copia_trechos.write_text(trechos_origem.read_text(encoding="utf-8"), encoding="utf-8")

    diretorio_indice = gerar_indice_amostra_portatil(
        caminho_trechos_json=copia_trechos,
        diretorio_destino=tmp_path / "indice_limpo",
        caminho_chunks_integral=None,
    )
    assert (diretorio_indice / "amostra_bulas_manifesto.json").is_file()

    buscador = BuscadorVetorialFaiss(
        diretorio_do_indice=diretorio_indice,
        modo_do_indice="amostra",
        vetorizador=VetorizadorCompativelComBulas(),
        exigir_manifesto=True,
    )
    assert isinstance(buscador, BuscadorVetorialDeBulas)
    assert buscador.total_de_vetores >= 10

    resultado = buscador.buscar_trechos("omeprazol etoricoxibe", 3)
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.AMOSTRA_PORTATIL
    assert all(ev.origem == OrigemDaEvidencia.AMOSTRA_PORTATIL for ev in resultado.evidencias)
    assert all("amostra portatil" in ev.referencia for ev in resultado.evidencias)


@pytest.mark.integracao_local
def test_geracao_amostra_preserva_bytes_quando_entrada_e_destino_coincidem(tmp_path: Path) -> None:
    origem = Path("dados/indice_vetorial_amostra/amostra_bulas_chunks.json")
    dados = json.loads(origem.read_text(encoding="utf-8"))
    caminho = tmp_path / "amostra_bulas_chunks.json"
    conteudo = json.dumps(dados, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    caminho.write_bytes(conteudo)

    gerar_indice_amostra_portatil(caminho, tmp_path)

    assert caminho.read_bytes() == conteudo
    manifesto = json.loads((tmp_path / "amostra_bulas_manifesto.json").read_text(encoding="utf-8"))
    assert manifesto["sha256_metadados"] == hashlib.sha256(conteudo).hexdigest()
    indice = faiss.read_index(str(tmp_path / "amostra_bulas.faiss"))
    assert indice.ntotal == len(dados["chunks"]) == manifesto["quantidade_de_vetores"]
    assert indice.d == manifesto["dimensao"]
    buscador = BuscadorVetorialFaiss(diretorio_do_indice=tmp_path, modo_do_indice="amostra", exigir_manifesto=True)
    assert buscador.buscar_trechos("omeprazol etoricoxibe", 3).estado == EstadoDaConsulta.DADOS_ENCONTRADOS


@pytest.mark.integracao_local
def test_geracao_amostra_extrai_acervo_quando_entrada_ausente(tmp_path: Path) -> None:
    from scripts.gerar_amostra_portatil_faiss import POSICOES_SELECIONADAS_DO_ACERVO_INTEGRAL

    trecho = {"nome_arquivo": "bula.txt", "medicamento_normalizado": "teste", "texto": "teste medicamento"}
    integral = tmp_path / "integral.json"
    integral.write_text(json.dumps({"chunks": [trecho] * (max(POSICOES_SELECIONADAS_DO_ACERVO_INTEGRAL) + 1)}), encoding="utf-8")
    entrada = tmp_path / "entrada.json"
    destino = tmp_path / "indice"
    gerar_indice_amostra_portatil(entrada, destino, integral)
    extraidos = json.loads(entrada.read_text(encoding="utf-8"))["chunks"]
    assert len(extraidos) == len(POSICOES_SELECIONADAS_DO_ACERVO_INTEGRAL)
    assert json.loads((destino / "amostra_bulas_chunks.json").read_text(encoding="utf-8"))["chunks"] == extraidos
    assert faiss.read_index(str(destino / "amostra_bulas.faiss")).ntotal == len(extraidos)


@pytest.mark.integracao_local
def test_buscador_faiss_falha_sem_fallback_silencioso_e_rejeita_indice_incompativel(
    tmp_path: Path,
) -> None:
    with pytest.raises(ErroDeIndiceVetorial, match="Nenhum fallback silencioso"):
        BuscadorVetorialFaiss(
            diretorio_do_indice=tmp_path / "inexistente",
            modo_do_indice="integral",
        )

    diretorio_invalido = tmp_path / "invalido"
    diretorio_invalido.mkdir()
    indice_errado = faiss.IndexFlatIP(64)
    indice_errado.add(np.zeros((1, 64), dtype=np.float32))
    faiss.write_index(indice_errado, str(diretorio_invalido / "amostra_bulas.faiss"))
    (diretorio_invalido / "amostra_bulas_chunks.json").write_text(
        json.dumps([{"texto": "x", "nome_arquivo": "a.txt", "medicamento_normalizado": "a"}]),
        encoding="utf-8",
    )
    with pytest.raises(ErroDeIndiceVetorial, match="Dimensao FAISS incompativel"):
        BuscadorVetorialFaiss(diretorio_do_indice=diretorio_invalido, modo_do_indice="amostra")


@pytest.mark.integracao_local
@pytest.mark.parametrize("alteracao", [None, {"posicao_faiss": 0}, {"texto": ""}])
def test_buscador_faiss_rejeita_metadados_invalidos_depois_do_primeiro_registro(
    tmp_path: Path, alteracao: dict | None
) -> None:
    amostra = Path("dados/indice_vetorial_amostra")
    for arquivo in ("amostra_bulas.faiss", "amostra_bulas_chunks.json"):
        (tmp_path / arquivo).write_bytes((amostra / arquivo).read_bytes())
    metadados = tmp_path / "amostra_bulas_chunks.json"
    dados = json.loads(metadados.read_text(encoding="utf-8"))
    trechos = dados["chunks"] if isinstance(dados, dict) else dados
    trechos[1] = None if alteracao is None else {**trechos[1], **alteracao}
    metadados.write_text(json.dumps(dados), encoding="utf-8")

    with pytest.raises(ErroDeIndiceVetorial, match="posicao 1"):
        BuscadorVetorialFaiss(tmp_path)


@pytest.mark.integracao_local
def test_transformacao_de_consulta_preserva_original_e_melhora_recuperacao() -> None:
    consulta_leiga = "remedio para afinar o sangue e dor no joelho"
    transformacao = transformar_consulta_clinica(consulta_leiga)

    assert transformacao.consulta_original == consulta_leiga
    assert "anticoagulante" in transformacao.hipoteses_de_busca
    assert "varfarina" in transformacao.hipoteses_de_busca
    assert len(transformacao.consultas_multi_query) >= 2
    assert all(consulta_leiga in consulta for consulta in transformacao.consultas_multi_query)

    buscador = BuscadorVetorialFaiss(
        diretorio_do_indice=Path("dados/indice_vetorial_amostra"),
        modo_do_indice="amostra",
        vetorizador=VetorizadorCompativelComBulas(),
    )
    antes = buscador.buscar_trechos(consulta_leiga, 5)
    depois, _ = buscar_com_transformacao_de_consulta(buscador, consulta_leiga, 5)

    def contar_acertos(resultado: ResultadoDeConsultaDeFonte) -> int:
        return sum(
            1
            for ev in resultado.evidencias
            if any(k in ev.trecho_ou_dado.lower() or k in ev.referencia.lower() for k in ("varfarina", "etoricoxibe", "hemorrag"))
        )

    assert contar_acertos(depois) > contar_acertos(antes)
    saida_da_ferramenta = construir_ferramenta_busca_vetorial(buscador).invoke(
        {"consulta": consulta_leiga, "quantidade_de_resultados": 5}
    )
    assert ResultadoDeConsultaDeFonte.model_validate_json(saida_da_ferramenta) == depois


@pytest.mark.unitario
def test_ferramentas_sql_e_busca_vetorial_aceitam_dubles_tipados() -> None:
    duble_sql = DubleDeConsultorSqlSeguro()
    duble_busca = DubleDeBuscadorVetorialDeBulas()

    ferramenta_sql = construir_ferramenta_consulta_sql(duble_sql)
    ferramenta_busca = construir_ferramenta_busca_vetorial(duble_busca)

    saida_sql = ResultadoDeConsultaDeFonte.model_validate_json(
        ferramenta_sql.invoke({"pergunta": "varfarina"})
    )
    saida_busca = ResultadoDeConsultaDeFonte.model_validate_json(
        ferramenta_busca.invoke({"consulta": "varfarina", "quantidade_de_resultados": 2})
    )

    assert saida_sql.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert saida_busca.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert duble_busca.consultas_recebidas == [("varfarina", 2)]


@pytest.mark.integracao_real
@pytest.mark.faiss_integral
def test_buscador_faiss_consulta_acervo_integral_existente() -> None:
    configuracao = carregar_configuracao_do_sistema()
    caminho_integral = configuracao.caminho_do_indice_vetorial_integral or Path(
        r"C:\workspace\python\projeto-1-modulo-3-pos\data\validacao_v4\lote_integral_v43\754dbc7fbde6ad2c0407\indice"
    )
    if not (caminho_integral / "piloto_jev.faiss").is_file():
        pytest.skip("Indice FAISS integral nao encontrado neste ambiente.")

    buscador = BuscadorVetorialFaiss(
        diretorio_do_indice=caminho_integral,
        modo_do_indice="integral",
        vetorizador=VetorizadorCompativelComBulas(),
    )
    assert buscador.total_de_vetores >= 4174
    resultado = buscador.buscar_trechos("Consulte a bula de etoricoxibe.", 3)
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert resultado.origem == OrigemDaEvidencia.ACERVO_INTEGRAL

    consulta = "remedio para afinar o sangue e dor no joelho"
    antes = buscador.buscar_trechos(consulta, 5)
    depois, _ = buscar_com_transformacao_de_consulta(buscador, consulta, 5)
    termos = ("varfarina", "etoricoxibe", "ibuprofeno", "anticoagul", "hemorrag")

    def contar_acertos(resultados: ResultadoDeConsultaDeFonte) -> int:
        return sum(
            any(termo in f"{evidencia.referencia} {evidencia.trecho_ou_dado}".lower() for termo in termos)
            for evidencia in resultados.evidencias
        )

    assert len(antes.evidencias) == len(depois.evidencias) == 5
    assert contar_acertos(depois) > contar_acertos(antes)


@pytest.mark.integracao_local
def test_pytest_exclui_faiss_integral_por_padrao_e_seleciona_por_marcador() -> None:
    raiz = Path(__file__).resolve().parent.parent
    coleta_padrao = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "testes/test_sql_e_busca_vetorial.py",
        ],
        cwd=raiz,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    coleta_marcador = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "testes/test_sql_e_busca_vetorial.py",
            "-m",
            "faiss_integral",
        ],
        cwd=raiz,
        capture_output=True,
        text=True,
        check=False,
    ).stdout

    assert "test_buscador_faiss_consulta_acervo_integral_existente" not in coleta_padrao
    assert "test_buscador_faiss_consulta_acervo_integral_existente" in coleta_marcador


def test_busca_respeita_produto_e_nao_converte_marca_em_principio_ativo(monkeypatch, tmp_path) -> None:
    from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss

    consultas_vetorizadas = []

    class Indice:
        ntotal = 6
        def search(self, vetor, quantidade):
            import numpy as np
            return (np.array([[0.99, 0.95, 0.90, 0.85, 0.70, 0.60]], dtype="float32")[:, :quantidade],
                    np.array([[0, 4, 1, 5, 2, 3]])[:, :quantidade])

    class Vetorizador:
        def embed_query(self, consulta):
            consultas_vetorizadas.append(consulta)
            return [0.0] * 1024

    trechos = [
        {"nome_arquivo": "a", "medicamento_normalizado": "outro", "texto": "outro produto", "posicao_faiss": 0},
        {"nome_arquivo": "b", "medicamento_normalizado": "cloridrato de buspirona", "texto": "produto B", "posicao_faiss": 1},
        {"nome_arquivo": "c", "medicamento_normalizado": "dipirona", "texto": "produto C", "posicao_faiss": 2, "id_bula": "bula-1"},
        {"nome_arquivo": "d", "medicamento_normalizado": "dípirona", "texto": "variante escrita", "posicao_faiss": 3, "id_bula": "bula-2"},
        {"nome_arquivo": "e", "medicamento_normalizado": "butilbrometo de escopolamina dipirona sodica", "texto": "associação", "posicao_faiss": 4},
        {"nome_arquivo": "f", "medicamento_normalizado": "hemifumarato de quetiapina", "texto": "produto F", "posicao_faiss": 5},
    ]
    monkeypatch.setattr(BuscadorVetorialFaiss, "_carregar_e_validar", lambda self: (Indice(), trechos))
    buscador = BuscadorVetorialFaiss(tmp_path, vetorizador=Vetorizador())
    ansitec = buscador.buscar_trechos("use a ferramenta para buscar_trechos_de_bulas sobre ansitec")
    assert ansitec.estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    assert not ansitec.evidencias
    assert buscador.buscar_trechos("sobre ansitec e dipirona").estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    assert buscador.buscar_trechos("dipirona e produto_inexistente").estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    assert buscador.buscar_trechos("interação ansitec com dipirona").estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    assert buscador.buscar_trechos("ansitec riscos sangramento").estado == EstadoDaConsulta.AUSENCIA_DE_DADOS
    dipirona = buscador.buscar_trechos("sobre dipirona", 4)
    assert len(dipirona.evidencias) == 2
    assert [e.trecho_ou_dado for e in dipirona.evidencias] == ["produto C", "variante escrita"]
    assert "id_bula=bula-1" in dipirona.evidencias[0].referencia
    assert "id_bula=bula-2" in dipirona.evidencias[1].referencia
    quetiapina = buscador.buscar_trechos("use a ferramenta para buscar_trechos_de_bulas sobre quetiapina")
    assert consultas_vetorizadas[-1] == "quetiapina"
    assert quetiapina.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert ["produto F"] == [e.trecho_ou_dado for e in quetiapina.evidencias]
    assert "medicamento=hemifumarato de quetiapina" in quetiapina.evidencias[0].referencia
    assert "id_bula=" not in quetiapina.evidencias[0].referencia
    assert len(buscador.buscar_trechos("dor e febre", 2).evidencias) == 2
    mistura = buscador.buscar_trechos("sobre dipirona e cloridrato de buspirona", 4)
    assert len(mistura.evidencias) == 3
    assert all("outro produto" not in e.trecho_ou_dado for e in mistura.evidencias)
    transformado, consultas = buscar_com_transformacao_de_consulta(buscador, "dipirona dor no joelho", 4)
    assert len(consultas.consultas_multi_query) > 1
    assert len(transformado.evidencias) == 2
    assert all("outro produto" not in e.trecho_ou_dado and "produto B" not in e.trecho_ou_dado for e in transformado.evidencias)
    trechos[:] = [trechos[4]] * 6
    apenas_associacao = BuscadorVetorialFaiss(tmp_path, vetorizador=Vetorizador())
    assert apenas_associacao.buscar_trechos("dipirona").estado == EstadoDaConsulta.AUSENCIA_DE_DADOS



@pytest.mark.unitario
def test_busca_de_interacao_inclui_advertencia_do_par_no_limite_de_resultados(
    monkeypatch, tmp_path,
) -> None:
    import numpy as np
    from fonte.ferramentas.ferramenta_busca_vetorial import BuscadorVetorialFaiss

    class Indice:
        ntotal = 5

        def search(self, vetor, quantidade):
            return (
                np.array([[0.95, 0.90, 0.85, 0.75, 0.65]], dtype="float32")[:, :quantidade],
                np.array([[0, 1, 2, 3, 4]])[:, :quantidade],
            )

    trechos = [
        {
            "span_id": f"trecho-{posicao}", "medicamento_normalizado": "alfa",
            "nome_arquivo": f"bula_sintetica_{posicao}.txt", "texto": texto,
        }
        for posicao, texto in enumerate([
            "Um estudo de alfa com beta mediu o marcador.",
            "Evitar alfa com gama. Um estudo de alfa com beta mediu outro marcador.",
            "Um estudo de alfa com beta mediu a exposição.",
            "O texto descreve outro produto. Evitar alfa com beta. O texto passa a outro estudo.",
            "O uso concomitante de alfa com beta é contraindicado.",
        ])
    ]
    monkeypatch.setattr(BuscadorVetorialFaiss, "_carregar_e_validar", lambda self: (Indice(), trechos))
    buscador = BuscadorVetorialFaiss(tmp_path)
    consulta = "O que diz a bula sobre interação de alfa com beta?"

    busca = buscador.buscar_trechos(consulta, 3)
    assert [e.identificador for e in busca.evidencias] == ["trecho-0", "trecho-1", "trecho-3"]
    assert busca.evidencias[-1].trecho_ou_dado == "Evitar alfa com beta."
    assert "bula_sintetica_3.txt" in busca.evidencias[-1].referencia
    assert "similaridade=0.750" in busca.evidencias[-1].referencia
    assert trechos[3]["texto"].startswith("O texto descreve outro produto.")

    busca_com_advertencia_no_ranking = buscador.buscar_trechos(consulta, 4)
    assert [e.identificador for e in busca_com_advertencia_no_ranking.evidencias] == [
        "trecho-0", "trecho-1", "trecho-2", "trecho-3",
    ]

    busca_unitaria = buscador.buscar_trechos(consulta, 1)
    assert [e.identificador for e in busca_unitaria.evidencias] == ["trecho-0"]
    busca_sem_par = buscador.buscar_trechos("bula de alfa", 3)
    assert [e.identificador for e in busca_sem_par.evidencias] == ["trecho-0", "trecho-1", "trecho-2"]


@pytest.mark.unitario
def test_extrair_interacao_explicita_ignora_frases_seguintes_e_busca_faiss_multifrase(
    monkeypatch, tmp_path
) -> None:
    import numpy as np
    from fonte.ferramentas.ferramenta_busca_vetorial import (
        BuscadorVetorialFaiss,
        extrair_interacao_explicita,
    )

    consulta_multifrase = (
        "O que a bula disponível no acervo diz sobre a interação de etoricoxibe com varfarina? "
        "Cite a origem dos trechos encontrados."
    )
    assert extrair_interacao_explicita(consulta_multifrase) == ("etoricoxibe", "varfarina")
    assert extrair_interacao_explicita(
        "O que diz a bula sobre interação entre ácido acetilsalicílico e varfarina sódica; cite a fonte."
    ) == ("acido acetilsalicilico", "varfarina sodica")
    assert extrair_interacao_explicita(
        "Fale sobre a interação de losartana potássica com ibuprofeno. Resuma em um parágrafo!"
    ) == ("losartana potassica", "ibuprofeno")
    assert extrair_interacao_explicita(
        "O que diz a bula sobre interação de etoricoxibe com varfarina?"
    ) == ("etoricoxibe", "varfarina")

    class Indice:
        ntotal = 2

        def search(self, vetor, quantidade):
            return (
                np.array([[0.90, 0.80]], dtype="float32")[:, :quantidade],
                np.array([[0, 1]])[:, :quantidade],
            )

    class Vetorizador:
        def embed_query(self, consulta):
            return [0.0] * 1024

    trechos = [
        {
            "nome_arquivo": "105831002_etoricoxibe_profissional.txt",
            "medicamento_normalizado": "etoricoxibe",
            "texto": "6. INTERAÇÕES MEDICAMENTOSAS: varfarina em pacientes estabilizados com etoricoxibe.",
            "posicao_faiss": 0,
            "id_bula": "105831002",
        },
        {
            "nome_arquivo": "999_etoricoxibe_profissional.txt",
            "medicamento_normalizado": "etoricoxibe",
            "texto": "Indicação para osteoartrite sem menção ao outro fármaco.",
            "posicao_faiss": 1,
            "id_bula": "999",
        },
    ]
    monkeypatch.setattr(BuscadorVetorialFaiss, "_carregar_e_validar", lambda self: (Indice(), trechos))
    buscador = BuscadorVetorialFaiss(tmp_path, vetorizador=Vetorizador())
    resultado = buscador.buscar_trechos(consulta_multifrase, 4)

    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert len(resultado.evidencias) == 1
    assert "105831002_etoricoxibe_profissional.txt" in resultado.evidencias[0].referencia
    assert "varfarina" in resultado.evidencias[0].trecho_ou_dado.lower()


@pytest.mark.unitario
def test_extrair_nomes_solicitados_prioriza_sobre_em_bula_com_modificadores(
    monkeypatch, tmp_path
) -> None:
    import numpy as np
    from fonte.ferramentas.ferramenta_busca_vetorial import (
        BuscadorVetorialFaiss,
        extrair_nomes_solicitados,
    )

    assert extrair_nomes_solicitados(
        "O que a bula disponível no acervo diz sobre etoricoxibe?"
    ) == ["etoricoxibe"]
    assert extrair_nomes_solicitados(
        "O que a bula disponível no acervo diz sobre etoricoxibe? Cite a origem dos trechos encontrados."
    ) == ["etoricoxibe"]
    assert extrair_nomes_solicitados("Consulte a bula de etoricoxibe.") == ["etoricoxibe"]
    assert extrair_nomes_solicitados("bula etoricoxibe") == ["etoricoxibe"]
    assert extrair_nomes_solicitados("Busque bula sobre sangramento") == ["sangramento"]
    assert extrair_nomes_solicitados("buscar_trechos_de_bulas para etoricoxibe") == ["etoricoxibe"]
    assert extrair_nomes_solicitados(
        "O que a bula disponível no acervo diz sobre etoricoxibe e dipirona?"
    ) == ["etoricoxibe", "dipirona"]

    class Indice:
        ntotal = 1

        def search(self, vetor, quantidade):
            return (
                np.array([[0.90]], dtype="float32")[:, :quantidade],
                np.array([[0]])[:, :quantidade],
            )

    class Vetorizador:
        def embed_query(self, consulta):
            return [0.0] * 1024

    trechos = [
        {
            "nome_arquivo": "105831002_etoricoxibe_profissional.txt",
            "medicamento_normalizado": "etoricoxibe",
            "texto": "Indicações e advertências do etoricoxibe.",
            "posicao_faiss": 0,
            "id_bula": "105831002",
        },
    ]
    monkeypatch.setattr(BuscadorVetorialFaiss, "_carregar_e_validar", lambda self: (Indice(), trechos))
    buscador = BuscadorVetorialFaiss(tmp_path, vetorizador=Vetorizador())
    resultado = buscador.buscar_trechos(
        "O que a bula disponível no acervo diz sobre etoricoxibe? Cite a origem dos trechos encontrados.",
        4,
    )
    assert resultado.estado == EstadoDaConsulta.DADOS_ENCONTRADOS
    assert len(resultado.evidencias) == 1
    assert "medicamento=etoricoxibe" in resultado.evidencias[0].referencia
