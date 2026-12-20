"""Verificacao por inferencia entre afirmacoes e evidencias rastreaveis."""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from fonte.cache.cache_decisoes_nli import (
    VERSAO_PREPROCESSAMENTO_NLI,
    RepositorioDeCacheNliSqlite,
)
from fonte.configuracao.cache_de_modelos import localizar_snapshot_local

from fonte.configuracao.contratos_de_dominio import (
    AfirmacaoVerificada,
    ClassificacaoFactual,
    ComparacaoFactualComEvidencia,
    EvidenciaDocumental,
    ResultadoDeVerificacaoFactual,
)

NEGACAO_EXPLICITA = re.compile(r"\b(?:não|nao|nunca)\b", re.IGNORECASE)
COMANDO_DE_PREPARACAO_LOCAL = ".\\.venv\\Scripts\\python.exe scripts/preparar_recursos_locais.py"


class ErroDePreparacaoLocalDoModelo(RuntimeError):
    """Erro explicito quando o modelo NLI local nao foi preparado no cache configurado."""


def normalizar_frase(texto: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", texto.casefold()).split())


def retirar_negacao(texto: str) -> str:
    return " ".join(NEGACAO_EXPLICITA.sub(" ", texto).split())


def _eh_linha_estrutural_nao_factual(texto: str) -> bool:
    linha = texto.strip()
    if re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", linha):
        return True
    tem_marca_de_titulo = bool(
        re.match(r"#{1,6}\s+", linha) or re.fullmatch(r"\*\*.+\*\*", linha) or linha.endswith(":")
    )
    titulo = re.sub(r"^#{1,6}\s+", "", linha).strip("*_ ").removesuffix(":").strip("*_ ")
    if tem_marca_de_titulo and re.fullmatch(
        r"(?:resumo(?: da bula)?|introdução|indicações|contraindicações|posologia|modo de uso|"
        r"advertências(?: e precauções)?|precauções|efeitos (?:adversos|colaterais)|"
        r"reações adversas|interações(?: medicamentosas)?|referências|fontes|"
        r"bula(?: do medicamento)?|informações (?:da|sobre a) bula)",
        titulo, flags=re.IGNORECASE,
    ):
        return True
    return linha.rstrip("*_").endswith(":") and bool(re.fullmatch(
        r"(?:de acordo com|segundo|conforme) (?:a bula|o rótulo)"
        r"(?: (?:de|do|da) (?:(?:cloridrato|hemifumarato|maleato|tartarato|besilato|mesilato|"
        r"succinato|fumarato|sulfato|fosfato|nitrato|bromidrato|acetato) de )?[\w-]+"
        r"(?: (?:sódic[oa]|potássic[oa]|monoidratad[oa]|(?:di|tri)-?hidratad[oa]))?)?",
        titulo, flags=re.IGNORECASE,
    ))


_PREFIXOS_ATRIBUTIVOS_AFIRMATIVOS = (
    re.compile(
        r"^(?:segundo|conforme|de\s+acordo\s+com)\s+"
        r"(?:a\s+bula(?:\s+do\s+acervo)?|as\s+bulas|o\s+acervo)\s*,\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:a\s+bula(?:\s+do\s+acervo)?|as\s+bulas)\s+"
        r"(?:recomenda|orienta|informa|indica|diz|aponta|menciona|descreve)\s+(?:que\s+)?",
        re.IGNORECASE,
    ),
)


def remover_prefixo_atributivo_da_hipotese(hipotese: str) -> str:
    """Remove apenas prefixos afirmativos puramente atributivos para avaliação NLI."""
    texto = hipotese.strip()
    if not texto:
        return texto
    for padrao in _PREFIXOS_ATRIBUTIVOS_AFIRMATIVOS:
        encontro = padrao.match(texto)
        if encontro:
            restante = texto[encontro.end():].strip()
            if restante:
                return restante[:1].upper() + restante[1:]
    return texto


def _gerar_janelas_de_sentencas(
    premissa: str, tamanho_janela: int = 3, passo: int = 2
) -> list[str]:
    texto = " ".join(premissa.split())
    if not texto:
        return [""]
    frases = [parte.strip() for parte in re.split(r"(?<=[.!?])\s+", texto) if parte.strip()]
    if len(frases) <= tamanho_janela:
        return [texto]
    janelas = [
        " ".join(frases[i : i + tamanho_janela])
        for i in range(0, len(frases) - tamanho_janela + 1, passo)
    ]
    ultima = " ".join(frases[-tamanho_janela:])
    if janelas[-1] != ultima:
        janelas.append(ultima)
    return janelas


def _ordenar_janelas_por_relevancia(janelas: list[str], hipotese: str) -> list[str]:
    termos_hipotese = {
        termo for termo in normalizar_frase(hipotese).split() if len(termo) >= 3
    }
    if not termos_hipotese or len(janelas) <= 1:
        return janelas
    return sorted(
        janelas,
        key=lambda janela: len(termos_hipotese & set(normalizar_frase(janela).split())),
        reverse=True,
    )


def _agregar_classificacoes(
    resultados: Sequence[tuple[ClassificacaoFactual, float]],
) -> tuple[ClassificacaoFactual, float]:
    confiancas: dict[ClassificacaoFactual, float] = {}
    for classe, confianca in resultados:
        confiancas[classe] = max(confiancas.get(classe, 0.0), confianca)
    for prioridade in (
        ClassificacaoFactual.SUSTENTACAO,
        ClassificacaoFactual.CONTRADICAO,
        ClassificacaoFactual.NEUTRALIDADE,
    ):
        if prioridade in confiancas:
            return prioridade, confiancas[prioridade]
    return ClassificacaoFactual.NEUTRALIDADE, 0.0


class EstrategiaDeInferencia(Protocol):
    nome: str
    revisao: str

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]: ...


class InferenciaDeterministica:
    """Duble conservador para frases iguais ou com uma negacao explicita."""
    nome = "deterministico-simulado"
    revisao = "2"

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        afirmacao = normalizar_frase(hipotese)
        base_da_afirmacao = retirar_negacao(afirmacao)
        partes = [normalizar_frase(parte) for parte in re.split(r"[.!?;\n]+", premissa)]
        if base_da_afirmacao and any(
            retirar_negacao(parte) == base_da_afirmacao
            and bool(NEGACAO_EXPLICITA.search(parte)) != bool(NEGACAO_EXPLICITA.search(afirmacao))
            for parte in partes
        ):
            return ClassificacaoFactual.CONTRADICAO, 1.0
        if afirmacao and afirmacao in partes:
            return ClassificacaoFactual.SUSTENTACAO, 1.0
        return ClassificacaoFactual.NEUTRALIDADE, 1.0


class InferenciaPorModelo:
    """Carrega pesos fixados do cache local (sem download automatico na execucao)."""

    def __init__(
        self,
        nome: str,
        revisao: str,
        diretorio_de_cache: Path | str | None = None,
        permitir_download: bool = False,
        carregador_tokenizador: Callable[..., Any] | None = None,
        carregador_modelo: Callable[..., Any] | None = None,
    ) -> None:
        self.nome, self.revisao = nome, revisao
        self.diretorio_de_cache = Path(diretorio_de_cache) if diretorio_de_cache is not None else None
        self.permitir_download = permitir_download
        self._carregador_tokenizador = carregador_tokenizador
        self._carregador_modelo = carregador_modelo
        self._modelo = None
        self._tokenizador = None

    def _argumentos_de_carregamento(self) -> dict[str, Any]:
        argumentos: dict[str, Any] = {
            "revision": self.revisao,
            "local_files_only": not self.permitir_download,
        }
        if self.diretorio_de_cache is not None:
            argumentos["cache_dir"] = str(self.diretorio_de_cache)
        return argumentos

    def _carregar_modelo_local(self) -> None:
        if self._modelo is not None and self._tokenizador is not None:
            return

        carregador_tok = self._carregador_tokenizador
        carregador_mod = self._carregador_modelo
        if carregador_tok is None or carregador_mod is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            carregador_tok = carregador_tok or AutoTokenizer.from_pretrained
            carregador_mod = carregador_mod or AutoModelForSequenceClassification.from_pretrained

        argumentos = self._argumentos_de_carregamento()
        snapshot = localizar_snapshot_local(self.nome, self.revisao, self.diretorio_de_cache)
        origem = str(snapshot) if snapshot is not None and not self.permitir_download else self.nome
        try:
            self._tokenizador = carregador_tok(origem, **argumentos)
            self._modelo = carregador_mod(origem, **argumentos)
            self._modelo.eval()
        except Exception as erro:
            self._tokenizador = None
            self._modelo = None
            if not self.permitir_download:
                cache_info = (
                    f" no cache '{self.diretorio_de_cache}'"
                    if self.diretorio_de_cache is not None
                    else " no cache local do Hugging Face"
                )
                raise ErroDePreparacaoLocalDoModelo(
                    f"Modelo NLI '{self.nome}' (revisao {self.revisao}) ausente ou incompleto"
                    f"{cache_info}. Downloads automaticos estao desabilitados na execucao normal. "
                    f"Execute `{COMANDO_DE_PREPARACAO_LOCAL}` para preparar os recursos locais."
                ) from erro
            raise

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        self._carregar_modelo_local()
        janelas = _ordenar_janelas_por_relevancia(_gerar_janelas_de_sentencas(premissa), hipotese)
        if len(janelas) == 1:
            return self._classificar_segmento(janelas[0], hipotese)
        resultados: list[tuple[ClassificacaoFactual, float]] = []
        for janela in janelas:
            classe, confianca = self._classificar_segmento(janela, hipotese)
            resultados.append((classe, confianca))
            if classe == ClassificacaoFactual.SUSTENTACAO and confianca >= 0.95:
                return classe, confianca
        return _agregar_classificacoes(resultados)

    def _classificar_segmento(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        import torch

        entrada = self._tokenizar_janelas(premissa, hipotese)
        entrada.pop("overflow_to_sample_mapping", None)
        with torch.inference_mode():
            probabilidades = torch.softmax(self._modelo(**entrada).logits, dim=-1)
        if probabilidades.ndim == 1:
            probabilidades = probabilidades.unsqueeze(0)
        return self._agregar_janelas(probabilidades)

    def _tokenizar_janelas(self, premissa: str, hipotese: str) -> Any:
        tokenizador = self._tokenizador
        max_length, stride = 512, 128
        try:
            # O backend rápido exige uma janela de premissa maior que o stride.
            if getattr(tokenizador, "is_fast", False) is True:
                espaco_da_premissa = (
                    max_length - len(tokenizador.tokenize(hipotese))
                    - tokenizador.num_special_tokens_to_add(pair=True)
                )
                if espaco_da_premissa <= stride:
                    raise ValueError("Espaço insuficiente para janelar a premissa.")
            return tokenizador(
                premissa, hipotese, truncation="only_first", max_length=max_length,
                stride=stride, return_overflowing_tokens=True, padding=True, return_tensors="pt",
            )
        except (TypeError, ValueError):
            return tokenizador(
                premissa, hipotese, truncation=True, max_length=max_length, return_tensors="pt",
            )

    def _agregar_janelas(self, probabilidades: Any) -> tuple[ClassificacaoFactual, float]:
        mapa = {
            "entailment": ClassificacaoFactual.SUSTENTACAO,
            "contradiction": ClassificacaoFactual.CONTRADICAO,
            "neutral": ClassificacaoFactual.NEUTRALIDADE,
        }
        confiancas: dict[ClassificacaoFactual, float] = {}
        for janela in probabilidades:
            posicao = int(janela.argmax().item())
            rotulo = str(self._modelo.config.id2label[posicao]).lower()
            if rotulo not in mapa:
                raise ValueError(f"Rotulo NLI desconhecido: {rotulo}")
            classe = mapa[rotulo]
            confiancas[classe] = max(confiancas.get(classe, 0.0), float(janela[posicao]))
        melhor_classe = next(classe for classe in mapa.values() if classe in confiancas)
        return melhor_classe, confiancas[melhor_classe]


class EstrategiaDeInferenciaComCache:
    """Envolve uma EstrategiaDeInferencia com cache N1 isolado por perfil e modo."""

    def __init__(
        self,
        estrategia_base: EstrategiaDeInferencia,
        repositorio_cache: RepositorioDeCacheNliSqlite,
        *,
        modo: Literal["real", "simulado"],
        identificador_do_perfil_padrao: str = "perfil_padrao",
        versao_preprocessamento: str = VERSAO_PREPROCESSAMENTO_NLI,
        ao_consultar_cache: Callable[[str, str], None] | None = None,
    ) -> None:
        self.estrategia_base = estrategia_base
        self.repositorio_cache = repositorio_cache
        self.modo: Literal["real", "simulado"] = modo
        self.identificador_do_perfil_padrao = identificador_do_perfil_padrao
        self.versao_preprocessamento = versao_preprocessamento
        self._ao_consultar_cache = ao_consultar_cache

    @property
    def nome(self) -> str:
        return self.estrategia_base.nome

    @property
    def revisao(self) -> str:
        return self.estrategia_base.revisao

    def classificar(self, premissa: str, hipotese: str) -> tuple[ClassificacaoFactual, float]:
        return self.classificar_com_perfil(
            premissa, hipotese, self.identificador_do_perfil_padrao
        )

    def classificar_com_perfil(
        self,
        premissa: str,
        hipotese: str,
        identificador_do_perfil: str,
    ) -> tuple[ClassificacaoFactual, float]:
        em_cache = self.repositorio_cache.consultar(
            identificador_do_perfil=identificador_do_perfil,
            modo=self.modo,
            nome_do_modelo=self.nome,
            revisao_do_modelo=self.revisao,
            premissa=premissa,
            hipotese=hipotese,
            versao_preprocessamento=self.versao_preprocessamento,
        )
        if em_cache is not None:
            if self._ao_consultar_cache is not None:
                self._ao_consultar_cache("nivel_1_nli", "hit")
            return em_cache

        if self._ao_consultar_cache is not None:
            self._ao_consultar_cache("nivel_1_nli", "miss")
        classificacao, confianca = self.estrategia_base.classificar(premissa, hipotese)
        if classificacao != ClassificacaoFactual.INDISPONIVEL:
            self.repositorio_cache.registrar(
                identificador_do_perfil=identificador_do_perfil,
                modo=self.modo,
                nome_do_modelo=self.nome,
                revisao_do_modelo=self.revisao,
                premissa=premissa,
                hipotese=hipotese,
                classificacao=classificacao,
                confianca=confianca,
                versao_preprocessamento=self.versao_preprocessamento,
            )
        return classificacao, confianca


class VerificadorFactualPorInferencia:
    def __init__(self, estrategia: EstrategiaDeInferencia, limiar: float = 0.75) -> None:
        if not 0 <= limiar <= 1:
            raise ValueError("Limiar fora do intervalo [0, 1].")
        self.estrategia, self.limiar = estrategia, limiar

    def verificar(
        self,
        resposta: str,
        evidencias: Sequence[EvidenciaDocumental],
        *,
        identificador_do_perfil: str | None = None,
    ) -> ResultadoDeVerificacaoFactual:
        afirmacoes = []
        for linha in resposta.splitlines():
            if _eh_linha_estrutural_nao_factual(linha):
                continue
            linha = re.sub(r"^\s*#{1,6}\s+", "", linha)
            afirmacoes.extend(
                parte.strip(" \n-•") for parte in re.split(r"(?<=[.!?])\s+", linha)
                if parte.strip(" \n-•")
            )
        if not afirmacoes or not evidencias:
            return ResultadoDeVerificacaoFactual(aprovado=False, classificacao_geral=ClassificacaoFactual.NEUTRALIDADE, motivo_de_limitacao="Nao ha afirmacoes ou evidencias verificaveis.")
        verificadas = []
        classificar_com_perfil = getattr(self.estrategia, "classificar_com_perfil", None)
        try:
            for afirmacao in afirmacoes:
                hipotese_nli = remover_prefixo_atributivo_da_hipotese(afirmacao)
                if identificador_do_perfil and callable(classificar_com_perfil):
                    resultados = [
                        (e, *classificar_com_perfil(e.trecho_ou_dado, hipotese_nli, identificador_do_perfil))
                        for e in evidencias
                    ]
                else:
                    resultados = [(e, *self.estrategia.classificar(e.trecho_ou_dado, hipotese_nli)) for e in evidencias]
                relevantes = [(e, c, confianca) for e, c, confianca in resultados if confianca >= self.limiar and c != ClassificacaoFactual.NEUTRALIDADE]
                contradicoes = [(e, c, v) for e, c, v in relevantes if c == ClassificacaoFactual.CONTRADICAO]
                sustentacoes = [(e, c, v) for e, c, v in relevantes if c == ClassificacaoFactual.SUSTENTACAO]
                conflito_entre_fontes = any(
                    contra.origem != favor.origem
                    for contra, _, _ in contradicoes
                    for favor, _, _ in sustentacoes
                )
                escolhidos = contradicoes if conflito_entre_fontes else sustentacoes or contradicoes
                classificacao = escolhidos[0][1] if escolhidos else ClassificacaoFactual.NEUTRALIDADE
                melhor_comparacao = None
                if not escolhidos:
                    evidencia, classe_da_comparacao, confianca = max(
                        resultados, key=lambda item: (item[1] == ClassificacaoFactual.SUSTENTACAO, item[2]),
                    )
                    melhor_comparacao = ComparacaoFactualComEvidencia(
                        evidencia=evidencia, classificacao=classe_da_comparacao, confianca=confianca,
                    )
                verificadas.append(AfirmacaoVerificada(
                    afirmacao=afirmacao,
                    classificacao=classificacao,
                    confianca=max((v for _, _, v in escolhidos), default=0.0),
                    identificadores_de_evidencia=[e.identificador for e, _, _ in escolhidos],
                    justificativa="Conflito entre fontes." if conflito_entre_fontes else "",
                    comparacoes_relevantes=[
                        ComparacaoFactualComEvidencia(evidencia=e, classificacao=c, confianca=v)
                        for e, c, v in relevantes
                    ],
                    melhor_comparacao_sem_sustentacao=melhor_comparacao,
                    limiar_de_verificacao=self.limiar,
                ))
        except ErroDePreparacaoLocalDoModelo as erro:
            return ResultadoDeVerificacaoFactual(
                aprovado=False,
                classificacao_geral=ClassificacaoFactual.INDISPONIVEL,
                modelo_utilizado=self.estrategia.nome,
                revisao_do_modelo=self.estrategia.revisao,
                motivo_de_limitacao=f"Erro de preparacao local: {erro}",
            )
        except Exception as erro:
            return ResultadoDeVerificacaoFactual(
                aprovado=False,
                classificacao_geral=ClassificacaoFactual.INDISPONIVEL,
                modelo_utilizado=self.estrategia.nome,
                revisao_do_modelo=self.estrategia.revisao,
                motivo_de_limitacao=f"Falha no verificador ({type(erro).__name__}).",
            )
        classificacoes = {item.classificacao for item in verificadas}
        geral = (ClassificacaoFactual.CONTRADICAO if ClassificacaoFactual.CONTRADICAO in classificacoes else ClassificacaoFactual.NEUTRALIDADE if ClassificacaoFactual.NEUTRALIDADE in classificacoes else ClassificacaoFactual.SUSTENTACAO)
        return ResultadoDeVerificacaoFactual(aprovado=geral == ClassificacaoFactual.SUSTENTACAO, classificacao_geral=geral, afirmacoes=verificadas, modelo_utilizado=self.estrategia.nome, revisao_do_modelo=self.estrategia.revisao)


def construir_estrategia_nli_real(
    configuracao,
    *,
    permitir_download: bool = False,
    carregador_tokenizador: Callable[..., Any] | None = None,
    carregador_modelo: Callable[..., Any] | None = None,
) -> InferenciaPorModelo:
    """Constroi ``InferenciaPorModelo`` com revisao fixa e politica local sem download."""
    diretorio_cache = getattr(configuracao, "diretorio_de_cache_de_modelos", None)
    return InferenciaPorModelo(
        configuracao.nome_do_modelo_de_inferencia_natural,
        configuracao.revisao_do_modelo_de_inferencia_natural,
        diretorio_de_cache=diretorio_cache,
        permitir_download=permitir_download,
        carregador_tokenizador=carregador_tokenizador,
        carregador_modelo=carregador_modelo,
    )


def preflight_snapshot_nli_local(configuracao) -> Path:
    """Verifica se o snapshot NLI configurado existe localmente sem realizar download."""
    nome = configuracao.nome_do_modelo_de_inferencia_natural
    revisao = configuracao.revisao_do_modelo_de_inferencia_natural
    diretorio_cache = getattr(configuracao, "diretorio_de_cache_de_modelos", None)
    snapshot = localizar_snapshot_local(nome, revisao, diretorio_cache)
    if snapshot is None:
        cache_info = (
            f" no cache '{diretorio_cache}'"
            if diretorio_cache is not None
            else " no cache local do Hugging Face"
        )
        raise ErroDePreparacaoLocalDoModelo(
            f"Snapshot local do modelo NLI '{nome}' (revisao {revisao}) ausente{cache_info}. "
            f"Execute `{COMANDO_DE_PREPARACAO_LOCAL}` para prepara-lo antes de executar em modo real."
        )
    return snapshot


def construir_verificador_factual(
    configuracao,
    *,
    repositorio_cache_nli: RepositorioDeCacheNliSqlite | None = None,
    ao_consultar_cache: Callable[[str, str], None] | None = None,
):
    """Seleciona explicitamente a estrategia configurada, sem troca silenciosa."""
    if configuracao.modo_de_verificacao_factual == "real":
        estrategia: EstrategiaDeInferencia = construir_estrategia_nli_real(
            configuracao, permitir_download=False
        )
    else:
        estrategia = InferenciaDeterministica()

    if repositorio_cache_nli is not None and getattr(configuracao, "cache_habilitado", True):
        estrategia = EstrategiaDeInferenciaComCache(
            estrategia,
            repositorio_cache_nli,
            modo=configuracao.modo_de_verificacao_factual,
            ao_consultar_cache=ao_consultar_cache,
        )
    return VerificadorFactualPorInferencia(estrategia, configuracao.limiar_de_verificacao_factual)
