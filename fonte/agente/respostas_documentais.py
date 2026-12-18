"""Redação conservadora a partir de registros e trechos já selecionados."""

from collections.abc import Sequence
import json
from pathlib import Path
import re
import unicodedata

from fonte.configuracao.contratos_de_dominio import EvidenciaDocumental, NivelDeGravidade, OrigemDaEvidencia
from fonte.ferramentas.escopo_de_evidencias import _menciona_algum_nome, _termos_para_interacao

_PADRAO_PEDIDO_ORIGEM = re.compile(
    r"\b(?:"
    r"(?:cite|citar|indique|indicar|informe|informar|mostre|mostrar|aponte|apontar|liste|listar)"
    r"\s+(?:a|as|o|os)?\s*(?:origem|origens|fonte|fontes|referencia|referencias|proveniencia)\b"
    r"|qual\s+(?:e\s+)?a\s+(?:origem|fonte)\s+d(?:os|as|o|a)\s+(?:trechos?|evidencias?|bulas?|dados)\b"
    r"|de\s+onde\s+(?:vieram|vem|foram\s+retirados?)\s+(?:os|as)\s+(?:trechos?|evidencias?|informacoes)\b"
    r"|com\s+(?:a\s+)?(?:origem|fonte|referencia)\s+d(?:os|as)\s+(?:trechos?|evidencias?)\b"
    r")"
)
_PADRAO_CAMINHO_LOCAL = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s|]+|/(?:home|users|var|tmp|opt|mnt|workspace)[^\s|]+)"
)


def _normalizar_sem_acento(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().casefold()


def solicitou_origem_dos_trechos(consulta: str) -> bool:
    """Identifica pedidos explícitos de citação da origem ou fonte dos trechos."""
    normalizada = " ".join(_normalizar_sem_acento(consulta).split())
    return bool(_PADRAO_PEDIDO_ORIGEM.search(normalizada))


def _sanitizar_referencia(referencia: str) -> str:
    texto = " ".join(referencia.split())
    return _PADRAO_CAMINHO_LOCAL.sub(lambda m: Path(m.group(0)).name, texto)


_PADRAO_MARCADOR_PROVENIENCIA = re.compile(
    r"\b(?:"
    r"faiss|openfda|sqlite|acervo\s+integral|amostra\s+portatil|arquivos?|id_bula"
    r"|origem\s+d(?:os|as)\s+trechos?"
    r"|os\s+trechos?\s+(?:vem|vieram|foram)"
    r"|nao\s+(?:retornou|encontrou)\s+registro"
    r"|fontes?\s*:|referencias?\s*:"
    r")"
)
_PADRAO_CONTEUDO_CLINICO = re.compile(
    r"\b(?:"
    r"\d+\s*(?:mg|mcg|ml|g|ui|%)"
    r"|doses?|posologia|inr|protrombina|sangramento|hemorragi\w*|contraindicad\w*"
    r"|interac(?:ao|oes)|interage\w*|aumenta\w*|reduz\w*|diminui\w*|monitor\w*"
    r"|risco\w*|segur\w*|pode\s+tomar|nao\s+deve|reac(?:ao|oes)|efeito\w*"
    r"|toxici\w*|insuficiencia|alergi\w*|administrac(?:ao|oes)|tratamento"
    r"|clinic[oa]s?|grave|moderad\w*|leve"
    r")\b"
)


def eh_frase_puramente_de_proveniencia_ou_busca(frase: str) -> bool:
    """Identifica de forma conservadora frases apenas de origem/arquivos/status de busca."""
    normalizada = " ".join(_normalizar_sem_acento(frase).split())
    if not normalizada or _PADRAO_CONTEUDO_CLINICO.search(normalizada):
        return False
    return bool(_PADRAO_MARCADOR_PROVENIENCIA.search(normalizada))


def formatar_bloco_de_proveniencia(evidencias: Sequence[EvidenciaDocumental]) -> str:
    """Formata de forma determinística e sanitizada a origem das evidências."""
    referencias: list[str] = []
    for evidencia in evidencias:
        ref = _sanitizar_referencia(evidencia.referencia)
        if ref and ref not in referencias:
            referencias.append(ref)
    if not referencias:
        return ""
    linhas = ["Origem dos trechos encontrados:"]
    linhas.extend(f"- {ref}" for ref in referencias)
    return "\n".join(linhas)


def redigir_interacao_do_catalogo(evidencias: list[EvidenciaDocumental]) -> str | None:
    """Separa o padrão afirmativo de dois efeitos do resumo do catálogo."""
    if len(evidencias) != 1:
        return None
    try:
        registro = json.loads(evidencias[0].trecho_ou_dado)
    except (ValueError, TypeError):
        return None
    if not isinstance(registro, dict):
        return None
    origem = registro.get("medicamento_origem")
    destino = registro.get("medicamento_destino")
    gravidade = registro.get("nivel_de_gravidade")
    resumo = registro.get("resumo_clinico")
    if not all(isinstance(campo, str) and campo.strip() for campo in (origem, destino, gravidade, resumo)):
        return None
    if gravidade not in {nivel.value for nivel in NivelDeGravidade}:
        return None
    efeitos = re.fullmatch(
        r"(O uso concomitante de [^.!?;]+?) aumenta (o risco de [^.!?;]+?) e potencializa (o efeito [^.!?;]+)\.",
        resumo.strip(),
    )
    if not efeitos or efeitos[1].endswith((" nao", " não")):
        return None
    sujeito, primeiro, segundo = efeitos.groups()
    return (
        f"A interação entre {origem} e {destino} está registrada no banco com gravidade classificada como {gravidade}. "
        f"{sujeito} aumenta {primeiro}. {sujeito} potencializa {segundo}."
    )


def selecionar_frase_da_bula(
    evidencias: list[EvidenciaDocumental], medicamento: str,
) -> str | None:
    """Seleciona uma frase inteira que menciona o medicamento e preserva o contexto."""
    termos = _termos_para_interacao(medicamento)
    for item in evidencias:
        if item.origem not in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL):
            continue
        texto = " ".join(item.trecho_ou_dado.split())
        for frase in re.split(r"(?<=[.!?])\s+", texto):
            if (
                35 <= len(frase) <= 360 and frase[0].isupper() and frase.endswith(".")
                and ";" not in frase and _menciona_algum_nome(frase, termos)
            ):
                return frase
    return None
