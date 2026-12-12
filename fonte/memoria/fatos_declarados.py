"""Extrai fatos explicitamente declarados do vocabulario da memoria CoALA."""

import re

from fonte.memoria.reconhecedor_de_intencao import MEDICAMENTOS, SINTOMAS, normalizar

PADROES_DE_DECLARACAO = (
    (
        "alergia",
        re.compile(
            r"^(?:eu\s+)?(?P<negacao>nao\s+)?"
            r"(?:tenho\s+(?:mais\s+)?alergia|sou\s+alergic[ao])\s+(?:a|ao)\s+"
        ),
        MEDICAMENTOS,
        "Alergia declarada",
        "Alergia negada",
    ),
    (
        "uso",
        re.compile(r"^(?:eu\s+)?(?P<negacao>nao\s+|parei de\s+)?(?:uso|tomo|usar|tomar)\s+(?:mais\s+)?"),
        MEDICAMENTOS,
        "Uso declarado",
        "Uso negado",
    ),
    (
        "sintoma",
        re.compile(r"^(?:eu\s+)?(?P<negacao>nao\s+)?(?:tenho|sinto|estou com)\s+(?:mais\s+)?"),
        SINTOMAS,
        "Sintoma declarado",
        "Sintoma negado",
    ),
)
SEPARADOR_DE_DECLARACOES = re.compile(
    r"\s+(?:mas|porem)\s+|(?:,\s*|\s+e\s+)"
    r"(?=(?:eu\s+)?(?:nao\s+|parei de\s+)?(?:uso|tomo|tenho|sinto|sou|posso|quero)\b)"
)
MARCADORES_DE_INCERTEZA = re.compile(r"\b(?:ou|talvez|possivelmente|se|acho|parece)\b")


def identificar_assuntos(complemento: str, vocabulario: tuple[str, ...]) -> list[str]:
    padrao = re.compile(r"(" + "|".join(map(re.escape, vocabulario)) + r")\b")
    assuntos = []
    while correspondencia := padrao.match(complemento):
        assuntos.append(correspondencia[1])
        separador = re.match(r"\s*(?:,\s*|e\s+)", complemento[correspondencia.end():])
        if separador is None:
            break
        complemento = complemento[correspondencia.end() + separador.end():]
    return assuntos


def extrair_fatos_declarados(consulta: str) -> dict[str, str]:
    """Devolve a versao atual de cada fato explicitamente afirmado ou negado no turno."""
    fatos: dict[str, str] = {}
    for frase in re.findall(r"[^.!?;\n]+[.!?;\n]?", normalizar(consulta)):
        if frase.endswith("?"):
            continue
        for oracao in SEPARADOR_DE_DECLARACOES.split(frase.strip()):
            if MARCADORES_DE_INCERTEZA.search(oracao):
                continue
            for tipo, padrao, vocabulario, afirmacao, negacao in PADROES_DE_DECLARACAO:
                declaracao = padrao.match(oracao)
                if declaracao is None:
                    continue
                complemento = oracao[declaracao.end():]
                rotulo = negacao if declaracao["negacao"] else afirmacao
                for assunto in identificar_assuntos(complemento, vocabulario):
                    fatos[f"fato:{tipo}:{assunto}"] = f"{rotulo}: {assunto}."
                break
    return fatos
