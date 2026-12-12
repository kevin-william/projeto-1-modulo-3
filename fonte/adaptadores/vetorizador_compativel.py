"""Vetorizador deterministico compativel com o indice `feature-hashing-bulas-1024d-v1`.

O algoritmo reproduz o gerador de embeddings do projeto anterior (feature hashing
assinado sobre unigramas, radicais farmacologicos, bigramas e 4-gramas de caracteres),
para que consultas gravadas aqui sejam comparaveis com os vetores de `piloto_jev.faiss`.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np
from langchain_core.embeddings import Embeddings

NOME_DO_MODELO_DE_VETORES = "feature-hashing-bulas-1024d-v1"
DIMENSAO_DO_VETOR = 1024

PALAVRAS_SEM_VALOR_SEMANTICO = frozenset(
    {
        "de", "da", "do", "das", "dos", "em", "na", "no", "nas", "nos",
        "um", "uma", "uns", "umas", "para", "por", "com", "sem", "sob",
        "sobre", "entre", "ate", "após", "apos", "que", "se", "ou", "as",
        "os", "ao", "aos", "pelo", "pela", "pelos", "pelas", "este", "esta",
        "estes", "estas", "esse", "essa", "esses", "essas", "isso", "isto",
        "aquele", "aquela", "como", "mais", "menos", "muito", "muita",
        "pode", "podem", "deve", "devem", "ser", "foi", "foram", "sao",
        "estao", "estar", "uso", "usar", "usado", "usada", "item", "vide",
    }
)

# O projeto anterior iterava um conjunto sem ordem definida; quando um termo casa com mais
# de um radical, o radical escolhido dependia dessa ordem. A ordem abaixo foi calibrada
# contra os 4.174 vetores de `piloto_jev.faiss` (paridade exata) e torna a escolha
# deterministica: ordem alfabetica inversa, com `sirolim` antes de `tensirolim`.
RADICAIS_COM_PRECEDENCIA_ESPECIFICA = ("sirolim",)
RADICAIS_FARMACOLOGICOS_DE_PESO_ALTO = RADICAIS_COM_PRECEDENCIA_ESPECIFICA + tuple(
    sorted(
        {
            "interac", "concomitant", "anticoagul", "varfarin", "acetilsalicilic",
            "antiplaquetari", "profilax", "cardiovascular", "diuretic", "hidroclorotiazid",
            "candesartan", "captopril", "enelapril", "angiotensin", "inibidor", "indutor",
            "ciprofloxac", "omeprazol", "clopidogrel", "diazepam", "digoxin", "voriconazol",
            "claritromicin", "metotrexat", "litio", "carbamazepin", "neuroleptic", "arritmi",
            "intervalo", "anlodipin", "ciclosporin", "tensirolim", "clonazepam",
            "amitriptilin", "dissulfiram", "deliri", "eletrochoqu", "secnidazol", "hemorrag",
            "sangrament", "etoricoxib", "etinilestradiol", "anticoncepcional", "galantamin",
            "cetoconazol", "paroxetin", "fluoxetin", "quinidin", "teofilin", "tizanidin",
            "cafein", "probenecid", "laticini", "calcio", "magnesi", "absorc", "depurac",
            "plasmatic", "toxicidad", "contraindic", "potencializ", "eficac", "hipotens",
        },
        reverse=True,
    )
)

PesoDeCaracteristica = tuple[str, float]


def normalizar_texto_para_vetorizacao(texto: str) -> str:
    """Remove acentos, converte para minusculas e mantem apenas letras, digitos e espacos."""
    if not texto:
        return ""
    texto_ascii = (
        unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    )
    texto_alfanumerico = re.sub(r"[^a-z0-9\s]", " ", texto_ascii)
    return re.sub(r"\s+", " ", texto_alfanumerico).strip()


def extrair_termos_relevantes(texto: str) -> list[str]:
    """Extrai termos normalizados com ao menos dois caracteres, sem palavras vazias."""
    termos_brutos = [
        termo for termo in normalizar_texto_para_vetorizacao(texto).split(" ") if len(termo) >= 2
    ]
    return [termo for termo in termos_brutos if termo not in PALAVRAS_SEM_VALOR_SEMANTICO]


def localizar_radical_farmacologico(termo: str) -> str | None:
    """Retorna o primeiro radical farmacologico (em ordem alfabetica) presente no termo."""
    for radical in RADICAIS_FARMACOLOGICOS_DE_PESO_ALTO:
        if termo.startswith(radical[:6]) or radical in termo:
            return radical
    return None


def extrair_caracteristicas_ponderadas(texto: str) -> list[PesoDeCaracteristica]:
    """Gera caracteristicas ponderadas: unigramas, radicais, bigramas e 4-gramas."""
    termos = extrair_termos_relevantes(texto)
    caracteristicas: list[PesoDeCaracteristica] = []

    for posicao, termo in enumerate(termos):
        peso_base = 1.5
        radical = localizar_radical_farmacologico(termo)
        if radical is not None:
            peso_base = 3.5
            caracteristicas.append((f"rad:{radical[:7]}", 3.0))

        caracteristicas.append((f"uni:{termo}", peso_base))
        if len(termo) >= 6:
            caracteristicas.append((f"stem6:{termo[:6]}", peso_base * 0.8))

        if posicao < len(termos) - 1:
            caracteristicas.append((f"bi:{termo}_{termos[posicao + 1]}", 2.0))

        if len(termo) >= 5:
            for inicio in range(len(termo) - 3):
                caracteristicas.append((f"c4:{termo[inicio:inicio + 4]}", 0.35))

    return caracteristicas


def gerar_vetor_normalizado(texto: str) -> np.ndarray:
    """Gera vetor float32 de 1024 dimensoes com norma L2 unitaria para o texto."""
    vetor = np.zeros(DIMENSAO_DO_VETOR, dtype=np.float32)
    caracteristicas = extrair_caracteristicas_ponderadas(texto)
    if not caracteristicas:
        vetor[0] = 1.0
        return vetor

    for nome, peso in caracteristicas:
        resumo = hashlib.md5(nome.encode("utf-8"), usedforsecurity=False).digest()
        primeira_posicao = int.from_bytes(resumo[0:2], "little") % DIMENSAO_DO_VETOR
        primeiro_sinal = 1.0 if (resumo[2] & 1) == 0 else -1.0
        segunda_posicao = int.from_bytes(resumo[4:6], "little") % DIMENSAO_DO_VETOR
        segundo_sinal = 1.0 if (resumo[6] & 1) == 0 else -1.0

        vetor[primeira_posicao] += primeiro_sinal * peso
        vetor[segunda_posicao] += segundo_sinal * (peso * 0.5)

    norma = float(np.linalg.norm(vetor))
    if norma > 1e-8:
        vetor = vetor / norma
    else:
        vetor[0] = 1.0
    return np.ascontiguousarray(vetor, dtype=np.float32)


class VetorizadorCompativelComBulas(Embeddings):
    """Embeddings deterministicos compativeis com o indice FAISS de bulas existente."""

    nome_do_modelo: str = NOME_DO_MODELO_DE_VETORES
    dimensao: int = DIMENSAO_DO_VETOR

    def gerar_matriz_de_vetores(self, textos: list[str]) -> np.ndarray:
        """Gera matriz (quantidade, 1024) float32 contigua, pronta para o FAISS."""
        if not textos:
            return np.zeros((0, DIMENSAO_DO_VETOR), dtype=np.float32)
        matriz = np.vstack([gerar_vetor_normalizado(texto) for texto in textos])
        return np.ascontiguousarray(matriz, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vetoriza documentos conforme a interface `Embeddings` do LangChain."""
        return self.gerar_matriz_de_vetores(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        """Vetoriza uma consulta conforme a interface `Embeddings` do LangChain."""
        return gerar_vetor_normalizado(text).tolist()
