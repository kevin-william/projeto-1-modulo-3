"""Reconhecimento deterministico e extensivel de entidades declaradas."""
import re
import unicodedata
from fonte.configuracao.contratos_de_dominio import EntidadesExtraidasDaConsulta, IntencaoDaConsulta

MEDICAMENTOS = ("varfarina", "ibuprofeno", "dipirona", "paracetamol", "omeprazol", "clopidogrel", "losartana", "etoricoxibe", "desloratadina", "acido acetilsalicilico")
SINTOMAS = ("dor", "febre", "nausea", "sangramento", "tontura", "vomito")


def normalizar(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()


def consulta_exclusiva_de_medicamentos_cadastrados(consulta: str) -> bool:
    """Reconhece apenas formas fechadas, sem classificar perguntas clinicas mistas."""
    texto = " ".join(normalizar(consulta).strip().rstrip("?!.").split())
    padrao = (
        r"(?:quais (?:sao )?|listar? |liste |mostre |mostrar? |"
        r"quero (?:ver|saber) |qual (?:e )?)"
        r"(?:(?:os |as )?meus |(?:os |as )?do meu perfil )"
        r"(?:medicamentos|remedios)"
        r"(?: (?:cadastrados|registrados|no cadastro|do perfil|no perfil))?"
        r"(?: e (?:as |suas |as suas )?posologias)?"
    )
    return re.fullmatch(padrao, texto) is not None


def consulta_interacao_dos_medicamentos_do_perfil(consulta: str) -> bool:
    """Identifica a referência contextual a interações entre medicamentos."""
    texto = " ".join(normalizar(consulta).split()).rstrip("?!.")
    referencia = r"(?:interac(?:ao|oes)|interagem) entre (?:eles|elas|si)"
    if not re.search(rf"\b{referencia}\b", texto):
        return False
    if re.search(r"\b(?:medicamentos|remedios) (?:cadastrados|registrados|no cadastro|do perfil|no perfil)\b", texto):
        return True
    return bool(re.fullmatch(
        rf"(?:(?:ha|existe)(?: alguma)? |qual (?:e )?a |quais (?:sao )?as )?{referencia}",
        texto,
    ))


class ReconhecedorDeIntencao:
    def reconhecer(self, consulta: str) -> EntidadesExtraidasDaConsulta:
        texto = normalizar(consulta)
        medicamentos = [nome for nome in MEDICAMENTOS if re.search(r"\b" + re.escape(nome) + r"\b", texto)]
        sintomas = [nome for nome in SINTOMAS if re.search(r"\b" + nome + r"\b", texto)]
        alergias = []
        for trecho in re.findall(r"(?:alergi[aco]+|alergia)\s+(?:a|ao|à)\s+([^,.!?;]+)", texto):
            alergias.extend(nome for nome in MEDICAMENTOS if re.search(r"\b" + re.escape(nome) + r"\b", trecho))
            if not any(nome in trecho for nome in MEDICAMENTOS):
                alergias.append(re.split(r"\s+e\s+|\s+mas\s+", trecho)[0].strip())
        if any(p in texto for p in ("interacao", "interage", "junto", "misturar")):
            intencao = IntencaoDaConsulta.INTERACAO_MEDICAMENTOSA
        elif any(p in texto for p in ("dose", "posologia", "bula")):
            intencao = IntencaoDaConsulta.POSOLOGIA_E_BULA
        elif any(p in texto for p in ("alerta", "recolhimento")):
            intencao = IntencaoDaConsulta.ALERTA_REGULATORIO
        elif any(p in texto for p in ("alergi", "meu perfil", "tenho")):
            intencao = IntencaoDaConsulta.CADASTRO_OU_PERFIL
        else:
            intencao = IntencaoDaConsulta.CONSULTA_GERAL
        partes = [parte.strip() for parte in re.split(r"(?<=\?)\s*|\s+e\s+(?=(?:qual|como|posso|quais|existe|ha)\b)", consulta, flags=re.I) if parte.strip()]
        return EntidadesExtraidasDaConsulta(intencao=intencao, medicamentos=medicamentos, sintomas=sintomas, alergias=alergias, perfil_mencionado="proprio" if re.search(r"\b(eu|meu|minha)\b", texto) else "", subperguntas_decompostas=partes if len(partes) > 1 else [])
