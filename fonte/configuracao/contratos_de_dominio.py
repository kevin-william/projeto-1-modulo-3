"""Contratos Pydantic compartilhados pelo dominio de bulas e interacoes medicamentosas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class OrigemDaEvidencia(str, Enum):
    """Identifica a procedencia de cada evidencia consultada pelo agente."""

    ACERVO_INTEGRAL = "acervo_integral"
    AMOSTRA_PORTATIL = "amostra_portatil"
    CATALOGO_SQLITE = "catalogo_sqlite"
    API_EXTERNA_OPENFDA = "api_externa_openfda"
    REGRA_INTERNA = "regra_interna"


class EstadoDaConsulta(str, Enum):
    """Distingue dados encontrados, ausencia confirmada e indisponibilidade tecnica."""

    DADOS_ENCONTRADOS = "dados_encontrados"
    AUSENCIA_DE_DADOS = "ausencia_de_dados"
    INDISPONIVEL = "indisponivel"


class NivelDeGravidade(str, Enum):
    """Classificacao padronizada de gravidade para interacoes medicamentosas."""

    GRAVE = "grave"
    MODERADA = "moderada"
    LEVE = "leve"
    INDETERMINADA = "indeterminada"


class ClassificacaoFactual(str, Enum):
    """Resultado da inferencia de linguagem natural frente as evidencias."""

    SUSTENTACAO = "sustentacao"
    CONTRADICAO = "contradicao"
    NEUTRALIDADE = "neutralidade"
    INDISPONIVEL = "indisponivel"


class IntencaoDaConsulta(str, Enum):
    """Categorias de intencao reconhecidas no fluxo conversacional."""

    INTERACAO_MEDICAMENTOSA = "interacao_medicamentosa"
    POSOLOGIA_E_BULA = "posologia_e_bula"
    ALERTA_REGULATORIO = "alerta_regulatorio"
    CADASTRO_OU_PERFIL = "cadastro_ou_perfil"
    CONSULTA_GERAL = "consulta_geral"


class PapelDaMensagem(str, Enum):
    """Papeis possiveis de uma mensagem trocada na conversa."""

    USUARIO = "usuario"
    ASSISTENTE = "assistente"
    SISTEMA = "sistema"
    FERRAMENTA = "ferramenta"


class MensagemDaConversa(BaseModel):
    """Mensagem neutra de conversa, independente de bibliotecas de orquestracao."""

    papel: PapelDaMensagem
    conteudo: str


class ResumoDeSessao(BaseModel):
    """Metadados seguros de uma sessao persistida para exibicao e ordenacao."""

    identificador_completo: str = Field(..., min_length=1)
    identificador_da_sessao: str = Field(..., min_length=1)
    identificador_do_perfil: str = Field(..., min_length=1)
    modo: str = Field(..., min_length=1)
    quantidade_de_mensagens: int = Field(..., ge=1)
    quantidade_de_turnos: int = Field(..., ge=1)
    ultima_atividade_em: str = ""


class TipoDeMemoria(str, Enum):
    """Tipos de memoria de longo prazo segundo a taxonomia CoALA."""

    SEMANTICA = "semantica"
    EPISODICA = "episodica"
    PROCEDURAL = "procedural"


class RegistroDeMemoria(BaseModel):
    """Fato ou episodio guardado na memoria de longo prazo de um perfil."""

    identificador: str = Field(..., min_length=1)
    identificador_do_perfil: str = Field(..., min_length=1)
    tipo: TipoDeMemoria
    conteudo: str = Field(..., min_length=1)
    origem: str = ""
    ordem_de_confirmacao: int = Field(default=0, ge=0)


class EvidenciaDocumental(BaseModel):
    """Unidade rastreavel de evidencia retornada por uma fonte do sistema."""

    identificador: str = Field(..., min_length=1)
    referencia: str = Field(..., min_length=1)
    trecho_ou_dado: str = Field(..., min_length=1)
    origem: OrigemDaEvidencia


class ResultadoDeConsultaDeFonte(BaseModel):
    """Envelope padronizado para qualquer consulta a fontes estruturadas ou externas."""

    estado: EstadoDaConsulta
    origem: OrigemDaEvidencia
    evidencias: list[EvidenciaDocumental] = Field(default_factory=list)
    mensagem_de_diagnostico: str = ""


class RegistroDeInteracaoMedicamentosa(BaseModel):
    """Representa uma interacao medicamentosa com proveniencia explicita."""

    medicamento_origem: str = Field(..., min_length=1)
    medicamento_destino: str = Field(..., min_length=1)
    nivel_de_gravidade: NivelDeGravidade
    resumo_clinico: str = Field(..., min_length=1)
    origem_da_evidencia: OrigemDaEvidencia
    referencia_da_fonte: str = Field(..., min_length=1)
    trecho_de_sustentacao: str = Field(..., min_length=1)


class AnaliseDeInteracaoEstruturada(BaseModel):
    """Saida JSON estruturada para analise de bulas e interacoes medicamentosas."""

    medicamentos_analisados: list[str] = Field(..., min_length=1)
    nivel_de_gravidade: NivelDeGravidade
    resumo_da_analise: str = Field(..., min_length=1)
    recomendacao_informativa: str = Field(..., min_length=1)
    fontes_citadas: list[str] = Field(default_factory=list)
    limitacoes: str = ""

    @field_validator("medicamentos_analisados")
    @classmethod
    def validar_nomes_de_medicamentos(cls, medicamentos: list[str]) -> list[str]:
        """Garante que nenhum nome de medicamento na lista esteja vazio."""
        nomes_limpos = [nome.strip() for nome in medicamentos if nome.strip()]
        if not nomes_limpos:
            raise ValueError("A lista de medicamentos analisados nao pode estar vazia.")
        return nomes_limpos


class EntidadesExtraidasDaConsulta(BaseModel):
    """Resultado estruturado do reconhecimento de intencao e extracao de entidades."""

    intencao: IntencaoDaConsulta
    medicamentos: list[str] = Field(default_factory=list)
    sintomas: list[str] = Field(default_factory=list)
    alergias: list[str] = Field(default_factory=list)
    perfil_mencionado: str = ""
    subperguntas_decompostas: list[str] = Field(default_factory=list)


class ComparacaoFactualComEvidencia(BaseModel):
    """Classificacao de uma afirmacao frente a um trecho documental."""

    evidencia: EvidenciaDocumental
    classificacao: ClassificacaoFactual
    confianca: float = Field(..., ge=0.0, le=1.0)


class AfirmacaoVerificada(BaseModel):
    """Veredito factual individual de uma afirmacao clinica frente as evidencias."""

    afirmacao: str = Field(..., min_length=1)
    classificacao: ClassificacaoFactual
    confianca: float = Field(..., ge=0.0, le=1.0)
    identificadores_de_evidencia: list[str] = Field(default_factory=list)
    justificativa: str = ""
    comparacoes_relevantes: list[ComparacaoFactualComEvidencia] = Field(default_factory=list)


class ResultadoDeVerificacaoFactual(BaseModel):
    """Resultado consolidado da camada de inferencia de linguagem natural."""

    aprovado: bool
    classificacao_geral: ClassificacaoFactual
    afirmacoes: list[AfirmacaoVerificada] = Field(default_factory=list)
    modelo_utilizado: str = ""
    revisao_do_modelo: str = ""
    motivo_de_limitacao: str = ""


class ResultadoDeCoerenciaLogica(BaseModel):
    """Resultado do guardrail de coerencia logica e autoconsistencia."""

    coerente: bool
    contradicoes_encontradas: list[str] = Field(default_factory=list)
    alerta_clinico_presente: bool = True
    justificativa: str = ""
