"""Contratos Pydantic compartilhados pelo dominio de bulas e interacoes medicamentosas."""

from __future__ import annotations

from enum import Enum

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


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


class DiagnosticoDaConsulta(str, Enum):
    ESCOPO_NAO_RESOLVIDO = "escopo_nao_resolvido"
    MEDICAMENTO_AUSENTE = "medicamento_ausente"
    SEM_TRECHO_PERTINENTE = "sem_trecho_pertinente"
    SEM_TRECHO_DO_PAR = "sem_trecho_do_par"
    CONSULTA_REUTILIZADA = "consulta_reutilizada"
    LIMITE_DE_CONSULTAS = "limite_de_consultas"
    FORA_DO_ESCOPO = "fora_do_escopo"
    EVIDENCIA_QUARENTENADA = "evidencia_quarentenada"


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


class EstadoDaRevisao(str, Enum):
    SEM_REVISAO_HUMANA = "sem_revisao_humana"
    AGUARDANDO = "aguardando"
    APROVADA = "aprovada"
    REJEITADA = "rejeitada"
    EDITADA = "editada"


class DecisaoDeRevisao(BaseModel):
    acao: Literal["aprovar", "rejeitar", "editar"]
    revisor: str = Field(min_length=1, max_length=100)
    justificativa: str = Field(min_length=1, max_length=1000)
    texto_editado: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def validar_campos(self):
        if not self.revisor.strip() or not self.justificativa.strip():
            raise ValueError("Revisor e justificativa são obrigatórios.")
        if self.acao == "editar" and not self.texto_editado.strip():
            raise ValueError("Informe o conteúdo revisado.")
        return self


class RevisaoPendente(BaseModel):
    identificador: str
    turno: str
    proposta: str
    motivo: str
    referencias: list[str]


class RespostaDaConsulta(BaseModel):
    """Saída pública do turno, com referências das evidências selecionadas."""

    texto: str
    referencias: list[str] = Field(default_factory=list)
    limitacoes: list[str] = Field(default_factory=list)
    verificada: bool | None = None
    estado_da_revisao: EstadoDaRevisao = EstadoDaRevisao.SEM_REVISAO_HUMANA
    revisao_pendente: RevisaoPendente | None = None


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
    codigo_de_diagnostico: DiagnosticoDaConsulta | None = None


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
    melhor_comparacao_sem_sustentacao: ComparacaoFactualComEvidencia | None = None
    limiar_de_verificacao: float | None = Field(default=None, ge=0.0, le=1.0)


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


class EstadoDeInformacaoDeclarada(str, Enum):
    """Distingue informacao declarada de ausencia de informacao no perfil sintetico."""

    INFORMADO = "informado"
    AUSENTE = "ausente"


class EstadoDaLeituraDePerfil(str, Enum):
    """Distingue leitura bem-sucedida, perfil inexistente e falha tecnica de acesso."""

    ENCONTRADO = "encontrado"
    INEXISTENTE = "inexistente"
    ERRO_DE_ACESSO = "erro_de_acesso"


class CampoDeclaradoDoPerfil(BaseModel):
    """Campo textual declarado no perfil sintetico, preservando valor original e ausencia."""

    estado: EstadoDeInformacaoDeclarada
    valor: str = ""
    valor_original: str = ""
    texto_padrao_legado: bool = False


class StatusDeIdentificacaoDeMedicamento(str, Enum):
    """Estados possiveis da conciliacao rastreavel de um nome do catalogo de selecao."""

    PENDENTE = "pendente"
    IDENTIFICADO = "identificado"
    AMBIGUO = "ambiguo"
    SEM_CORRESPONDENCIA = "sem_correspondencia"
    DESATUALIZADO = "desatualizado"


class MedicamentoDeclaradoDoPerfil(BaseModel):
    """Medicamento associado a um perfil sintetico com posologia e proveniencia declarada."""

    nome_do_medicamento: str = Field(..., min_length=1)
    posologia_informada: CampoDeclaradoDoPerfil
    proveniencia: str = "cadastro_sintetico_declarado"
    origem_do_catalogo: str = ""
    status_identificacao: StatusDeIdentificacaoDeMedicamento = (
        StatusDeIdentificacaoDeMedicamento.PENDENTE
    )
    fonte_identificacao: str = ""
    identificador_externo: str = ""
    data_referencia_identificacao: str = ""
    situacao_regulatoria: str = ""
    ingredientes_comprovados: list[str] = Field(default_factory=list)


class ContextoDeclaradoDoPerfil(BaseModel):
    """Leitura estruturada e consistente dos dados declarados de um perfil sintetico."""

    identificador_do_perfil: str = Field(..., min_length=1)
    nome_sintetico: str = Field(..., min_length=1)
    alergias: CampoDeclaradoDoPerfil
    condicoes: CampoDeclaradoDoPerfil
    medicamentos: list[MedicamentoDeclaradoDoPerfil] = Field(default_factory=list)
    estado_dos_medicamentos: EstadoDeInformacaoDeclarada = EstadoDeInformacaoDeclarada.AUSENTE
    proveniencia: str = "cadastro_sintetico_declarado"


class ResultadoDeLeituraDePerfil(BaseModel):
    """Envelope explicito para leitura de perfil sintetico por identificador."""

    estado: EstadoDaLeituraDePerfil
    identificador_do_perfil: str
    perfil: ContextoDeclaradoDoPerfil | None = None
    mensagem_de_diagnostico: str = ""


class SnapshotDeFonteDeMedicamentos(BaseModel):
    """Metadados de um snapshot offline autorizado de fonte sanitaria oficial."""

    identificador: int | None = None
    fonte: str = Field(..., min_length=1)
    url_origem: str = ""
    versao_ou_data: str = Field(..., min_length=1)
    sha256_arquivo: str = Field(..., min_length=1)
    quantidade_registros: int = Field(default=0, ge=0)
    ativo: bool = False
    importado_em: str = ""


class RegistroDeFonteDeMedicamento(BaseModel):
    """Registro regulatorio de produto/apresentacao importado de um snapshot oficial."""

    identificador: int | None = None
    id_snapshot: int
    fonte: str = Field(..., min_length=1)
    numero_registro_produto: str = Field(..., min_length=1)
    numero_processo: str = ""
    nome_produto: str = Field(..., min_length=1)
    nome_produto_normalizado: str = Field(..., min_length=1)
    tipo_produto: str = ""
    categoria_regulatoria: str = ""
    classe_terapeutica: str = ""
    empresa_detentora: str = ""
    situacao_registro: str = ""
    data_vencimento_registro: str = ""
    apresentacao: str = ""
    ingredientes: list[str] = Field(default_factory=list)


class VinculoDeConciliacaoDeMedicamento(BaseModel):
    """Estado vigente de identificacao regulatoria de um nome do catalogo de selecao."""

    nome_do_medicamento: str = Field(..., min_length=1)
    status_identificacao: StatusDeIdentificacaoDeMedicamento
    id_registro_fonte: int | None = None
    id_snapshot: int | None = None
    fonte: str = ""
    identificador_externo: str = ""
    versao_ou_hash: str = ""
    data_referencia: str = ""
    situacao_regulatoria: str = ""
    metodo: str = ""
    evidencia_json: str = "{}"
    revisor_humano: str = ""
    atualizado_em: str = ""


class DecisaoDeConciliacaoDeMedicamento(BaseModel):
    """Evento imutavel no historico de decisoes de conciliacao ou revisao humana."""

    identificador: int | None = None
    nome_do_medicamento: str = Field(..., min_length=1)
    status_anterior: str = ""
    status_novo: StatusDeIdentificacaoDeMedicamento
    id_registro_fonte: int | None = None
    id_snapshot: int | None = None
    metodo: str = Field(..., min_length=1)
    decisao: str = Field(..., min_length=1)
    evidencia_json: str = "{}"
    revisor_humano: str = ""
    justificativa: str = ""
    registrado_em: str = ""
