"""Cache persistente de Nivel 3 para analises documentais estruturadas e verificadas (T10)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from fonte.configuracao.contratos_de_dominio import (
    EntidadesExtraidasDaConsulta,
    NivelDeGravidade,
    OrigemDaEvidencia,
)
from fonte.ferramentas.ferramentas_fixas import normalizar_texto_de_medicamento
from fonte.memoria.fatos_declarados import extrair_fatos_declarados
from fonte.memoria.reconhecedor_de_intencao import normalizar
from fonte.cache.limite_compartilhado import aplicar_limite_compartilhado

RelogioUtc = Callable[[], datetime]
EscopoDeAnaliseDocumental = Literal["interacao_par_simetrica", "consulta_direcional_bula"]
ProvenienciaDocumental = Literal["documental_isolado_v1", "bula_faiss_isolada_v1"]

PADROES_DEPENDENCIA_PESSOAL: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:meu|minha|meus|minhas|eu\s+posso|posso\s+tomar|tenho\s+alergia)\b", re.IGNORECASE),
    re.compile(r"\b(?:seu\s+perfil|sua\s+alergia|voce\s+declarou|historico\s+do\s+paciente)\b", re.IGNORECASE),
    re.compile(r"\b(?:ana\s+sintetica|carlos\s+sintetico|cpf)\b", re.IGNORECASE),
)

def _agora_utc_padrao() -> datetime:
    return datetime.now(timezone.utc)


class EvidenciaDocumentalCacheada(BaseModel):
    """Evidencia documental com direcao explicita (origem -> destino) e validade propria."""

    identificador: str = Field(..., min_length=1)
    referencia: str = Field(..., min_length=1)
    trecho_ou_dado: str = Field(..., min_length=1)
    origem: OrigemDaEvidencia
    medicamento_origem: str = Field(..., min_length=1)
    medicamento_destino: str = Field(..., min_length=1)
    obtido_em_utc: str = Field(
        default_factory=lambda: _agora_utc_padrao().isoformat()
    )
    expira_em_utc: str | None = None


class VersoesDeProcessamento(BaseModel):
    """Versoes de modo, prompt, regras, modelo e verificador que determinam validade."""

    modo_de_execucao: Literal["real", "simulado"]
    versao_do_prompt: str = "ptcf-v1"
    versao_das_regras: str = "regras-v1"
    versao_do_verificador: str = "nli-v1"
    modelo_utilizado: str = ""
    revisao_do_modelo: str = ""
    sha256_manifesto_faiss: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    versao_da_busca_faiss: str | None = None


class AnaliseDocumentalVerificada(BaseModel):
    """Contrato estruturado de analise documental reutilizavel (nunca texto livre pessoal)."""

    escopo: EscopoDeAnaliseDocumental
    medicamento_origem: str = Field(..., min_length=1)
    medicamento_destino: str = Field(..., min_length=1)
    simetrica: bool
    nivel_de_gravidade: NivelDeGravidade = NivelDeGravidade.INDETERMINADA
    resumo_documental: str = Field(..., min_length=1)
    recomendacao_informativa: str = ""
    evidencias: list[EvidenciaDocumentalCacheada] = Field(..., min_length=1)
    versoes: VersoesDeProcessamento
    verificacao_factual_aprovada: bool = False
    coerencia_aprovada: bool = False
    independente_de_perfil: bool = False
    proveniencia: ProvenienciaDocumental | None = None
    obtido_em_utc: str = Field(
        default_factory=lambda: _agora_utc_padrao().isoformat()
    )
    expira_em_utc: str | None = None


@dataclass(frozen=True)
class EscopoDeConsultaDocumental:
    """Identificacao segura de consulta documental elegivel para o Nivel 3."""

    escopo: EscopoDeAnaliseDocumental
    medicamento_origem: str
    medicamento_destino: str
    simetrica: bool


def extrair_escopo_documental_da_consulta(
    consulta: str,
    entidades: EntidadesExtraidasDaConsulta,
) -> EscopoDeConsultaDocumental | None:
    """Reconhece apenas consultas documentais puras (independentes de perfil e historico)."""
    if extrair_fatos_declarados(consulta):
        return None
    if any(padrao.search(consulta) for padrao in PADROES_DEPENDENCIA_PESSOAL):
        return None

    nomes = {" ".join(normalizar(nome).split()) for nome in entidades.medicamentos}
    nomes.discard("")
    if len(nomes) != 2:
        return None

    alternativa = "|".join(re.escape(nome) for nome in sorted(nomes))
    nome = f"({alternativa})"
    texto = " ".join(normalizar(consulta).split()).removesuffix("?").removesuffix(".")
    direcional = re.fullmatch(
        rf"(?:o que )?(?:a )?bula d[aeo] {nome} (?:diz|fala|menciona|indica|informa) sobre {nome}",
        texto,
    ) or re.fullmatch(rf"o que diz a bula sobre (?:a )?interacao de {nome} com {nome}", texto)
    if direcional:
        origem, destino = map(normalizar_texto_de_medicamento, direcional.groups())
        if origem != destino:
            return EscopoDeConsultaDocumental("consulta_direcional_bula", origem, destino, False)
        return None
    simetrica = re.fullmatch(
        rf"(?:(?:qual (?:e )?a|ha|existe) )?interacao (?:entre|de) {nome} (?:e|com) {nome}",
        texto,
    )
    if not simetrica:
        return None
    origem, destino = sorted(map(normalizar_texto_de_medicamento, simetrica.groups()))
    return EscopoDeConsultaDocumental("interacao_par_simetrica", origem, destino, True) if origem != destino else None


def gerar_chave_analise_documental(
    *,
    escopo: EscopoDeAnaliseDocumental,
    medicamento_origem: str,
    medicamento_destino: str,
    simetrica: bool,
    versoes: VersoesDeProcessamento,
    proveniencia: ProvenienciaDocumental | None = None,
) -> str:
    """Gera chave SHA-256: ordenada para pares simetricos, direcional para consultas direcionais."""
    origem_norm = normalizar_texto_de_medicamento(medicamento_origem)
    destino_norm = normalizar_texto_de_medicamento(medicamento_destino)
    if simetrica:
        ordenados = sorted([origem_norm, destino_norm])
        identificador_par = f"par::{ordenados[0]}::{ordenados[1]}"
    else:
        identificador_par = f"dir::{origem_norm}->{destino_norm}"

    carga = json.dumps(
        {
            "escopo": escopo,
            "par": identificador_par,
            "simetrica": simetrica,
            "versoes": versoes.model_dump(mode="json", exclude_none=True),
            **({"proveniencia": proveniencia} if proveniencia else {}),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(carga.encode("utf-8")).hexdigest()


def validar_elegibilidade_para_cache(
    analise: AnaliseDocumentalVerificada,
) -> tuple[bool, str]:
    """Garante que apenas analises completas, verificadas e independentes de perfil sejam cacheadas."""
    if not analise.independente_de_perfil:
        return False, "Analise depende de dados do perfil ou historico."
    if not analise.verificacao_factual_aprovada or not analise.coerencia_aprovada:
        return False, "Analise nao aprovada na verificacao factual ou de coerencia."
    if not analise.evidencias:
        return False, "Analise sem evidencias documentais."
    if analise.resumo_documental.strip().startswith("Limitação:"):
        return False, "Analise limitada nao pode ser persistida como aprovada."
    if analise.escopo == "interacao_par_simetrica" and not analise.simetrica:
        return False, "Escopo simetrico exige simetrica=True."
    if analise.escopo == "consulta_direcional_bula" and analise.simetrica:
        return False, "Escopo direcional exige simetrica=False."
    if analise.proveniencia == "bula_faiss_isolada_v1" and (
        analise.escopo != "consulta_direcional_bula"
        or not analise.versoes.sha256_manifesto_faiss
        or any(item.origem not in (OrigemDaEvidencia.AMOSTRA_PORTATIL, OrigemDaEvidencia.ACERVO_INTEGRAL)
               for item in analise.evidencias)
    ):
        return False, "O piloto exige bula direcional de um manifesto FAISS validado."

    texto_verificacao = f"{analise.resumo_documental} {analise.recomendacao_informativa}"
    if any(padrao.search(texto_verificacao) for padrao in PADROES_DEPENDENCIA_PESSOAL):
        return False, "Resumo contem indicios de personalizacao por perfil."

    return True, ""


def _calcular_expiracao_efetiva(
    analise: AnaliseDocumentalVerificada,
    ttl_openfda_horas: float,
) -> tuple[AnaliseDocumentalVerificada, datetime | None]:
    """Aplica TTL (24h padrao) para openFDA e retorna a menor expiracao entre todas as evidencias."""
    evidencias_atualizadas: list[EvidenciaDocumentalCacheada] = []
    expiracoes: list[datetime] = []

    for evidencia in analise.evidencias:
        expira_iso = evidencia.expira_em_utc
        if expira_iso is None and evidencia.origem == OrigemDaEvidencia.API_EXTERNA_OPENFDA:
            obtido = datetime.fromisoformat(evidencia.obtido_em_utc)
            expira_dt = obtido + timedelta(hours=ttl_openfda_horas)
            expira_iso = expira_dt.isoformat()
            evidencia = evidencia.model_copy(update={"expira_em_utc": expira_iso})
        if expira_iso is not None:
            expiracoes.append(datetime.fromisoformat(expira_iso))
        evidencias_atualizadas.append(evidencia)

    if analise.expira_em_utc is not None:
        expiracoes.append(datetime.fromisoformat(analise.expira_em_utc))

    menor_expiracao = min(expiracoes) if expiracoes else None
    atualizada = analise.model_copy(
        update={
            "evidencias": evidencias_atualizadas,
            "expira_em_utc": menor_expiracao.isoformat() if menor_expiracao else None,
        }
    )
    return atualizada, menor_expiracao


class RepositorioDeAnalisesVerificadasSqlite:
    """Persiste e recupera analises documentais verificadas com expiracao multi-fonte e limite."""

    def __init__(
        self,
        caminho_do_banco: str | Path,
        *,
        ttl_openfda_horas: float = 24.0,
        limite_bytes: int = 500 * 1024 * 1024,
        relogio_utc: RelogioUtc = _agora_utc_padrao,
        tempo_de_espera_sqlite: float = 30.0,
    ) -> None:
        if ttl_openfda_horas <= 0:
            raise ValueError("ttl_openfda_horas deve ser positivo.")
        if limite_bytes <= 0:
            raise ValueError("limite_bytes deve ser positivo.")
        self.caminho_do_banco = Path(caminho_do_banco)
        self.caminho_do_banco.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_openfda_horas = ttl_openfda_horas
        self.limite_bytes = limite_bytes
        self._relogio_utc = relogio_utc
        self._tempo_de_espera_sqlite = tempo_de_espera_sqlite
        self._inicializar_tabela()

    def _conectar(self) -> sqlite3.Connection:
        return sqlite3.connect(self.caminho_do_banco, timeout=self._tempo_de_espera_sqlite)

    def _inicializar_tabela(self) -> None:
        with closing(self._conectar()) as conexao, conexao:
            conexao.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache_analises_verificadas (
                    chave TEXT PRIMARY KEY,
                    escopo TEXT NOT NULL,
                    modo TEXT NOT NULL,
                    carga_json TEXT NOT NULL,
                    criado_em_utc TEXT NOT NULL,
                    expira_em_utc TEXT,
                    ultimo_acesso_em_utc TEXT NOT NULL,
                    tamanho_bytes INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cache_analises_expira
                    ON cache_analises_verificadas (expira_em_utc);
                CREATE INDEX IF NOT EXISTS idx_cache_analises_acesso
                    ON cache_analises_verificadas (ultimo_acesso_em_utc);
                """
            )

    def registrar(self, analise: AnaliseDocumentalVerificada) -> bool:
        """Persiste apenas analises aprovadas, independentes de perfil e ainda validas."""
        elegivel, _ = validar_elegibilidade_para_cache(analise)
        if not elegivel:
            return False

        analise_normalizada, menor_expiracao = _calcular_expiracao_efetiva(
            analise, self.ttl_openfda_horas
        )
        agora = self._relogio_utc()
        if menor_expiracao is not None and menor_expiracao <= agora:
            return False

        chave = gerar_chave_analise_documental(
            escopo=analise_normalizada.escopo,
            medicamento_origem=analise_normalizada.medicamento_origem,
            medicamento_destino=analise_normalizada.medicamento_destino,
            simetrica=analise_normalizada.simetrica,
            versoes=analise_normalizada.versoes,
            proveniencia=analise_normalizada.proveniencia,
        )
        carga_json = analise_normalizada.model_dump_json()
        agora_iso = agora.isoformat()
        expira_iso = menor_expiracao.isoformat() if menor_expiracao is not None else None
        tamanho_bytes = len(carga_json.encode("utf-8")) + len(chave.encode("utf-8")) + 128

        with closing(self._conectar()) as conexao, conexao:
            conexao.execute("BEGIN IMMEDIATE")
            conexao.execute(
                """INSERT INTO cache_analises_verificadas (
                       chave, escopo, modo, carga_json, criado_em_utc,
                       expira_em_utc, ultimo_acesso_em_utc, tamanho_bytes
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(chave) DO UPDATE SET
                       carga_json = excluded.carga_json,
                       expira_em_utc = excluded.expira_em_utc,
                       ultimo_acesso_em_utc = excluded.ultimo_acesso_em_utc,
                       tamanho_bytes = excluded.tamanho_bytes""",
                (
                    chave,
                    analise_normalizada.escopo,
                    analise_normalizada.versoes.modo_de_execucao,
                    carga_json,
                    agora_iso,
                    expira_iso,
                    agora_iso,
                    tamanho_bytes,
                ),
            )
            aplicar_limite_compartilhado(conexao, self.limite_bytes, agora_iso)
        return True

    def consultar(
        self,
        *,
        escopo: EscopoDeAnaliseDocumental,
        medicamento_origem: str,
        medicamento_destino: str,
        simetrica: bool,
        versoes: VersoesDeProcessamento,
        proveniencia: ProvenienciaDocumental | None = None,
    ) -> AnaliseDocumentalVerificada | None:
        """Retorna analise valida apenas se todas as evidencias e versoes continuarem validas."""
        chave = gerar_chave_analise_documental(
            escopo=escopo,
            medicamento_origem=medicamento_origem,
            medicamento_destino=medicamento_destino,
            simetrica=simetrica,
            versoes=versoes,
            proveniencia=proveniencia,
        )
        agora = self._relogio_utc()
        agora_iso = agora.isoformat()
        with closing(self._conectar()) as conexao, conexao:
            linha = conexao.execute(
                """SELECT carga_json, expira_em_utc
                   FROM cache_analises_verificadas
                   WHERE chave = ?""",
                (chave,),
            ).fetchone()
            if linha is None:
                return None

            carga_json, expira_iso = linha
            if expira_iso is not None and datetime.fromisoformat(expira_iso) <= agora:
                conexao.execute("BEGIN IMMEDIATE")
                conexao.execute(
                    "DELETE FROM cache_analises_verificadas WHERE chave = ?", (chave,)
                )
                return None

            try:
                analise = AnaliseDocumentalVerificada.model_validate_json(carga_json)
            except ValidationError:
                return None
            elegivel, _ = validar_elegibilidade_para_cache(analise)
            if not elegivel or analise.versoes != versoes or analise.proveniencia != proveniencia:
                return None

            for evidencia in analise.evidencias:
                if (
                    evidencia.expira_em_utc is not None
                    and datetime.fromisoformat(evidencia.expira_em_utc) <= agora
                ):
                    conexao.execute("BEGIN IMMEDIATE")
                    conexao.execute(
                        "DELETE FROM cache_analises_verificadas WHERE chave = ?", (chave,)
                    )
                    return None

            conexao.execute("BEGIN IMMEDIATE")
            conexao.execute(
                "UPDATE cache_analises_verificadas SET ultimo_acesso_em_utc = ? WHERE chave = ?",
                (agora_iso, chave),
            )
            return analise

    def _aplicar_limite_de_armazenamento(
        self, conexao: sqlite3.Connection, agora_iso: str
    ) -> None:
        total = conexao.execute(
            "SELECT COALESCE(SUM(tamanho_bytes), 0) FROM cache_analises_verificadas"
        ).fetchone()[0]
        if total <= self.limite_bytes:
            return

        # 1. Remove expirados primeiro
        conexao.execute(
            """DELETE FROM cache_analises_verificadas
               WHERE expira_em_utc IS NOT NULL AND expira_em_utc <= ?""",
            (agora_iso,),
        )
        total = conexao.execute(
            "SELECT COALESCE(SUM(tamanho_bytes), 0) FROM cache_analises_verificadas"
        ).fetchone()[0]
        if total <= self.limite_bytes:
            return

        # 2. Remove menos recentemente usados (LRU)
        candidatos = conexao.execute(
            """SELECT chave, tamanho_bytes
               FROM cache_analises_verificadas
               ORDER BY ultimo_acesso_em_utc ASC, criado_em_utc ASC, chave ASC"""
        ).fetchall()
        for chave_antiga, bytes_antigos in candidatos:
            if total <= self.limite_bytes:
                break
            conexao.execute(
                "DELETE FROM cache_analises_verificadas WHERE chave = ?", (chave_antiga,)
            )
            total -= int(bytes_antigos)

    def contar_entradas(self) -> int:
        with closing(self._conectar()) as conexao, conexao:
            return int(
                conexao.execute("SELECT COUNT(*) FROM cache_analises_verificadas").fetchone()[0]
            )
