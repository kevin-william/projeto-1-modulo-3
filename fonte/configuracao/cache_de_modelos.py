"""Localizacao de revisoes fixas no cache Hugging Face, sem acesso a rede."""
from pathlib import Path
import re


def localizar_snapshot_local(nome_do_modelo: str, revisao: str, diretorio: Path | None) -> Path | None:
    if diretorio is None or not re.fullmatch(r"[a-fA-F0-9]{40}", revisao):
        return None
    partes = nome_do_modelo.split("/")
    if len(partes) != 2 or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", parte) for parte in partes):
        return None
    nome_cache = "models--" + "--".join(partes)
    for raiz in (Path(diretorio), Path(diretorio) / "hub"):
        snapshot = raiz / nome_cache / "snapshots" / revisao
        if snapshot.is_dir():
            return snapshot
    return None
