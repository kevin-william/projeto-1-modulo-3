"""Verifica a consistência dos documentos locais de planejamento."""

from collections import Counter
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
import re
import sys


def ler_campo(texto, nome):
    campo = re.search(rf"^> \*\*{nome}:\*\* (.+)$", texto, re.MULTILINE)
    if campo is None:
        raise ValueError(f"campo ausente: {nome}")
    return campo.group(1)


def validar(pasta):
    plano = (pasta / "plano_arquitetural.md").read_text(encoding="utf-8")
    indice = (pasta / "tarefas/index.md").read_text(encoding="utf-8")
    tarefas = set()
    dependencias = {}
    erros = []
    total_trechos = 0

    for arquivo in sorted((pasta / "tarefas").glob("T[0-9][0-9]-*.md")):
        codigo = arquivo.name[:3]
        if codigo in tarefas:
            erros.append(f"{codigo}: ficha duplicada")
        tarefas.add(codigo)
        texto = arquivo.read_text(encoding="utf-8")
        linhas = [
            linha.strip("|").split(" | ")
            for linha in indice.splitlines()
            if linha.startswith(f"| [{codigo}]")
        ]
        if len(linhas) != 1 or len(linhas[0]) != 7:
            erros.append(f"{codigo}: linha ausente, duplicada ou inválida no índice")
            continue
        vinculo, titulo, _, dependencias_no_indice, commit, status, progresso = [
            coluna.strip() for coluna in linhas[0]
        ]
        try:
            campo_dependencias = ler_campo(texto, "Dependências")
            dependencias[codigo] = re.findall(r"T\d{2}", campo_dependencias)
            campos = {
                "link": (vinculo, f"[{codigo}]({arquivo.name})"),
                "título": (texto.splitlines()[0], f"# {codigo} - {titulo}"),
                "dependências": (dependencias_no_indice, campo_dependencias),
                "commit": (commit, ler_campo(texto, "Commit único")),
                "status": (status, ler_campo(texto, "Status")),
                "progresso": (progresso, ler_campo(texto, "Progresso")),
            }
        except ValueError as erro:
            erros.append(f"{codigo}: {erro}")
        else:
            erros.extend(
                f"{codigo}: {nome} diverge entre índice e ficha"
                for nome, (primeiro, segundo) in campos.items()
                if primeiro != segundo
            )
        trechos = re.findall(
            r"<!-- PLAN_EXCERPT_START -->\n````text\n(.*?)\n````\n<!-- PLAN_EXCERPT_END -->",
            texto,
            re.DOTALL,
        )
        total_trechos += len(trechos)
        if not trechos or len(trechos) != texto.count("<!-- PLAN_EXCERPT_START -->") or len(
            trechos
        ) != texto.count("<!-- PLAN_EXCERPT_END -->"):
            erros.append(f"{codigo}: referência literal ausente ou mal delimitada")
        erros.extend(
            f"{codigo}: trecho {numero} diverge do plano"
            for numero, trecho in enumerate(trechos, start=1)
            if trecho not in plano
        )

    codigos_indice = re.findall(r"^\| \[(T\d{2})\]", indice, re.MULTILINE)
    if len(tarefas) != 12 or Counter(codigos_indice) != Counter(tarefas):
        erros.append("índice e fichas devem corresponder às 12 tarefas do plano")
    posicoes = {codigo: posicao for posicao, codigo in enumerate(codigos_indice)}
    for tarefa, requisitos in dependencias.items():
        for requisito in requisitos:
            if requisito not in tarefas:
                erros.append(f"{tarefa}: dependência desconhecida {requisito}")
            elif requisito in posicoes and posicoes[requisito] >= posicoes[tarefa]:
                erros.append(f"{tarefa}: o índice deve listar {requisito} antes")
    try:
        tuple(TopologicalSorter(dependencias).static_order())
    except CycleError:
        erros.append("as dependências contêm um ciclo")

    criterios = re.findall(r"^\| ([1-5]\.\d+) [^|]+\| ([^|]+)\| ([^|]+)\|$", plano, re.MULTILINE)
    quantidades = {1: 6, 2: 6, 3: 6, 4: 5, 5: 6}
    esperados = {
        f"{competencia}.{numero}"
        for competencia, quantidade in quantidades.items()
        for numero in range(1, quantidade + 1)
    }
    if Counter(identificador for identificador, _, _ in criterios) != Counter(esperados):
        erros.append("a matriz deve mapear os 29 critérios exatamente uma vez")
    for identificador, referencias, evidencia in criterios:
        codigos = {codigo.strip() for codigo in referencias.split(",")}
        if not codigos <= tarefas or not evidencia.strip():
            erros.append(f"critério {identificador}: tarefa inválida ou evidência ausente")

    return erros, len(tarefas), total_trechos, len(criterios)


def main():
    erros, tarefas, trechos, criterios = validar(
        Path(__file__).resolve().parent / "planos" / "arquitetural"
    )
    if erros:
        print("\n".join(erros), file=sys.stderr)
        return 1
    print(f"Plano válido: {tarefas} tarefas, {trechos} trechos literais e {criterios} critérios.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
