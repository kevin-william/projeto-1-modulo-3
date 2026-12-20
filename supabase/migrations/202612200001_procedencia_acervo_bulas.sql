-- Migracao aditiva para registrar procedencia verificavel dos acervos publicados no PGVector.
-- Compativel com acervos existentes: colunas novas iniciam nulas ate registro confirmado
-- pelo importador autorizado a partir da distribuicao integral e seu manifesto.

alter table public.acervos_de_bulas
    add column if not exists tipo_de_acervo text
        check (tipo_de_acervo is null or tipo_de_acervo in ('amostra', 'integral')),
    add column if not exists sha256_faiss text
        check (sha256_faiss is null or sha256_faiss ~ '^[0-9a-f]{64}$'),
    add column if not exists sha256_metadados text
        check (sha256_metadados is null or sha256_metadados ~ '^[0-9a-f]{64}$'),
    add column if not exists arquivo_metadados text,
    add column if not exists publicado_em_utc timestamptz not null default timezone('utc', now());

create or replace function public.publicar_acervo_de_bulas_com_procedencia(
    p_acervo text,
    p_quantidade integer,
    p_tipo_de_acervo text,
    p_sha256_faiss text,
    p_sha256_metadados text,
    p_arquivo_metadados text default 'piloto_jev_chunks.json'
)
returns void
language plpgsql
set search_path = ''
as $$
declare
    v_identidade_esperada text;
    v_existente record;
begin
    if p_tipo_de_acervo not in ('amostra', 'integral') then
        raise exception 'Tipo de acervo invalido: %', p_tipo_de_acervo;
    end if;
    if p_sha256_faiss !~ '^[0-9a-f]{64}$' or p_sha256_metadados !~ '^[0-9a-f]{64}$' then
        raise exception 'Hashes SHA-256 invalidos para publicacao do acervo';
    end if;
    v_identidade_esperada := p_tipo_de_acervo || '-' || encode(
        sha256(convert_to(p_sha256_faiss || ':' || p_sha256_metadados, 'UTF8')),
        'hex'
    );
    if p_acervo <> v_identidade_esperada then
        raise exception 'Identidade do acervo diverge dos hashes informados';
    end if;
    if p_quantidade <= 0 or p_quantidade <> (
        select count(*) from public.trechos_de_bulas where acervo = p_acervo
    ) then
        raise exception 'Quantidade de trechos do acervo divergente';
    end if;

    select versao, quantidade, tipo_de_acervo, sha256_faiss, sha256_metadados
      into v_existente
      from public.acervos_de_bulas
     where versao = p_acervo;

    if found and v_existente.tipo_de_acervo is not null and (
        v_existente.quantidade <> p_quantidade
        or v_existente.tipo_de_acervo <> p_tipo_de_acervo
        or v_existente.sha256_faiss <> p_sha256_faiss
        or v_existente.sha256_metadados <> p_sha256_metadados
    ) then
        raise exception 'Metadados de procedencia divergem da versao ja publicada';
    end if;

    insert into public.acervos_de_bulas (
        versao, quantidade, tipo_de_acervo, sha256_faiss, sha256_metadados,
        arquivo_metadados, publicado_em_utc
    ) values (
        p_acervo, p_quantidade, p_tipo_de_acervo, p_sha256_faiss, p_sha256_metadados,
        coalesce(nullif(trim(p_arquivo_metadados), ''), 'piloto_jev_chunks.json'),
        timezone('utc', now())
    )
    on conflict (versao) do update set
        quantidade = excluded.quantidade,
        tipo_de_acervo = excluded.tipo_de_acervo,
        sha256_faiss = excluded.sha256_faiss,
        sha256_metadados = excluded.sha256_metadados,
        arquivo_metadados = excluded.arquivo_metadados;
end;
$$;

create or replace function public.metadados_do_acervo_de_bulas(p_acervo text)
returns jsonb
language sql stable
set search_path = ''
as $$
    select to_jsonb(registro)
      from (
          select
              a.versao,
              a.quantidade,
              a.tipo_de_acervo,
              a.sha256_faiss,
              a.sha256_metadados,
              a.arquivo_metadados,
              a.publicado_em_utc
            from public.acervos_de_bulas as a
           where a.versao = p_acervo
      ) as registro;
$$;

revoke execute on function public.publicar_acervo_de_bulas_com_procedencia(
    text, integer, text, text, text, text
) from public, anon, authenticated;
revoke execute on function public.metadados_do_acervo_de_bulas(text)
    from public, anon, authenticated;

grant execute on function public.publicar_acervo_de_bulas_com_procedencia(
    text, integer, text, text, text, text
) to service_role;
grant execute on function public.metadados_do_acervo_de_bulas(text)
    to service_role;
