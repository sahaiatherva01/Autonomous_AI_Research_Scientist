-- paste into the Supabase SQL editor once

create table if not exists research_projects (
    id uuid primary key default gen_random_uuid(),
    owner_id uuid not null references auth.users (id) on delete cascade,
    topic text not null,
    description text,
    status text not null default 'planning',
    plan jsonb,
    created_at timestamptz not null default now()
);

create table if not exists papers (
    id uuid primary key default gen_random_uuid(),
    external_id text not null,
    source text not null,
    title text not null,
    authors jsonb not null default '[]',
    abstract text,
    published_at date,
    pdf_url text,
    doi text,
    raw_metadata jsonb,
    created_at timestamptz not null default now(),
    unique (source, external_id)
);

create table if not exists project_papers (
    project_id uuid not null references research_projects (id) on delete cascade,
    paper_id uuid not null references papers (id) on delete cascade,
    relevance_score float,
    primary key (project_id, paper_id)
);

create table if not exists paper_downloads (
    id uuid primary key default gen_random_uuid(),
    paper_id uuid not null references papers (id) on delete cascade,
    storage_path text,
    status text not null default 'pending',
    error_message text
);

create table if not exists parsed_documents (
    id uuid primary key default gen_random_uuid(),
    paper_id uuid not null references papers (id) on delete cascade,
    sections jsonb not null,
    full_text text,
    parser text not null default 'pymupdf'
);

create table if not exists knowledge_extractions (
    id uuid primary key default gen_random_uuid(),
    paper_id uuid not null references papers (id) on delete cascade,
    entities jsonb not null default '[]',
    claims jsonb not null default '[]',
    methods jsonb not null default '[]',
    results jsonb not null default '[]'
);

create table if not exists research_gap_reports (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references research_projects (id) on delete cascade,
    gaps jsonb not null,
    generated_at timestamptz not null default now()
);

create table if not exists agent_memories (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references research_projects (id) on delete cascade,
    agent_name text not null,
    memory_type text not null,
    content text not null,
    metadata jsonb,
    created_at timestamptz not null default now()
);
