CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS accounts (tenant text PRIMARY KEY, body jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS statuses (service text, region text, body jsonb NOT NULL, PRIMARY KEY(service,region));
CREATE TABLE IF NOT EXISTS tickets (
 space text, id text, owner text, tenant text, body jsonb NOT NULL, action text,
 PRIMARY KEY(space,id), UNIQUE(space,owner,action)
);
CREATE TABLE IF NOT EXISTS documents (
 id text, version int, part int, scope text, tenant text, kind text, title text,
 current boolean, content text, embedding vector(384), PRIMARY KEY(id,version,part)
);
CREATE TABLE IF NOT EXISTS memories (
 space text, owner text, id text, version int, value text, deleted boolean,
 PRIMARY KEY(space,owner,id)
);
CREATE TABLE IF NOT EXISTS memory_index (
 space text, owner text, id text, version int, embedding vector(384),
 PRIMARY KEY(space,owner,id)
);
CREATE TABLE IF NOT EXISTS requests (
 space text, owner text, session text, key text, id text UNIQUE, question text,
 version text, state text, answer text, trace jsonb, created timestamptz DEFAULT now(),
 PRIMARY KEY(space,owner,key)
);
CREATE UNIQUE INDEX IF NOT EXISTS single_turn ON requests(space,owner,session) WHERE state='running';
CREATE TABLE IF NOT EXISTS proposals (
 space text, owner text, session text, id text PRIMARY KEY, draft jsonb, state text,
 confirm_key text, ticket jsonb, UNIQUE(space,owner,confirm_key)
);
CREATE TABLE IF NOT EXISTS faults (space text, fault text, PRIMARY KEY(space,fault));
