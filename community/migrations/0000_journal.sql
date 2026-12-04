CREATE TABLE runs (id TEXT PRIMARY KEY NOT NULL, owner TEXT NOT NULL, created INTEGER NOT NULL, card TEXT NOT NULL);
CREATE TABLE votes (run TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, voter TEXT NOT NULL, created INTEGER NOT NULL, PRIMARY KEY(run,voter));
CREATE INDEX vote_time ON votes(created,run);
CREATE INDEX owner_time ON runs(owner,created);
CREATE TABLE limits (k TEXT NOT NULL, bucket INTEGER NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(k,bucket));
CREATE INDEX limit_time ON limits(bucket);
