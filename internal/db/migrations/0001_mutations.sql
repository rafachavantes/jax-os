CREATE TABLE mutations (
    id      INTEGER PRIMARY KEY,
    ts      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    ok      INTEGER,
    error   TEXT,
    payload TEXT NOT NULL
  );
  CREATE INDEX mutations_ts ON mutations (ts);
  CREATE INDEX mutations_kind ON mutations (kind);