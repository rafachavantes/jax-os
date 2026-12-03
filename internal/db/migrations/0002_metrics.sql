CREATE TABLE metrics (
    id            INTEGER PRIMARY KEY,
    ts            TEXT NOT NULL,
    cpu_pct       REAL,
    mem_used_mb   INTEGER,
    mem_total_mb  INTEGER,
    swap_used_mb  INTEGER,
    disk_used_gb  REAL,
    disk_total_gb REAL,
    load1         REAL,
    load5         REAL,
    load15        REAL,
    uptime_s      INTEGER,
    services      TEXT NOT NULL
  );
  CREATE INDEX metrics_ts ON metrics (ts);
  CREATE TABLE metrics_hourly (
    hour              TEXT PRIMARY KEY,
    cpu_pct_avg       REAL,
    cpu_pct_max       REAL,
    mem_used_mb_avg   INTEGER,
    mem_used_mb_max   INTEGER,
    load5_max         REAL,
    disk_used_gb_last REAL,
    samples           INTEGER NOT NULL
  );