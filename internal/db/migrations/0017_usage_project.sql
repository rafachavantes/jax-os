-- migration 17: usage project dimension
  ALTER TABLE native_usage_items ADD COLUMN project TEXT;
  CREATE INDEX native_usage_items_project ON native_usage_items (day, project);
  ALTER TABLE native_usage_contexts ADD COLUMN cwd TEXT;