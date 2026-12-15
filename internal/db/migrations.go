package db

import (
	"context"
	"embed"
	"fmt"
	"sort"
	"strings"
)

// SchemaVersion is the number of embedded migrations and the expected
// PRAGMA user_version of the production ~/.jax-os/jaxos.db.
const SchemaVersion = 21

//go:embed migrations/*.sql
var migrationsFS embed.FS

var migrations []string

func init() {
	entries, err := migrationsFS.ReadDir("migrations")
	if err != nil {
		panic(err)
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".sql") {
			names = append(names, entry.Name())
		}
	}
	sort.Strings(names)
	if len(names) != SchemaVersion {
		panic(fmt.Sprintf("db: expected %d migrations, found %d", SchemaVersion, len(names)))
	}
	for _, name := range names {
		content, err := migrationsFS.ReadFile("migrations/" + name)
		if err != nil {
			panic(err)
		}
		migrations = append(migrations, string(content))
	}
}

// Migrate applies every migration up to SchemaVersion, one BEGIN IMMEDIATE
// transaction per version, refusing databases from a newer schema.
func Migrate(ctx context.Context, writer *DbWriter) error {
	return migrateUpTo(ctx, writer, SchemaVersion)
}

func migrateUpTo(ctx context.Context, writer *DbWriter, target int) error {
	for {
		done := false
		err := writer.WriteTx(ctx, func(tx *Tx) error {
			var version int
			if err := tx.QueryRowContext(ctx, "PRAGMA user_version").Scan(&version); err != nil {
				return err
			}
			if version > SchemaVersion {
				return ErrUnsupportedSchemaVersion
			}
			if version >= target {
				done = true
				return nil
			}
			if _, err := tx.ExecContext(ctx, migrations[version]); err != nil {
				return err
			}
			if version+1 == 21 {
				if err := validateWorkflowStateUpgradeTx(ctx, tx); err != nil {
					return err
				}
				if _, err := rebuildWorkflowStateTx(ctx, tx); err != nil {
					return err
				}
			}
			_, err := tx.ExecContext(ctx, fmt.Sprintf("PRAGMA user_version = %d", version+1))
			return err
		})
		if err != nil {
			return err
		}
		if done {
			return nil
		}
	}
}
