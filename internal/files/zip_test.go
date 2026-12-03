package files

import (
	"archive/zip"
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"
)

func TestPlanZipAndStream(t *testing.T) {
	base := t.TempDir()
	project := filepath.Join(base, "project")
	mustMkdir(t, filepath.Join(project, "sub"))
	mustWrite(t, filepath.Join(project, "a.txt"), "alpha")
	mustWrite(t, filepath.Join(project, "sub", "b.txt"), "beta")
	mustMkdir(t, filepath.Join(project, ".git"))
	mustWrite(t, filepath.Join(project, ".git", "config"), "git")
	mustMkdir(t, filepath.Join(project, "node_modules"))
	mustWrite(t, filepath.Join(project, "node_modules", "dep.js"), "x")
	mustWrite(t, filepath.Join(project, ".env"), "SECRET=1")
	mustMkdir(t, filepath.Join(project, "secrets"))
	mustWrite(t, filepath.Join(project, "secrets", "one.txt"), "1")
	mustWrite(t, filepath.Join(project, "secrets", "two.txt"), "2")
	if err := os.Symlink(filepath.Join(project, "a.txt"), filepath.Join(project, "link.txt")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(project, "sub"), filepath.Join(project, "linkdir")); err != nil {
		t.Fatal(err)
	}

	plan, err := PlanZipAt(base, "project")
	if err != nil {
		t.Fatal(err)
	}
	if plan.SecretsExcluded != 3 {
		t.Fatalf("secretsExcluded = %d", plan.SecretsExcluded)
	}
	var names []string
	for _, entry := range plan.Entries {
		names = append(names, entry.Rel)
	}
	sort.Strings(names)
	if len(names) != 2 || names[0] != "a.txt" || names[1] != "sub/b.txt" {
		t.Fatalf("entries = %v", names)
	}

	var buf bytes.Buffer
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	if err := StreamZip(&buf, plan.Entries, now); err != nil {
		t.Fatal(err)
	}
	reader, err := zip.NewReader(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatal(err)
	}
	contents := map[string]string{}
	for _, file := range reader.File {
		if file.Method != zip.Store {
			t.Fatalf("%s method = %d", file.Name, file.Method)
		}
		rc, err := file.Open()
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			t.Fatal(err)
		}
		contents[file.Name] = string(data)
	}
	if contents["a.txt"] != "alpha" || contents["sub/b.txt"] != "beta" {
		t.Fatalf("contents = %v", contents)
	}
}

func TestPlanZipPreWalkRefusals(t *testing.T) {
	base := t.TempDir()
	mustMkdir(t, filepath.Join(base, "project", "secrets"))
	mustWrite(t, filepath.Join(base, "project", "secrets", "x"), "x")
	mustMkdir(t, filepath.Join(base, "project", ".git"))
	mustWrite(t, filepath.Join(base, "project", "a.txt"), "a")
	if err := os.Symlink(filepath.Join(base, "project", "secrets"), filepath.Join(base, "alias")); err != nil {
		t.Fatal(err)
	}

	for _, rel := range []string{"project/secrets", "project/.git", "alias", "project/a.txt"} {
		if _, err := PlanZipAt(base, rel); !errors.Is(err, ErrZipUnavailable) {
			t.Fatalf("%q err = %v", rel, err)
		}
	}
	for _, rel := range []string{"../outside", "."} {
		if _, err := PlanZipAt(base, rel); !errors.Is(err, ErrOutsideAllowlist) {
			t.Fatalf("%q err = %v", rel, err)
		}
	}
}

func TestPlanZipEntryCap(t *testing.T) {
	base := t.TempDir()
	dir := filepath.Join(base, "entries")
	mustMkdir(t, dir)
	for i := 0; i < ZipEntryCap; i++ {
		mustWrite(t, filepath.Join(dir, "f"+itoa(i)), "")
	}
	plan, err := PlanZipAt(base, "entries")
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Entries) != ZipEntryCap {
		t.Fatalf("entries = %d", len(plan.Entries))
	}
	mustWrite(t, filepath.Join(dir, "one-more"), "")
	if _, err := PlanZipAt(base, "entries"); !errors.Is(err, ErrZipTooLarge) {
		t.Fatalf("err = %v", err)
	}
}

func TestPlanZipBytesCap(t *testing.T) {
	base := t.TempDir()
	dir := filepath.Join(base, "big")
	mustMkdir(t, dir)
	file, err := os.Create(filepath.Join(dir, "sparse.bin"))
	if err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(ZipBytesCap + 1); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := PlanZipAt(base, "big"); !errors.Is(err, ErrZipTooLarge) {
		t.Fatalf("err = %v", err)
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
