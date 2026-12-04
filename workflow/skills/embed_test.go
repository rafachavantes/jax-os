package skills

import "testing"

func TestFSContainsAllSkills(t *testing.T) {
	for _, name := range []string{"jaxflow", "jax-init", "jaxflow-mission"} {
		raw, err := FS.ReadFile(name + "/SKILL.md")
		if err != nil {
			t.Fatalf("read %s/SKILL.md: %v", name, err)
		}
		if len(raw) == 0 {
			t.Fatalf("%s/SKILL.md is empty", name)
		}
	}
}
