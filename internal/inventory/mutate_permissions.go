package inventory

import (
	"github.com/rafachavantes/jax-os/internal/configedit"
)

func disableRestorationFromOrdered(ordered configedit.Object, name string) any {
	permission, ok := configedit.ObjectGet(ordered, "permission")
	if !ok {
		return map[string]any{"selector": name, "prior": nil, "priorPresent": false}
	}
	if text, ok := permission.(string); ok {
		return map[string]any{"container": "root-scalar", "prior": text}
	}
	permissionObj, ok := permission.(configedit.Object)
	if !ok {
		return map[string]any{"selector": name, "prior": nil, "priorPresent": false}
	}
	policy, _ := configedit.ObjectGet(permissionObj, "skill")
	if text, ok := policy.(string); ok {
		return map[string]any{"container": "skill-scalar", "prior": text}
	}
	policyObj, ok := policy.(configedit.Object)
	if !ok {
		return map[string]any{"selector": name, "prior": nil, "priorPresent": false}
	}
	prior, priorPresent := configedit.ObjectGet(policyObj, name)
	position := -1
	for index, entry := range policyObj {
		if entry.Key == name {
			position = index
			break
		}
	}
	return map[string]any{
		"selector": name, "prior": prior, "priorPresent": priorPresent && prior != nil,
		"position": positionIf(priorPresent, position),
	}
}

func positionIf(present bool, position int) any {
	if !present {
		return nil
	}
	return position
}

func provenancePosition(value any) (int, bool) {
	switch v := value.(type) {
	case int:
		return v, true
	case int64:
		return int(v), true
	case float64:
		if v != float64(int(v)) {
			return 0, false
		}
		return int(v), true
	default:
		return 0, false
	}
}

func opencodeDenyEdits(value map[string]any, ordered configedit.Object, name string) ([]configedit.JSONEdit, error) {
	permission, _ := value["permission"]
	if text, ok := permission.(string); ok {
		return []configedit.JSONEdit{{Path: []string{"permission"}, Value: configedit.Object{
			{Key: "*", Value: text}, {Key: "skill", Value: configedit.Object{{Key: name, Value: "deny"}}},
		}}}, nil
	}
	permissionValue, present := configedit.ObjectGet(ordered, "permission")
	if !present || permissionValue == nil {
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: configedit.Object{{Key: name, Value: "deny"}}}}, nil
	}
	permissionObj, ok := permissionValue.(configedit.Object)
	if !ok {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	policy, hasPolicy := configedit.ObjectGet(permissionObj, "skill")
	if text, ok := policy.(string); ok {
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: configedit.Object{
			{Key: "*", Value: text}, {Key: name, Value: "deny"},
		}}}, nil
	}
	if !hasPolicy || policy == nil {
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: configedit.Object{{Key: name, Value: "deny"}}}}, nil
	}
	policyObj, ok := policy.(configedit.Object)
	if !ok {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	next := configedit.Object{}
	for _, entry := range policyObj {
		if entry.Key == name {
			continue
		}
		next = append(next, entry)
	}
	next = append(next, configedit.ObjectEntry{Key: name, Value: "deny"})
	return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: next}}, nil
}

func opencodeRestoreEdits(ordered configedit.Object, name string, prov map[string]any) ([]configedit.JSONEdit, error) {
	container, _ := prov["container"].(string)
	prior := prov["prior"]
	permissionValue, _ := configedit.ObjectGet(ordered, "permission")
	permissionObj, _ := permissionValue.(configedit.Object)
	switch container {
	case "root-scalar":
		skillValue, ok := configedit.ObjectGet(permissionObj, "skill")
		skillObj, skillOK := skillValue.(configedit.Object)
		if !ok || !skillOK || len(permissionObj) != 2 || len(skillObj) != 1 || skillObj[0].Key != name || skillObj[0].Value != "deny" {
			return nil, configedit.Refuse("inventory-source-changed")
		}
		wildcard, wildcardOK := configedit.ObjectGet(permissionObj, "*")
		if !wildcardOK || wildcard != prior {
			return nil, configedit.Refuse("inventory-source-changed")
		}
		if text, ok := prior.(string); ok {
			return []configedit.JSONEdit{{Path: []string{"permission"}, Value: text}}, nil
		}
		return []configedit.JSONEdit{{Path: []string{"permission"}, Value: "allow"}}, nil
	case "skill-scalar":
		skillValue, ok := configedit.ObjectGet(permissionObj, "skill")
		skillObj, skillOK := skillValue.(configedit.Object)
		if !ok || !skillOK || len(skillObj) != 2 {
			return nil, configedit.Refuse("inventory-source-changed")
		}
		wildcard, wildcardOK := configedit.ObjectGet(skillObj, "*")
		targetValue, targetOK := configedit.ObjectGet(skillObj, name)
		if !wildcardOK || wildcard != prior || !targetOK || targetValue != "deny" {
			return nil, configedit.Refuse("inventory-source-changed")
		}
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: prior}}, nil
	}
	policyValue, ok := configedit.ObjectGet(permissionObj, "skill")
	policyObj, policyOK := policyValue.(configedit.Object)
	if !ok || !policyOK {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	target, targetOK := configedit.ObjectGet(policyObj, name)
	if !targetOK || target != "deny" {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	priorPresent, _ := prov["priorPresent"].(bool)
	position, hasPosition := provenancePosition(prov["position"])
	next := configedit.Object{}
	inserted := false
	for index, entry := range policyObj {
		if entry.Key == name {
			continue
		}
		if !inserted && priorPresent && ((hasPosition && position == index) || (!hasPosition && index == 0)) {
			next = append(next, configedit.ObjectEntry{Key: name, Value: prior})
			inserted = true
		}
		next = append(next, entry)
	}
	if !inserted && priorPresent && prior != nil {
		next = append(next, configedit.ObjectEntry{Key: name, Value: prior})
	}
	return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: next}}, nil
}

func opencodeSkillEditText(sourceText string, value map[string]any, item Item, change Change, provenance any) (*string, any, error) {
	name := item.Name
	ordered, err := configedit.ParseJSONObjectOrdered(sourceText, true)
	if err != nil {
		return nil, nil, err
	}
	if change == ChangeDisable {
		edits, err := opencodeDenyEdits(value, ordered, name)
		if err != nil {
			return nil, nil, err
		}
		edited, _, err := configedit.ApplyJSONEdits(sourceText, edits, true)
		if err != nil {
			return nil, nil, err
		}
		return &edited, disableRestorationFromOrdered(ordered, name), nil
	}
	prov := asMap(provenance)
	selector, _ := prov["selector"].(string)
	_, hasContainer := prov["container"]
	if selector != name && !hasContainer {
		return nil, nil, configedit.Refuse("inventory-no-managed-state")
	}
	edits, err := opencodeRestoreEdits(ordered, name, prov)
	if err != nil {
		return nil, nil, err
	}
	edited, _, err := configedit.ApplyJSONEdits(sourceText, edits, true)
	if err != nil {
		return nil, nil, err
	}
	return &edited, map[string]any{"prior": prov["prior"]}, nil
}
