package hestia

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// Steps are spoken references, never network addresses or adapter IDs.
// Only an exact, unique light match can participate in a compound plan.
type Step struct {
	Action string `json:"action"`
	Target string `json:"target"`
	Room   string `json:"room"`
}

func (s Step) valid() bool {
	return (s.Action == "on" || s.Action == "off") && validPhrase(s.Target) && validPhrase(s.Room)
}
func validPhrase(x string) bool {
	return len(x) <= 120 && strings.TrimSpace(x) != "" && !strings.ContainsAny(x, "*\r\n\x00")
}

func resolveSteps(inv Inventory, steps []Step) (ResolveResult, error) {
	if len(steps) < 1 || len(steps) > 12 {
		return ResolveResult{}, errors.New("expected 1–12 actions")
	}
	result := ResolveResult{Outcome: ResolveGroup}
	seen := map[string]bool{}
	for _, s := range steps {
		if !s.valid() {
			return ResolveResult{}, errors.New("invalid scene step")
		}
		matches := inv.FindByNameAndRoom(s.Target, s.Room)
		if len(matches) != 1 || matches[0].Kind != "light" || seen[matches[0].ID] {
			return ResolveResult{}, fmt.Errorf("ambiguous, unknown or duplicate light: %s (%s)", s.Target, s.Room)
		}
		seen[matches[0].ID] = true
		result.Candidates = append(result.Candidates, matches[0])
	}
	return result, nil
}
func describeSteps(steps []Step) string {
	var lines []string
	for _, s := range steps {
		lines = append(lines, s.Room+" · "+s.Target+" → "+strings.ToUpper(s.Action))
	}
	return strings.Join(lines, "\n")
}

// Reject duplicate, missing, case-folded and additional keys.
func decodeSuggestion(raw string) (Proposal, bool) {
	if len(raw) > 4096 {
		return Proposal{}, false
	}
	d := json.NewDecoder(strings.NewReader(raw))
	if tok, e := d.Token(); e != nil || tok != json.Delim('[') {
		return Proposal{}, false
	}
	var steps []Step
	for d.More() {
		if len(steps) == 6 {
			return Proposal{}, false
		}
		if tok, e := d.Token(); e != nil || tok != json.Delim('{') {
			return Proposal{}, false
		}
		values := map[string]string{}
		for d.More() {
			key, e := d.Token()
			if e != nil {
				return Proposal{}, false
			}
			k, ok := key.(string)
			if !ok || k != "target" && k != "action" && k != "room" {
				return Proposal{}, false
			}
			if _, ok := values[k]; ok {
				return Proposal{}, false
			}
			var value string
			if d.Decode(&value) != nil {
				return Proposal{}, false
			}
			values[k] = value
		}
		if _, e := d.Token(); e != nil {
			return Proposal{}, false
		}
		s := Step{values["action"], values["target"], values["room"]}
		if !s.valid() {
			return Proposal{}, false
		}
		steps = append(steps, s)
	}
	if _, e := d.Token(); e != nil || d.Decode(new(any)) != io.EOF || len(steps) == 0 {
		return Proposal{}, false
	}
	return Proposal{Intent: IntentDeviceAction, Action: "set_power", Scope: "group", Steps: steps, Suggested: true}, true
}
