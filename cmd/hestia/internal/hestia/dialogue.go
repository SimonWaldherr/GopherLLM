package hestia

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

type sessionKey struct{}
type session struct {
	Room, Name, Language string
	Control              bool
}

func remote(ctx context.Context) (session, bool) {
	s, ok := ctx.Value(sessionKey{}).(session)
	return s, ok
}

type reference struct {
	p  Proposal
	d  Device
	at time.Time
}

var (
	negation     = regexp.MustCompile(`(^|[ ,])(nicht|not|don['’]t|never)([ ,]|$)`)
	imperative   = regexp.MustCompile(`^(?:bitte |please )?(?:mach|schalte?|turn|switch|set|dim|do not|don['’]t) `)
	namedPower   = regexp.MustCompile(`^(?:bitte )?(aktiviere|deaktiviere|schalte) (?:die |das |den )?(.+?) (?:im|in der) ([a-zäöüß]+)(?: (an|ein|aus))?$`)
	colorCommand = regexp.MustCompile(`^(?:set (?:the )?|mach (?:das |die )?)(.+?) (?:to )?(red|rot|green|grün|blue|blau)$`)
	englishDim   = regexp.MustCompile(`^(?:set|dim) (?:the )?(.+?)(?: in (?:the )?(.+?))? to ([0-9]{1,3}) ?(?:%|percent)$`)
	englishPower = regexp.MustCompile(`^(?:turn|switch) (on|off) (?:the )?(.+?)(?: in (?:the )?(.+))?$`)
	englishAfter = regexp.MustCompile(`^(?:turn|switch) (?:the )?(.+?) (on|off)(?: in (?:the )?(.+))?$`)
	herePower    = regexp.MustCompile(`^(?:mach|schalt|schalte) (hier|da|dort) (?:das|die|den) (.+) (an|ein|aus)$`)
	everywhere   = regexp.MustCompile(`^(?:schalt(?:e)? überall das licht (an|ein|aus)|turn (on|off) (?:all (?:the )?lights|the lights everywhere))(?:,? (?:außer|except) (?:im |in der |in the |in )?(.+))?$`)
	follow       = regexp.MustCompile(`^(?:und im |und in der |and in (?:the )?)(.+) (?:auch|too)$`)
	sensorRoom   = regexp.MustCompile(` (?:im|in der|in the|in) (.+)$`)
)

func (a *App) plan(ctx context.Context, t *Turn) Proposal {
	x := strings.ToLower(strings.Trim(strings.TrimSpace(t.InputText), ".!? "))
	p := ParseTextProposal(t.InputText)
	if p.Intent != IntentConversation && p.Intent != IntentDeviceAction {
		return p
	}
	s, _ := remote(ctx)
	a.mu.Lock()
	last := a.refs[t.ConversationID]
	a.mu.Unlock()
	if time.Since(last.at) > 2*time.Minute || t.ConversationID == "" {
		last = reference{}
	}
	if strings.HasPrefix(x, "hey hestia, ") {
		x = strings.TrimPrefix(x, "hey hestia, ")
		p = ParseTextProposal(x)
	}
	// Negated discussion is conversational. Never pass it to the action model.
	if negation.MatchString(x) {
		if p.Intent == IntentDeviceAction || imperative.MatchString(x) {
			return Proposal{Intent: IntentCancel}
		}
		return Proposal{Intent: IntentConversation}
	}
	if steps := compound(x); len(steps) > 0 {
		return Proposal{Intent: IntentDeviceAction, Action: "set_power", Scope: "group", Steps: steps}
	}
	for name, steps := range a.scenes {
		if len(steps) > 0 && (x == "activate scene "+strings.ToLower(name) || x == "aktiviere szene "+strings.ToLower(name)) {
			return Proposal{Intent: IntentDeviceAction, Action: "set_power", Scope: "group", Steps: steps}
		}
	}
	if (x == "the other one" || x == "die andere") && last.p.Action == "set_power" && last.d.Kind == "light" {
		var others []Device
		for _, d := range a.Inventory.FindByRoom(last.d.Room) {
			if d.Kind == "light" && d.ID != last.d.ID {
				others = append(others, d)
			}
		}
		if len(others) != 1 {
			return Proposal{Intent: IntentClarificationResponse}
		}
		q := last.p
		q.TargetPhrase = others[0].Name
		q.RoomPhrase = others[0].Room
		q.Suggested = true
		return q
	}
	if m := everywhere.FindStringSubmatch(x); m != nil {
		if m[3] != "" && len(a.Inventory.FindByRoom(m[3])) == 0 {
			return Proposal{Intent: IntentClarificationResponse}
		}
		return Proposal{Intent: IntentDeviceAction, Action: "set_power", TargetPhrase: "light", RoomPhrase: "*", Scope: "group", Exclude: m[3], Arguments: map[string]any{"power": m[1]+m[2] != "aus" && m[2] != "off"}}
	}
	if m := follow.FindStringSubmatch(x); m != nil && last.d.Kind == "light" && last.p.Action == "set_power" {
		p = last.p
		p.RoomPhrase = m[1]
		p.TargetPhrase = "light"
		return p
	}
	power := func(name, room, verb string) Proposal {
		if room == "" {
			room = s.Room
		}
		return Proposal{Intent: IntentDeviceAction, Scope: "single", Action: "set_power", TargetPhrase: name, RoomPhrase: room, Arguments: map[string]any{"power": verb != "off" && verb != "aus"}}
	}
	if m := colorCommand.FindStringSubmatch(x); m != nil {
		hue := map[string]int{"red": 0, "rot": 0, "green": 120, "grün": 120, "blue": 240, "blau": 240}[m[2]]
		return Proposal{Intent: IntentDeviceAction, Scope: "single", TargetPhrase: m[1], RoomPhrase: s.Room, Action: "set_color", Arguments: map[string]any{"hue": hue}}
	}
	if m := englishDim.FindStringSubmatch(x); m != nil {
		level, _ := strconv.Atoi(m[3])
		if level > 100 {
			return Proposal{Intent: IntentClarificationResponse}
		}
		room := m[2]
		if room == "" {
			room = s.Room
		}
		target := m[1]
		if target == "it" && m[2] == "" {
			if last.d.Kind != "light" {
				return Proposal{Intent: IntentClarificationResponse}
			}
			target = last.d.Name
			room = last.d.Room
		}
		return Proposal{Intent: IntentDeviceAction, Scope: "single", TargetPhrase: target, RoomPhrase: room, Action: "set_brightness", Arguments: map[string]any{"brightness": level}}
	}
	if m := englishPower.FindStringSubmatch(x); m != nil {
		return power(m[2], m[3], m[1])
	}
	if m := englishAfter.FindStringSubmatch(x); m != nil {
		return power(m[1], m[3], m[2])
	}
	if m := herePower.FindStringSubmatch(x); m != nil {
		room := s.Room
		if m[1] != "hier" {
			room = last.d.Room
		}
		if room == "" {
			return Proposal{Intent: IntentClarificationResponse}
		}
		return power(m[2], room, m[3])
	}
	adjust := func(kind, action string, delta float64) Proposal {
		q := Proposal{Intent: IntentDeviceAction, Scope: "single", Action: action, TargetPhrase: kind, RoomPhrase: s.Room, Delta: delta}
		if kind == "light" && last.d.Kind == kind {
			q.TargetPhrase = last.d.Name
			q.RoomPhrase = last.d.Room
		}
		if q.RoomPhrase == "" {
			return Proposal{Intent: IntentClarificationResponse}
		}
		return q
	}
	switch strings.ReplaceAll(x, "’", "'") {
	case "mach's a bisserl dunkler", "mach es etwas dunkler", "a little darker", "a little dimmer", "dim it a little":
		return adjust("light", "set_brightness", -10)
	case "mach's a bisserl heller", "etwas heller", "a little brighter", "make it a little brighter":
		return adjust("light", "set_brightness", 10)
	case "mach's hier zwei grad wärmer", "mach es hier zwei grad wärmer", "make it two degrees warmer":
		return adjust("thermostat", "set_temperature", 2)
	case "mach die rollläden halb runter", "lower the blinds halfway":
		q := adjust("shutter", "set_position", 0)
		q.Arguments = map[string]any{"position": 50}
		q.Scope = "group"
		return q
	case "as before", "wie vorher":
		if last.d.ID != "" {
			q := last.p
			q.Suggested = true
			return q
		}
	}
	if p.Intent == IntentDeviceAction {
		if p.RoomPhrase == "" {
			p.RoomPhrase = s.Room
		}
		return p
	}
	if q, ok := sensorPlan(x, s.Room); ok {
		return q
	}
	if a.modelPlanner && len(x) <= 1024 {
		if c, ok := a.Chat.(*LocalAssistantChat); ok {
			if q, ok := c.suggest(ctx, x); ok {
				return q
			}
		}
	}
	return p
}

// A model can only propose named light actions for explicit user review.
// No documents, previous answers, URLs, credentials or tools enter this call.
func (c *LocalAssistantChat) suggest(ctx context.Context, x string) (Proposal, bool) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	r, e := c.model.Chat(ctx, []gopherllm.ChatMessage{gopherllm.UserMessage(x)}, gopherllm.WithSystemPrompt(`Return [] unless explicitly asked to control lights in named rooms. Return only a JSON array of 1-6 objects with exactly three string fields: action (on or off), target (spoken name), room (spoken room). Preserve names and language.`), gopherllm.WithToolChoice("none"), gopherllm.WithTemperature(0), gopherllm.WithMaxTokens(240))
	if e != nil || len(r.ToolCalls) > 0 {
		return Proposal{}, false
	}
	return decodeSuggestion(r.Text)
}
func (a *App) remember(t *Turn, d Device) {
	if t.ConversationID == "" || t.Proposal == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.refs == nil || len(a.refs) > 512 {
		a.refs = map[string]reference{}
	}
	a.refs[t.ConversationID] = reference{*t.Proposal, d, time.Now()}
}
func english(ctx context.Context, t *Turn) bool {
	s, _ := remote(ctx)
	if s.Language != "" {
		return strings.HasPrefix(s.Language, "en")
	}
	x := strings.ToLower(t.InputText)
	for _, w := range []string{"set ", "dim ", "turn ", "switch ", "which ", "how ", "what ", "has ", "when ", "is ", "a little ", "make ", "lower ", "and in "} {
		if strings.HasPrefix(x, w) {
			return true
		}
	}
	return false
}
func localize(ctx context.Context, t *Turn) {
	if !english(ctx, t) || t.Proposal == nil || t.Proposal.Intent != IntentDeviceAction {
		return
	}
	switch t.Status {
	case TurnClarifying:
		if len(t.Proposal.Steps) > 0 {
			return
		}
		if t.Proposal.Action == "set_power" {
			verb := "off"
			if t.Proposal.Arguments["power"] == true {
				verb = "on"
			}
			t.Result = "Switch " + verb + "?"
		} else {
			t.Result = "Confirm adjustment?"
		}
	case TurnCompleted:
		if t.ResolvedTarget != nil {
			t.Result = fmt.Sprintf("%s reports %v.", t.ResolvedTarget.Name, t.ResolvedTarget.State["value"])
			if t.Proposal.Action == "set_power" {
				state := "off"
				if t.ResolvedTarget.State["power"] == true {
					state = "on"
				}
				t.Result = t.ResolvedTarget.Name + " is " + state + "."
			} else if b, ok := percentage(t.ResolvedTarget.State["brightness"]); ok {
				t.Result = fmt.Sprintf("%s is at %.0f percent.", t.ResolvedTarget.Name, b)
			}
		} else if len(t.Candidates) > 0 {
			t.Result = "Group state confirmed."
		} else {
			t.Result = "No matching device."
		}
	case TurnOutcomeUnknown:
		t.Result = "Unconfirmed. Check the device before trying again."
	case TurnFailed:
		t.Result = "Action failed or not permitted."
	}
}

// Both halves must specify a light and a room. Resolver and confirmation
// still run for the whole plan before any write.
func compound(text string) []Step {
	parts := strings.Split(text, " und ")
	if len(parts) != 2 {
		return nil
	}
	var steps []Step
	for _, part := range parts {
		m := namedPower.FindStringSubmatch(strings.TrimSpace(part))
		if m == nil || (m[1] == "schalte") != (m[4] != "") {
			return nil
		}
		action := "on"
		if m[1] == "deaktiviere" || m[4] == "aus" {
			action = "off"
		}
		steps = append(steps, Step{Action: action, Target: m[2], Room: m[3]})
	}
	return steps
}
