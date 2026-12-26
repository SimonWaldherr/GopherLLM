package adapters

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/netip"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// An Item is inert until selected locally. Feedback must be an independent
// status Item, since openHAB can predict the state of a command Item.
type Selection struct {
	Item, Room, Name, Feedback, Description string
	Aliases                                 []string
	Control, Sensitive                      bool
}
type OpenConfig struct {
	Endpoint    string
	Items       []Selection
	Persistence bool
}
type Item struct {
	Name, Label, Type, State, Unit, Room, Kind string
	Tags, GroupNames                           []string
	Metadata                                   map[string]struct{ Value string }
}
type observation struct {
	State State
	At    time.Time
}
type OpenHAB struct {
	base, token string
	client      http.Client
	items       map[string]Item
	selected    map[string]Selection
	entities    []Entity
	persistence bool
	mu          sync.Mutex
	cache       map[string]observation
}

var itemName = regexp.MustCompile("^[A-Za-z_][A-Za-z_0-9]*$")

func Discover(ctx context.Context, endpoint, token string) ([]Item, error) {
	h, err := openClient(endpoint, token)
	if err != nil {
		return nil, err
	}
	defer h.client.CloseIdleConnections()
	return h.discover(ctx)
}
func openClient(endpoint, token string) (*OpenHAB, error) {
	u, e := url.Parse(strings.TrimSuffix(endpoint, "/"))
	if e != nil || u.Hostname() == "" || u.User != nil || u.Path != "" || u.RawQuery != "" || u.Fragment != "" || u.ForceQuery {
		return nil, errors.New("openHAB requires an origin")
	}
	ip, _ := netip.ParseAddr(u.Hostname())
	if u.Scheme != "https" && !(u.Scheme == "http" && (ip.IsLoopback() || u.Hostname() == "localhost")) {
		return nil, errors.New("openHAB requires HTTPS or loopback HTTP")
	}
	if !homeAssistantToken.MatchString(token) {
		return nil, errors.New("openHAB requires an API token")
	}
	return &OpenHAB{base: u.String() + "/rest", token: token, client: http.Client{Transport: &http.Transport{IdleConnTimeout: 30 * time.Second, ResponseHeaderTimeout: 5 * time.Second}, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}, items: map[string]Item{}, selected: map[string]Selection{}, cache: map[string]observation{}}, nil
}
func (h *OpenHAB) request(ctx context.Context, path, command string) (io.ReadCloser, error) {
	method := "GET"
	if command != "" {
		method = "POST"
	}
	r, e := http.NewRequestWithContext(ctx, method, h.base+path, strings.NewReader(command))
	if e != nil {
		return nil, e
	}
	r.SetBasicAuth(h.token, "")
	r.Header.Set("Accept", "application/json")
	if strings.HasPrefix(path, "/events") {
		r.Header.Set("Accept", "text/event-stream")
	}
	if command != "" {
		r.Header.Set("Content-Type", "text/plain")
	}
	res, e := h.client.Do(r)
	if e != nil {
		if command != "" {
			return nil, ErrApplyOutcomeUnknown
		}
		return nil, e
	}
	if res.StatusCode/100 != 2 {
		res.Body.Close()
		if command != "" && (res.StatusCode >= 500 || res.StatusCode == 408) {
			return nil, ErrApplyOutcomeUnknown
		}
		return nil, fmt.Errorf("openHAB HTTP %d", res.StatusCode)
	}
	return res.Body, nil
}
func (h *OpenHAB) get(ctx context.Context, path string, out any) error {
	ctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()
	body, e := h.request(ctx, path, "")
	if e != nil {
		return e
	}
	defer body.Close()
	return json.NewDecoder(io.LimitReader(body, 16<<20)).Decode(out)
}
func (i Item) has(tags ...string) bool {
	for _, t := range tags {
		if slices.Contains(i.Tags, t) {
			return true
		}
	}
	return false
}
func (i Item) kind() string {
	switch i.Type {
	case "Switch":
		if i.has("Light", "Lightbulb", "Lighting") {
			return "light"
		}
		return "switch"
	case "Dimmer", "Color":
		return "light"
	case "Rollershutter":
		return "shutter"
	case "Contact":
		return "contact"
	case "Number:Temperature":
		if i.has("Setpoint") {
			return "thermostat"
		}
		return "temperature"
	case "Number:Power":
		return "power"
	case "Number:Energy":
		return "energy"
	case "Number:Dimensionless", "Number":
		if i.has("Humidity") {
			return "humidity"
		}
	}
	return ""
}
func (h *OpenHAB) discover(ctx context.Context) ([]Item, error) {
	var all []Item
	if e := h.get(ctx, "/items?recursive=false&metadata=semantics,unit", &all); e != nil {
		return nil, e
	}
	for _, i := range all {
		i.Kind = ""
		i.Room = ""
		if itemName.MatchString(i.Name) {
			h.items[i.Name] = i
		}
	}
	var out []Item
	for _, i := range all {
		if !itemName.MatchString(i.Name) || i.kind() == "" {
			continue
		}
		if i.Label == "" {
			i.Label = i.Name
		}
		if i.Unit == "" {
			i.Unit = i.Metadata["unit"].Value
		}
		seen := map[string]bool{}
		queue := slices.Clone(i.GroupNames)
		for len(queue) > 0 {
			n := queue[0]
			queue = queue[1:]
			if seen[n] {
				continue
			}
			seen[n] = true
			g := h.items[n]
			if g.has("Lock", "Alarm", "Door", "GarageDoor", "Security") {
				i.Tags = append(i.Tags, "Security")
			}
			if g.has("Lightbulb", "Lighting") && i.Type == "Switch" {
				i.Tags = append(i.Tags, "Light")
			}
			if strings.HasPrefix(g.Metadata["semantics"].Value, "Location") || g.has("Room", "Kitchen", "LivingRoom", "Bedroom", "Bathroom", "Corridor", "Garage", "Office", "DiningRoom", "KidsRoom", "Hallway") {
				i.Room = g.Label
				if i.Room == "" {
					i.Room = g.Name
				}
				break
			}
			queue = append(queue, g.GroupNames...)
		}
		i.Kind = i.kind()
		h.items[i.Name] = i
		out = append(out, i)
	}
	return out, nil
}
func NewOpenHAB(ctx context.Context, c OpenConfig, token string) (*OpenHAB, error) {
	h, e := openClient(c.Endpoint, token)
	if e != nil {
		return nil, e
	}
	if _, e = h.discover(ctx); e != nil {
		return nil, e
	}
	h.persistence = c.Persistence
	for _, s := range c.Items {
		i := h.items[s.Item]
		if i.Kind == "" || h.selected[s.Item].Item != "" {
			return nil, fmt.Errorf("unsupported or duplicate Item %q", s.Item)
		}
		if s.Feedback != "" && (s.Feedback == s.Item || h.items[s.Feedback].Type != i.Type) {
			return nil, errors.New("feedback requires a separate status Item of the same type")
		}
		if i.has("Lock", "Alarm", "Door", "GarageDoor", "Security") {
			s.Sensitive = true
		}
		if s.Control && !slices.Contains([]string{"light", "switch", "thermostat", "shutter"}, i.Kind) {
			return nil, errors.New("sensor is read only")
		}
		if s.Name == "" {
			s.Name = i.Label
		}
		if s.Room == "" {
			s.Room = i.Room
		}
		if !validDeviceLabel(s.Name) || !validDeviceLabel(s.Room) || s.Room == "*" {
			return nil, fmt.Errorf("assign a name and room for %s", s.Item)
		}
		h.selected[s.Item] = s
		h.entities = append(h.entities, Entity{ID: s.Item, Name: s.Name, Room: s.Room, Kind: i.Kind})
	}
	return h, nil
}
func (h *OpenHAB) Inventory(context.Context) ([]Entity, error) { return slices.Clone(h.entities), nil }
func (h *OpenHAB) Selection(id string) Selection               { return h.selected[id] }
func parseState(i Item, value string) (State, error) {
	bad := errors.New("unavailable or invalid Item state")
	st := State{"value": value}
	switch i.Type {
	case "Contact":
		if value != "OPEN" && value != "CLOSED" {
			return nil, bad
		}
		st["open"] = value == "OPEN"
	case "Switch":
		if value != "ON" && value != "OFF" {
			return nil, bad
		}
		st["power"] = value == "ON"
	default:
		if i.Type == "Color" {
			p := strings.Split(value, ",")
			if len(p) != 3 {
				return nil, bad
			}
			hue, err := strconv.ParseFloat(p[0], 64)
			sat, err2 := strconv.ParseFloat(p[1], 64)
			if err != nil || err2 != nil || math.IsNaN(hue) || math.IsNaN(sat) || hue < 0 || hue > 360 || sat < 0 || sat > 100 {
				return nil, bad
			}
			st["hue"] = hue
			st["saturation"] = sat
			value = p[2]
		}
		f := strings.Fields(value)
		if len(f) == 0 || len(f) > 2 {
			return nil, bad
		}
		v, e := strconv.ParseFloat(f[0], 64)
		if e != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, bad
		}
		unit := i.Unit
		if len(f) == 2 {
			unit = f[1]
		}
		if i.Kind == "temperature" || i.Kind == "thermostat" {
			switch unit {
			case "°F":
				v = (v - 32) * 5 / 9
				unit = "°C"
			case "K":
				v -= 273.15
				unit = "°C"
			case "°C":
			default:
				return nil, bad
			}
		}
		if i.Kind == "energy" {
			switch unit {
			case "Wh":
				v /= 1000
				unit = "kWh"
			case "kWh":
			default:
				return nil, bad
			}
		}
		if i.Kind == "light" || i.Kind == "shutter" {
			if v < 0 || v > 100 {
				return nil, bad
			}
			unit = "%"
		}
		if i.Kind == "light" {
			st["power"] = v > 0
			st["brightness"] = v
		}
		st["number"] = v
		st["unit"] = unit
		st["value"] = strings.TrimSpace(fmt.Sprintf("%.2f %s", v, unit))
	}
	return st, nil
}
func (h *OpenHAB) State(ctx context.Context, id string) (State, error) {
	s, ok := h.selected[id]
	if !ok {
		return nil, errors.New("unselected Item")
	}
	if s.Feedback != "" {
		id = s.Feedback
	}
	var i Item
	if e := h.get(ctx, "/items/"+id, &i); e != nil {
		return nil, e
	}
	if i.Name != id || i.Type != h.items[id].Type {
		return nil, errors.New("Item changed; rediscover")
	}
	return h.observe(id, i.State)
}
func (h *OpenHAB) observe(id, value string) (State, error) {
	st, e := parseState(h.items[id], value)
	h.mu.Lock()
	defer h.mu.Unlock()
	h.cache[id] = observation{st, time.Now()}
	return st, e
}
func (h *OpenHAB) Recent(ctx context.Context, id string) (State, time.Time, error) {
	key := id
	if f := h.selected[id].Feedback; f != "" {
		key = f
	}
	h.mu.Lock()
	o := h.cache[key]
	h.mu.Unlock()
	if o.State != nil && time.Since(o.At) < 30*time.Second {
		return o.State, o.At, nil
	}
	st, e := h.State(ctx, id)
	return st, time.Now(), e
}
func (h *OpenHAB) Apply(ctx context.Context, id, action string, args map[string]any) error {
	s := h.selected[id]
	if !s.Control {
		return errors.New("Item is read only")
	}
	i := h.items[id]
	cmd := ""
	switch action {
	case "set_power":
		if v, ok := args["power"].(bool); ok && (i.Kind == "light" || i.Kind == "switch") {
			cmd = "OFF"
			if v {
				cmd = "ON"
			}
		}
	case "set_brightness", "set_position":
		v, ok := numericArg(args[strings.TrimPrefix(action, "set_")])
		if ok && v >= 0 && v <= 100 && ((action == "set_brightness" && (i.Type == "Dimmer" || i.Type == "Color")) || (action == "set_position" && i.Kind == "shutter")) {
			cmd = fmt.Sprintf("%.0f", v)
		}
	case "set_color":
		hue, ok := numericArg(args["hue"])
		level, valid := numericArg(args["brightness"])
		if ok && valid && i.Type == "Color" && hue >= 0 && hue <= 360 && level >= 1 && level <= 100 {
			cmd = fmt.Sprintf("%.0f,100,%.0f", hue, level)
		}
	case "set_temperature":
		if v, ok := numericArg(args["temperature"]); ok && v >= 5 && v <= 30 && i.Kind == "thermostat" {
			cmd = fmt.Sprintf("%.2f °C", v)
		}
	}
	if cmd == "" {
		return errors.New("unsupported Item command")
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	body, e := h.request(ctx, "/items/"+id, cmd)
	if e != nil {
		return e
	}
	body.Close()
	// Never equate an autoupdated Item with physical feedback.
	if s.Feedback == "" {
		return ErrApplyOutcomeUnknown
	}
	return nil
}

// Refresh selected points after every reconnect. Command and prediction
// events are deliberately excluded. Writes always bypass this cache.
func (h *OpenHAB) Watch(ctx context.Context) {
	defer h.client.CloseIdleConnections()
	for ctx.Err() == nil {
		stream, cancel := context.WithTimeout(ctx, 10*time.Minute)
		body, e := h.request(stream, "/events?topics=openhab/items/*/state", "")
		if e == nil {
			for id := range h.selected {
				if stream.Err() != nil {
					break
				}
				_, _ = h.State(stream, id)
			}
			scan := bufio.NewScanner(body)
			for scan.Scan() {
				var ev struct{ Topic, Type, Payload string }
				var p struct{ Value string }
				if !strings.HasPrefix(scan.Text(), "data:") || json.Unmarshal([]byte(scan.Text()[5:]), &ev) != nil || ev.Type != "ItemStateEvent" || json.Unmarshal([]byte(ev.Payload), &p) != nil {
					continue
				}
				parts := strings.Split(ev.Topic, "/")
				if len(parts) == 4 && parts[0] == "openhab" && parts[1] == "items" && parts[3] == "state" {
					for id, s := range h.selected {
						if id == parts[2] || s.Feedback == parts[2] {
							h.observe(parts[2], p.Value)
							break
						}
					}
				}
			}
			body.Close()
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-time.After(3 * time.Second):
		}
	}
}

type Sample struct {
	Time  int64
	State string
}

func (h *OpenHAB) History(ctx context.Context, id string, start, end time.Time) ([]Sample, error) {
	if !h.persistence || h.selected[id].Item == "" {
		return nil, errors.New("persistence disabled")
	}
	q := url.Values{"starttime": {start.Format(time.RFC3339)}, "endtime": {end.Format(time.RFC3339)}, "pageSize": {"10000"}}
	var result struct {
		Data         []Sample
		TotalRecords int
	}
	if e := h.get(ctx, "/persistence/items/"+id+"?"+q.Encode(), &result); e != nil {
		return nil, e
	}
	if len(result.Data) >= 10000 || result.TotalRecords > len(result.Data) {
		return nil, errors.New("incomplete history")
	}
	return result.Data, nil
}
func (h *OpenHAB) SampleState(id, value string) (State, error) { return parseState(h.items[id], value) }
