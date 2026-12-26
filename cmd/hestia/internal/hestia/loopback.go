package hestia

import (
	"context"
	"net"
	"net/http"
	"sync"
	"time"
)

// ServeLoopback lets the desktop host share its resident models with the
// existing web client. The satellite listener never mounts these routes.
func (r *Runtime) ServeLoopback(cfg Config) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	listener, e := net.Listen("tcp", cfg.Listen)
	if e != nil {
		return e
	}
	ctx, cancel := context.WithCancel(context.Background())
	handler := NewHandler(r.App)
	var gate sync.RWMutex
	slots := make(chan struct{}, 12)
	server := &http.Server{ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, IdleTimeout: time.Minute,
		BaseContext: func(net.Listener) context.Context { return ctx },
		Handler: http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
			gate.RLock()
			defer gate.RUnlock()
			if ctx.Err() != nil {
				w.WriteHeader(503)
				return
			}
			select {
			case slots <- struct{}{}:
				defer func() { <-slots }()
			default:
				w.WriteHeader(429)
				return
			}
			handler.ServeHTTP(w, q)
		})}
	go server.Serve(listener)
	r.closers = append(r.closers, func() error {
		cancel()
		err := server.Close()
		gate.Lock()
		gate.Unlock()
		return err
	})
	return nil
}
