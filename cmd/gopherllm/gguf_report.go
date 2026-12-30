package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func writeGGUFReport(out io.Writer, path string, g *gopherllm.GGUFFile, tok *gopherllm.Tokenizer, size int64, cfg cliConfig) error {
	opts := cfg.reportOptions
	if cfg.compareGGUF != "" {
		other, _, err := gopherllm.ReadGGUFHeader(cfg.compareGGUF)
		if err != nil {
			return fmt.Errorf("comparison file: %w", err)
		}
		opts.Compare = other
	}
	r, err := gopherllm.BuildGGUFReport(g, tok, size, opts)
	if err != nil {
		return err
	}
	if cfg.analyzeJSON {
		if err := json.NewEncoder(out).Encode(r); err != nil {
			return err
		}
	} else {
		w := bufio.NewWriter(out)
		fmt.Fprintf(w, "file:           %s (%d bytes)\n", path, size)
		r.Summary.WriteText(w)
		writeStorageReport(w, r, cfg)
		if r.Comparison != nil {
			fmt.Fprintf(w, "compare with:   %s\n", cfg.compareGGUF)
			r.Comparison.WriteText(w)
		}
		if err := w.Flush(); err != nil {
			return err
		}
	}
	if cfg.checkGGUF && !r.Layout.Complete {
		return fmt.Errorf("GGUF layout check incomplete or invalid (%d errors, %d warnings)", r.Layout.Errors, r.Layout.Warnings)
	}
	return nil
}

func writeStorageReport(w io.Writer, r *gopherllm.GGUFReport, cfg cliConfig) {
	l := r.Layout
	if l.SplitCount > 1 {
		fmt.Fprintf(w, "shard:          %d of %d (this file only)\n", l.SplitIndex+1, l.SplitCount)
	}
	fmt.Fprintf(w, "layout:         %d tensors, %d metadata keys, %d-byte alignment\n", r.TensorCount, r.MetadataCount, l.Alignment)
	fmt.Fprintf(w, "bytes:          header %d, known tensor data %d", l.HeaderBytes, l.TensorBytes)
	if l.Complete {
		fmt.Fprintf(w, ", padding %d, gaps %d, trailing %d", l.PaddingBytes, l.GapBytes, l.TrailingBytes)
	}
	fmt.Fprintf(w, "\nlayout check:   %d errors, %d warnings (complete: %t)\n", l.Errors, l.Warnings, l.Complete)
	for _, issue := range l.Issues {
		fmt.Fprintf(w, "  %s [%s] %s %s\n", issue.Severity, issue.Code, issue.Tensor, issue.Message)
	}
	if n := l.Errors + l.Warnings - len(l.Issues); n > 0 {
		fmt.Fprintf(w, "  ... %d more findings\n", n)
	}
	if kv := r.KV; kv != nil {
		fmt.Fprintf(w, "kv cache at %d tokens: F32 %d bytes, F16 %d bytes", kv.ContextTokens, kv.F32Bytes, kv.F16Bytes)
		if kv.I8Bytes > 0 {
			fmt.Fprintf(w, ", I8 %d bytes", kv.I8Bytes)
		}
		fmt.Fprintln(w)
	}
	groups := func(title string, groups []gopherllm.GGUFStorageGroup) {
		fmt.Fprintln(w, title)
		for _, g := range groups {
			fmt.Fprintf(w, "  %-16s %5d tensors  %14d bytes  %s", g.Name, g.Tensors, g.Bytes, strings.Join(g.Types, ", "))
			if g.UnknownSizes > 0 {
				fmt.Fprintf(w, " (%d unknown sizes)", g.UnknownSizes)
			}
			fmt.Fprintln(w)
		}
	}
	groups("storage by component:", r.Components)
	if cfg.analyzeLayers {
		groups("storage by block:", r.Blocks)
	}
	if o := cfg.reportOptions; o.TensorFilter != "" || o.Limit != 0 || o.Offset != 0 {
		fmt.Fprintf(w, "matching tensors: %d (offset %d, showing %d)\n", r.Matches, r.Offset, len(r.Tensors))
		for _, t := range r.Tensors {
			size := "unknown"
			if t.Bytes != nil {
				size = fmt.Sprint(*t.Bytes)
			}
			fmt.Fprintf(w, "  %-38s %-8s dims=%v bytes=%s offset=%d\n", t.Name, t.Type, t.Dims, size, t.Offset)
		}
	}
}
