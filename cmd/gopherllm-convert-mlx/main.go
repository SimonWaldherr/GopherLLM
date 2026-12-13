// Command gopherllm-convert-mlx imports supported MLX-LM checkpoints into GGUF.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/SimonWaldherr/GopherLLM/internal/mlximport"
)

func main() {
	in := flag.String("in", "", "local MLX-LM checkpoint directory")
	out := flag.String("out", "", "new GGUF file to create")
	flag.Parse()
	if *in == "" || *out == "" || flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}
	if err := mlximport.Convert(*in, *out); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Printf("Wrote %s\n", *out)
}
