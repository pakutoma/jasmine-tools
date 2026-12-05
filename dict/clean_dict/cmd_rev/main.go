package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: clean_rev <build-rev-dict|viterbi-recal> [args...]")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "build-rev-dict":
		cmdBuildRevDict(os.Args[2:])
	case "viterbi-recal":
		cmdViterbiRecal(os.Args[2:])
	default:
		fmt.Fprintln(os.Stderr, "unknown command:", os.Args[1])
		os.Exit(2)
	}
}
