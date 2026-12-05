//go:build !android

package main

import "os"

// The caller removes the temporary name after publishing the completed file.
func publishReplay(partial, dest string) error {
	return os.Link(partial, dest)
}
