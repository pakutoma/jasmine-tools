package main

import (
	"os"

	"golang.org/x/sys/unix"
)

// Android's shell SELinux policy can reject hard links even within its own directory.
func publishReplay(partial, dest string) error {
	err := unix.Renameat2(unix.AT_FDCWD, partial, unix.AT_FDCWD, dest, unix.RENAME_NOREPLACE)
	if err != nil {
		return &os.LinkError{Op: "renameat2", Old: partial, New: dest, Err: err}
	}
	return nil
}
