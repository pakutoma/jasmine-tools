//go:build !windows

package main

import (
	"os"
	"syscall"
)

func mmapReadOnly(f *os.File, size int64) []byte {
	data, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	check(err)
	return data
}
