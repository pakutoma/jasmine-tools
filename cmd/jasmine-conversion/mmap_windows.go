//go:build windows

package main

import (
	"os"
	"syscall"
	"unsafe"
)

func mmapReadOnly(f *os.File, size int64) []byte {
	h, err := syscall.CreateFileMapping(syscall.Handle(f.Fd()), nil, syscall.PAGE_READONLY, 0, 0, nil)
	check(err)
	addr, err := syscall.MapViewOfFile(h, syscall.FILE_MAP_READ, 0, 0, 0)
	check(err)
	return unsafe.Slice((*byte)(unsafe.Pointer(addr)), size)
}
