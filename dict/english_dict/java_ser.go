package main

import (
	"archive/zip"
	"bufio"
	"encoding/binary"
	"io"
	"os"
	"time"
)

const (
	javaStreamMagic   uint16 = 0xACED
	javaStreamVersion uint16 = 0x0005

	tcNull         byte = 0x70
	tcReference    byte = 0x71
	tcClassDesc    byte = 0x72
	tcObject       byte = 0x73
	tcString       byte = 0x74
	tcArray        byte = 0x75
	tcEndBlockData byte = 0x78

	scWriteMethod  byte = 0x01
	scSerializable byte = 0x02

	baseWireHandle uint32 = 0x007E0000
)

var (
	suidBitSet     = [8]byte{0x6E, 0xFD, 0x88, 0x7E, 0x39, 0x34, 0xAB, 0x21}
	suidLongArray  = [8]byte{0x78, 0x20, 0x04, 0xB5, 0x12, 0xB1, 0x75, 0x93}
	suidCharArray  = [8]byte{0xB0, 0x26, 0x66, 0xB0, 0xE2, 0x5D, 0x84, 0xAC}
	suidIntArray   = [8]byte{0x4D, 0xBA, 0x60, 0x26, 0x76, 0xEA, 0xB2, 0xA5}
	suidShortArray = [8]byte{0xEF, 0x83, 0x2E, 0x06, 0xE5, 0x5D, 0xB0, 0xFA}
)

// javaObjectWriter emits a minimal subset of the Java Object Serialization Stream Protocol
// sufficient for java.util.BitSet, char[], int[], and short[].
type javaObjectWriter struct {
	w          *bufio.Writer
	err        error
	nextHandle uint32
	classDescs map[string]uint32
}

func newJavaObjectWriter(w io.Writer) *javaObjectWriter {
	jw := &javaObjectWriter{
		w:          bufio.NewWriterSize(w, 1<<20),
		nextHandle: baseWireHandle,
		classDescs: make(map[string]uint32),
	}
	jw.writeUint16(javaStreamMagic)
	jw.writeUint16(javaStreamVersion)
	return jw
}

func (jw *javaObjectWriter) allocHandle() uint32 {
	h := jw.nextHandle
	jw.nextHandle++
	return h
}

func (jw *javaObjectWriter) writeByte(b byte) {
	if jw.err != nil {
		return
	}
	jw.err = jw.w.WriteByte(b)
}

func (jw *javaObjectWriter) writeBytes(p []byte) {
	if jw.err != nil {
		return
	}
	_, jw.err = jw.w.Write(p)
}

func (jw *javaObjectWriter) writeUint16(v uint16) {
	var buf [2]byte
	binary.BigEndian.PutUint16(buf[:], v)
	jw.writeBytes(buf[:])
}

func (jw *javaObjectWriter) writeUint32(v uint32) {
	var buf [4]byte
	binary.BigEndian.PutUint32(buf[:], v)
	jw.writeBytes(buf[:])
}

func (jw *javaObjectWriter) writeUint64(v uint64) {
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], v)
	jw.writeBytes(buf[:])
}

func (jw *javaObjectWriter) writeUTF(s string) {
	jw.writeUint16(uint16(len(s)))
	jw.writeBytes([]byte(s))
}

func (jw *javaObjectWriter) writeReference(handle uint32) {
	jw.writeByte(tcReference)
	jw.writeUint32(handle)
}

func (jw *javaObjectWriter) writeArrayClassDesc(name string, suid [8]byte) {
	if h, ok := jw.classDescs[name]; ok {
		jw.writeReference(h)
		return
	}
	jw.writeByte(tcClassDesc)
	jw.writeUTF(name)
	jw.writeBytes(suid[:])
	jw.writeByte(scSerializable)
	jw.writeUint16(0) // field count
	jw.writeByte(tcEndBlockData)
	jw.writeByte(tcNull) // no superclass
	jw.classDescs[name] = jw.allocHandle()
}

func (jw *javaObjectWriter) writeBitSetClassDesc() {
	const name = "java.util.BitSet"
	if h, ok := jw.classDescs[name]; ok {
		jw.writeReference(h)
		return
	}
	jw.writeByte(tcClassDesc)
	jw.writeUTF(name)
	jw.writeBytes(suidBitSet[:])
	jw.writeByte(scWriteMethod | scSerializable)
	jw.writeUint16(1) // 1 field: long[] bits
	// Class descriptor handle is assigned before field type strings.
	jw.classDescs[name] = jw.allocHandle()

	jw.writeByte('[')
	jw.writeUTF("bits")
	jw.writeByte(tcString)
	jw.writeUTF("[J")
	jw.allocHandle() // handle for TC_STRING "[J"

	jw.writeByte(tcEndBlockData)
	jw.writeByte(tcNull) // no superclass
}

func (jw *javaObjectWriter) writeLongArray(arr []uint64) {
	jw.writeByte(tcArray)
	jw.writeArrayClassDesc("[J", suidLongArray)
	jw.allocHandle() // array instance handle
	jw.writeUint32(uint32(len(arr)))
	for _, v := range arr {
		jw.writeUint64(v)
	}
}

func (jw *javaObjectWriter) writeBitSet(bs *bitSet) {
	jw.writeByte(tcObject)
	jw.writeBitSetClassDesc()
	jw.allocHandle() // BitSet instance handle
	jw.writeLongArray(bs.trimmedWords())
	jw.writeByte(tcEndBlockData)
}

func (jw *javaObjectWriter) writeCharArray(arr []uint16) {
	jw.writeByte(tcArray)
	jw.writeArrayClassDesc("[C", suidCharArray)
	jw.allocHandle()
	jw.writeUint32(uint32(len(arr)))
	for _, v := range arr {
		jw.writeUint16(v)
	}
}

func (jw *javaObjectWriter) writeIntArray(arr []int32) {
	jw.writeByte(tcArray)
	jw.writeArrayClassDesc("[I", suidIntArray)
	jw.allocHandle()
	jw.writeUint32(uint32(len(arr)))
	for _, v := range arr {
		jw.writeUint32(uint32(v))
	}
}

func (jw *javaObjectWriter) writeShortArray(arr []int16) {
	jw.writeByte(tcArray)
	jw.writeArrayClassDesc("[S", suidShortArray)
	jw.allocHandle()
	jw.writeUint32(uint32(len(arr)))
	for _, v := range arr {
		jw.writeUint16(uint16(v))
	}
}

func (jw *javaObjectWriter) flush() error {
	if jw.err != nil {
		return jw.err
	}
	return jw.w.Flush()
}

func writeRawJavaObjects(path string, fn func(*javaObjectWriter)) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	jw := newJavaObjectWriter(f)
	fn(jw)
	if err := jw.flush(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func writeZippedJavaObjects(zipPath, entryName string, fn func(*javaObjectWriter)) error {
	f, err := os.Create(zipPath)
	if err != nil {
		return err
	}
	zw := zip.NewWriter(f)
	hdr := &zip.FileHeader{
		Name:     entryName,
		Method:   zip.Deflate,
		Modified: time.Unix(0, 0).UTC(),
	}
	w, err := zw.CreateHeader(hdr)
	if err != nil {
		_ = zw.Close()
		_ = f.Close()
		return err
	}
	jw := newJavaObjectWriter(w)
	fn(jw)
	if err := jw.flush(); err != nil {
		_ = zw.Close()
		_ = f.Close()
		return err
	}
	if err := zw.Close(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}
