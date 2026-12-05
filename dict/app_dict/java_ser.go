package main

import (
	"archive/zip"
	"bufio"
	"encoding/binary"
	"fmt"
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
	jw.writeUint16(0)
	jw.writeByte(tcEndBlockData)
	jw.writeByte(tcNull)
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
	jw.writeUint16(1)
	jw.classDescs[name] = jw.allocHandle()

	jw.writeByte('[')
	jw.writeUTF("bits")
	jw.writeByte(tcString)
	jw.writeUTF("[J")
	jw.allocHandle()

	jw.writeByte(tcEndBlockData)
	jw.writeByte(tcNull)
}

func (jw *javaObjectWriter) writeLongArray(arr []uint64) {
	jw.writeByte(tcArray)
	jw.writeArrayClassDesc("[J", suidLongArray)
	jw.allocHandle()
	jw.writeUint32(uint32(len(arr)))
	for _, v := range arr {
		jw.writeUint64(v)
	}
}

func (jw *javaObjectWriter) writeBitSet(bs *bitSet) {
	jw.writeByte(tcObject)
	jw.writeBitSetClassDesc()
	jw.allocHandle()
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

// javaObjectReader decodes the minimal subset of Java Object Serialization streams
// (java.util.BitSet, long[], char[], int[], short[]) used by Jasmine dictionary assets.
type javaObjectReader struct {
	r       *bufio.Reader
	handles []any
}

type javaClassDesc struct {
	name  string
	flags byte
}

func newJavaObjectReader(r io.Reader) (*javaObjectReader, error) {
	jr := &javaObjectReader{r: bufio.NewReaderSize(r, 1<<20)}
	magic, err := jr.readUint16()
	if err != nil {
		return nil, err
	}
	version, err := jr.readUint16()
	if err != nil {
		return nil, err
	}
	if magic != javaStreamMagic || version != javaStreamVersion {
		return nil, fmt.Errorf("invalid Java serialization header: magic=0x%04x version=0x%04x", magic, version)
	}
	return jr, nil
}

func (jr *javaObjectReader) allocHandle(v any) int {
	idx := len(jr.handles)
	jr.handles = append(jr.handles, v)
	return idx
}

func (jr *javaObjectReader) getHandle(h uint32) (any, error) {
	if h < baseWireHandle {
		return nil, fmt.Errorf("invalid handle 0x%08x", h)
	}
	idx := int(h - baseWireHandle)
	if idx < 0 || idx >= len(jr.handles) {
		return nil, fmt.Errorf("handle out of range: 0x%08x (count=%d)", h, len(jr.handles))
	}
	return jr.handles[idx], nil
}

func (jr *javaObjectReader) readByte() (byte, error) { return jr.r.ReadByte() }

func (jr *javaObjectReader) readFull(p []byte) error {
	_, err := io.ReadFull(jr.r, p)
	return err
}

func (jr *javaObjectReader) readUint16() (uint16, error) {
	var buf [2]byte
	if err := jr.readFull(buf[:]); err != nil {
		return 0, err
	}
	return binary.BigEndian.Uint16(buf[:]), nil
}

func (jr *javaObjectReader) readUint32() (uint32, error) {
	var buf [4]byte
	if err := jr.readFull(buf[:]); err != nil {
		return 0, err
	}
	return binary.BigEndian.Uint32(buf[:]), nil
}

func (jr *javaObjectReader) readUint64() (uint64, error) {
	var buf [8]byte
	if err := jr.readFull(buf[:]); err != nil {
		return 0, err
	}
	return binary.BigEndian.Uint64(buf[:]), nil
}

func (jr *javaObjectReader) readUTF() (string, error) {
	n, err := jr.readUint16()
	if err != nil {
		return "", err
	}
	buf := make([]byte, n)
	if err := jr.readFull(buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func (jr *javaObjectReader) readStringObject() (string, error) {
	tc, err := jr.readByte()
	if err != nil {
		return "", err
	}
	switch tc {
	case tcString:
		s, err := jr.readUTF()
		if err != nil {
			return "", err
		}
		jr.allocHandle(s)
		return s, nil
	case tcReference:
		h, err := jr.readUint32()
		if err != nil {
			return "", err
		}
		v, err := jr.getHandle(h)
		if err != nil {
			return "", err
		}
		s, ok := v.(string)
		if !ok {
			return "", fmt.Errorf("handle 0x%08x is not string", h)
		}
		return s, nil
	default:
		return "", fmt.Errorf("unexpected string tc=0x%02x", tc)
	}
}

func (jr *javaObjectReader) readClassDesc() (*javaClassDesc, error) {
	tc, err := jr.readByte()
	if err != nil {
		return nil, err
	}
	switch tc {
	case tcNull:
		return nil, nil
	case tcReference:
		h, err := jr.readUint32()
		if err != nil {
			return nil, err
		}
		v, err := jr.getHandle(h)
		if err != nil {
			return nil, err
		}
		cd, ok := v.(*javaClassDesc)
		if !ok {
			return nil, fmt.Errorf("handle 0x%08x is not classDesc", h)
		}
		return cd, nil
	case tcClassDesc:
		name, err := jr.readUTF()
		if err != nil {
			return nil, err
		}
		var suid [8]byte
		if err := jr.readFull(suid[:]); err != nil {
			return nil, err
		}
		flags, err := jr.readByte()
		if err != nil {
			return nil, err
		}
		fieldCount, err := jr.readUint16()
		if err != nil {
			return nil, err
		}
		cd := &javaClassDesc{name: name, flags: flags}
		jr.allocHandle(cd)
		for i := 0; i < int(fieldCount); i++ {
			typeCode, err := jr.readByte()
			if err != nil {
				return nil, err
			}
			if _, err := jr.readUTF(); err != nil {
				return nil, err
			}
			if typeCode == '[' || typeCode == 'L' {
				if _, err := jr.readStringObject(); err != nil {
					return nil, err
				}
			}
		}
		endTc, err := jr.readByte()
		if err != nil {
			return nil, err
		}
		if endTc != tcEndBlockData {
			return nil, fmt.Errorf("expected TC_ENDBLOCKDATA in classDesc %q, got 0x%02x", name, endTc)
		}
		if _, err := jr.readClassDesc(); err != nil {
			return nil, err
		}
		return cd, nil
	default:
		return nil, fmt.Errorf("unexpected classDesc tc=0x%02x", tc)
	}
}

func (jr *javaObjectReader) readObject() (any, error) {
	tc, err := jr.readByte()
	if err != nil {
		return nil, err
	}
	switch tc {
	case tcNull:
		return nil, nil
	case tcReference:
		h, err := jr.readUint32()
		if err != nil {
			return nil, err
		}
		return jr.getHandle(h)
	case tcArray:
		cd, err := jr.readClassDesc()
		if err != nil {
			return nil, err
		}
		if cd == nil {
			return nil, fmt.Errorf("null array classDesc")
		}
		handleIdx := jr.allocHandle(nil)
		length, err := jr.readUint32()
		if err != nil {
			return nil, err
		}
		n := int(length)
		var arr any
		switch cd.name {
		case "[S":
			out := make([]int16, n)
			for i := 0; i < n; i++ {
				v, err := jr.readUint16()
				if err != nil {
					return nil, err
				}
				out[i] = int16(v)
			}
			arr = out
		case "[I":
			out := make([]int32, n)
			for i := 0; i < n; i++ {
				v, err := jr.readUint32()
				if err != nil {
					return nil, err
				}
				out[i] = int32(v)
			}
			arr = out
		case "[C":
			out := make([]uint16, n)
			for i := 0; i < n; i++ {
				v, err := jr.readUint16()
				if err != nil {
					return nil, err
				}
				out[i] = v
			}
			arr = out
		case "[J":
			out := make([]uint64, n)
			for i := 0; i < n; i++ {
				v, err := jr.readUint64()
				if err != nil {
					return nil, err
				}
				out[i] = v
			}
			arr = out
		default:
			return nil, fmt.Errorf("unsupported array type %q", cd.name)
		}
		jr.handles[handleIdx] = arr
		return arr, nil
	case tcObject:
		cd, err := jr.readClassDesc()
		if err != nil {
			return nil, err
		}
		if cd == nil || cd.name != "java.util.BitSet" {
			name := "<nil>"
			if cd != nil {
				name = cd.name
			}
			return nil, fmt.Errorf("unsupported object type %q", name)
		}
		handleIdx := jr.allocHandle(nil)
		wordsAny, err := jr.readObject()
		if err != nil {
			return nil, err
		}
		words, ok := wordsAny.([]uint64)
		if !ok {
			return nil, fmt.Errorf("BitSet bits field is not []uint64")
		}
		if cd.flags&scWriteMethod != 0 {
			endTc, err := jr.readByte()
			if err != nil {
				return nil, err
			}
			if endTc != tcEndBlockData {
				return nil, fmt.Errorf("expected TC_ENDBLOCKDATA after BitSet, got 0x%02x", endTc)
			}
		}
		bs := &bitSet{words: words}
		jr.handles[handleIdx] = bs
		return bs, nil
	default:
		return nil, fmt.Errorf("unexpected object tc=0x%02x", tc)
	}
}

func (jr *javaObjectReader) readShortArray() ([]int16, error) {
	v, err := jr.readObject()
	if err != nil {
		return nil, err
	}
	out, ok := v.([]int16)
	if !ok {
		return nil, fmt.Errorf("expected []int16, got %T", v)
	}
	return out, nil
}

func (jr *javaObjectReader) readIntArray() ([]int32, error) {
	v, err := jr.readObject()
	if err != nil {
		return nil, err
	}
	out, ok := v.([]int32)
	if !ok {
		return nil, fmt.Errorf("expected []int32, got %T", v)
	}
	return out, nil
}

func (jr *javaObjectReader) readCharArray() ([]uint16, error) {
	v, err := jr.readObject()
	if err != nil {
		return nil, err
	}
	out, ok := v.([]uint16)
	if !ok {
		return nil, fmt.Errorf("expected []uint16, got %T", v)
	}
	return out, nil
}

func (jr *javaObjectReader) readBitSet() (*bitSet, error) {
	v, err := jr.readObject()
	if err != nil {
		return nil, err
	}
	out, ok := v.(*bitSet)
	if !ok {
		return nil, fmt.Errorf("expected *bitSet, got %T", v)
	}
	return out, nil
}

func readRawJavaObjects(path string, fn func(*javaObjectReader) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	jr, err := newJavaObjectReader(f)
	if err != nil {
		return err
	}
	return fn(jr)
}

func readZippedJavaObjects(zipPath string, fn func(*javaObjectReader) error) error {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer zr.Close()
	if len(zr.File) == 0 {
		return fmt.Errorf("empty zip: %s", zipPath)
	}
	rc, err := zr.File[0].Open()
	if err != nil {
		return err
	}
	defer rc.Close()
	jr, err := newJavaObjectReader(rc)
	if err != nil {
		return err
	}
	return fn(jr)
}
