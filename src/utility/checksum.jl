# A CRC32 of a buffer, zlib's, which the restart file's sections carry and
# which names a gas by its tables.

using Zlib_jll

# The CRC32 of the first nbytes of buf, continuing crc. Fed to zlib in chunks,
# because its C API takes a length that wraps beyond 4 GB.
function _crc32(crc::UInt32, buf, nbytes::Integer)
  nbytes <= 0 && return crc
  GC.@preserve buf begin
    p   = convert(Ptr{UInt8}, pointer(buf))
    off = 0
    while off < nbytes
      m = min(1 << 30, nbytes - off)
      crc = UInt32(ccall((:crc32, libz), Culong, (Culong, Ptr{UInt8}, Cuint),
                         Culong(crc), p + off, Cuint(m)))
      off += m
    end
  end
  return crc
end

# The CRC32 of an array's bytes, continuing crc.
crc32Of(crc::UInt32, a::Array) = _crc32(crc, a, sizeof(a))
crc32Of(crc::UInt32, s::String) = _crc32(crc, codeunits(s), ncodeunits(s))
