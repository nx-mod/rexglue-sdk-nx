#include <rex/platform.h>

static_assert(!REX_PLATFORM_WIN32, "This file is POSIX-only");

#include <cerrno>
#include <cstdint>
#include <string>

#if !REX_PLATFORM_SWITCH
#include <iconv.h>
#endif

#include <rex/string/text.h>

#if REX_PLATFORM_SWITCH

// Without portlibs' libiconv, one more package to install for the names of Japanese titles alone. ASCII, the same in both
// encodings, goes through; the half-width katakana too; the two-byte characters become '?'.
namespace rex::string {

std::string ShiftJISToUTF8(const std::string_view source) {
  std::string result;
  result.reserve(source.size());
  for (size_t i = 0; i < source.size(); ++i) {
    const u8 c = static_cast<u8>(source[i]);
    if (c < 0x80) {
      result.push_back(static_cast<char>(c));
    } else if (c >= 0xA1 && c <= 0xDF) {
      const u32 point = 0xFF61u + (c - 0xA1u);
      result.push_back(static_cast<char>(0xE0u | (point >> 12)));
      result.push_back(static_cast<char>(0x80u | ((point >> 6) & 0x3Fu)));
      result.push_back(static_cast<char>(0x80u | (point & 0x3Fu)));
    } else {
      result.push_back('?');
      ++i;  // the second byte
    }
  }
  return result;
}

std::string UTF8ToShiftJIS(const std::string_view source) {
  std::string result;
  result.reserve(source.size());
  for (size_t i = 0; i < source.size();) {
    const u8 c = static_cast<u8>(source[i]);
    size_t length = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
    length = length < source.size() - i ? length : source.size() - i;
    if (c < 0x80) {
      result.push_back(static_cast<char>(c));
    } else {
      u32 point = 0;
      if (length == 3) {
        point = ((c & 0x0Fu) << 12) | ((static_cast<u8>(source[i + 1]) & 0x3Fu) << 6) |
                (static_cast<u8>(source[i + 2]) & 0x3Fu);
      }
      result.push_back(point >= 0xFF61u && point <= 0xFF9Fu ? static_cast<char>(point - 0xFF61u + 0xA1u) : '?');
    }
    i += length;
  }
  return result;
}

}  // namespace rex::string

#else

namespace rex::string {

namespace {

bool IsInvalidConverter(iconv_t converter) {
  return reinterpret_cast<std::uintptr_t>(converter) == ~std::uintptr_t{0};
}

size_t UTF8SequenceLength(u8 lead, size_t available) {
  size_t length = 1;
  if (lead >= 0xF0 && lead <= 0xF7) {
    length = 4;
  } else if (lead >= 0xE0) {
    length = lead <= 0xEF ? 3 : 1;
  } else if (lead >= 0xC0) {
    length = 2;
  }
  return length < available ? length : available;
}

std::string Convert(const char* to, const char* from, const std::string_view source,
                    bool utf8_source) {
  if (source.empty()) {
    return {};
  }
  const iconv_t converter = iconv_open(to, from);
  if (IsInvalidConverter(converter)) {
    return std::string(source);
  }
  std::string result;
  char* in = const_cast<char*>(source.data());
  size_t in_left = source.size();
  char buffer[1024];
  while (in_left > 0) {
    char* out = buffer;
    size_t out_left = sizeof(buffer);
    const size_t status = iconv(converter, &in, &in_left, &out, &out_left);
    const int error = errno;
    result.append(buffer, static_cast<size_t>(out - buffer));
    if (status != static_cast<size_t>(-1)) {
      break;
    }
    if (error == E2BIG) {
      continue;
    }
    if (error != EILSEQ && error != EINVAL) {
      iconv_close(converter);
      return std::string(source);
    }
    size_t skipped = 1;
    if (utf8_source) {
      skipped = error == EINVAL ? in_left : UTF8SequenceLength(static_cast<u8>(*in), in_left);
      result.push_back('?');
    }
    in += skipped;
    in_left -= skipped;
  }
  iconv_close(converter);
  return result;
}

}  // namespace

std::string ShiftJISToUTF8(const std::string_view source) {
  return Convert("UTF-8", "CP932", source, false);
}

std::string UTF8ToShiftJIS(const std::string_view source) {
  return Convert("CP932", "UTF-8", source, true);
}

}  // namespace rex::string

#endif  // REX_PLATFORM_SWITCH
