#pragma once

#include "target.h"
#include "llvm/ADT/StringExtras.h"

namespace {
enum class IRDirection { ToLLVM, ToSDK };

inline bool isIRNameChar(char c) {
  return isAlnum(c) || StringRef("-._$@%#!").contains(c);
}
#ifdef FLAGPRISM_AMD_RECORDER
constexpr bool OmitNoCreateUndef = true;
#else
constexpr bool OmitNoCreateUndef = false;
#endif

// The SDK and upstream LLVM spell a few IR tokens differently. Treat quoted
// data, comments and named values as opaque: they can contain the same words.
inline std::string translateTargetIR(StringRef ir, IRDirection direction) {
  const bool toSDK = direction == IRDirection::ToSDK;
  if (!toSDK && KernelSpelling.empty())
    return ir.str();
  StringRef from = toSDK ? StringRef("ptx_kernel") : StringRef(KernelSpelling);
  StringRef to = toSDK ? StringRef(KernelSpelling) : StringRef("ptx_kernel");
  std::string result;
  raw_string_ostream out(result);
  bool functionPrefix = false;
  bool attributeGroup = false;
  while (!ir.empty()) {
    size_t n = 1;
    if (ir.front() == '"') {
      // LLVM quotes are escaped as hex bytes, never as a literal quote.
      size_t end = ir.find('"', 1);
      n = end == StringRef::npos ? ir.size() : end + 1;
    } else if (ir.front() == ';') {
      n = ir.take_until([](char c) { return c == '\n' || c == '\r'; }).size();
    } else if (ir.starts_with("/*")) {
      size_t end = ir.find("*/", 2);
      n = end == StringRef::npos ? ir.size() : end + 2;
    } else if (isIRNameChar(ir.front())) {
      auto word = ir.take_while(isIRNameChar);
      n = word.size();
      if (word == "define" || word == "declare")
        functionPrefix = true;
      else if (word.starts_with("@"))
        functionPrefix = false;
      else if (functionPrefix && !KernelSpelling.empty() && word == from) {
        out << to;
        ir = ir.drop_front(n);
        continue;
      } else if (toSDK && word == "captures" &&
                 ir.substr(n).starts_with("(none)")) {
        out << "nocapture";
        ir = ir.drop_front(n + StringRef("(none)").size());
        continue;
      } else if (word == "attributes") {
        attributeGroup = true;
      } else if (OmitNoCreateUndef && toSDK && attributeGroup &&
                 word == "nocreateundeforpoison") {
        // LLVM 22 adds an optional assertion that the packaged ROCm parser
        // lacks.
        ir = ir.drop_front(n);
        ir.consume_front(" ");
        continue;
      }
    } else if (ir.front() == '}') {
      attributeGroup = false;
    }
    out << ir.take_front(n);
    ir = ir.drop_front(n);
  }
  return result;
}
} // namespace
