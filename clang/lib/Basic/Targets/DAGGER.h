//===--- DAGGER.h - Declare DAGGER target feature support -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DAGGER (dagger64-unknown-elf): 64-bit little-endian bare-metal target.
// LP64, long double is double (ABI v1). Data layout is pinned by the
// backend (e-m:e-p:64:64-i64:64-i128:128-n64-S128).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_BASIC_TARGETS_DAGGER_H
#define LLVM_CLANG_LIB_BASIC_TARGETS_DAGGER_H

#include "clang/Basic/TargetInfo.h"
#include "clang/Basic/TargetOptions.h"
#include "llvm/Support/Compiler.h"
#include "llvm/TargetParser/Triple.h"

namespace clang {
namespace targets {

class LLVM_LIBRARY_VISIBILITY DAGGER64TargetInfo : public TargetInfo {
public:
  DAGGER64TargetInfo(const llvm::Triple &Triple, const TargetOptions &Opts)
      : TargetInfo(Triple) {
    NoAsmVariants = true;
    PointerWidth = PointerAlign = 64;
    IntWidth = IntAlign = 32;
    LongWidth = LongAlign = 64;
    LongLongWidth = LongLongAlign = 64;
    FloatWidth = FloatAlign = 32;
    DoubleWidth = DoubleAlign = 64;
    // ABI v1: long double is double.
    LongDoubleWidth = LongDoubleAlign = 64;
    LongDoubleFormat = &llvm::APFloat::IEEEdouble();
    SizeType = UnsignedLong;
    PtrDiffType = SignedLong;
    IntPtrType = SignedLong;
    Int64Type = SignedLong;
    WCharType = SignedInt;
    WIntType = UnsignedInt;
    Char16Type = UnsignedShort;
    Char32Type = UnsignedInt;
    SuitableAlign = 128;
    // No TLS relocation exists yet (backend rejects thread-local globals);
    // make the front end diagnose it instead of emitting them.
    TLSSupported = false;
    // No atomic instructions in v1: force __atomic libcalls so use is a
    // loud link-time absence, not a silent non-atomic lowering.
    MaxAtomicPromoteWidth = MaxAtomicInlineWidth = 0;
    resetDataLayout();
  }

  void getTargetDefines(const LangOptions &Opts,
                        MacroBuilder &Builder) const override;

  bool isValidCPUName(StringRef Name) const override {
    return Name == "generic";
  }
  void fillValidCPUList(SmallVectorImpl<StringRef> &Values) const override {
    Values.push_back("generic");
  }
  bool setCPU(StringRef Name) override { return isValidCPUName(Name); }

  bool hasFeature(StringRef Feature) const override { return false; }

  ArrayRef<const char *> getGCCRegNames() const override { return {}; }
  ArrayRef<GCCRegAlias> getGCCRegAliases() const override { return {}; }

  BuiltinVaListKind getBuiltinVaListKind() const override {
    // ABI v1: va_list is a plain pointer over the contiguous slot array.
    return VoidPtrBuiltinVaList;
  }

  llvm::SmallVector<Builtin::InfosShard> getTargetBuiltins() const override {
    return {};
  }

  bool validateAsmConstraint(const char *&Name,
                             TargetInfo::ConstraintInfo &Info) const override {
    // No register operands exist to constrain; inline asm with register
    // constraints is unsupported (memory/clobber-only asm still parses).
    return false;
  }

  std::string_view getClobbers() const override { return ""; }

  bool hasBitIntType() const override { return true; }
};

} // namespace targets
} // namespace clang

#endif
