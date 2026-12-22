//===--- DAGGER.cpp - Implement DAGGER target feature support -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGER.h"
#include "clang/Basic/MacroBuilder.h"

using namespace clang;
using namespace clang::targets;

void DAGGER64TargetInfo::getTargetDefines(const LangOptions &Opts,
                                          MacroBuilder &Builder) const {
  Builder.defineMacro("__dagger__");
  Builder.defineMacro("__dagger64__");
  Builder.defineMacro("__DAGGER__");
  // LP64 data model (long and pointer are 64-bit).
  Builder.defineMacro("_LP64");
  Builder.defineMacro("__LP64__");
}
