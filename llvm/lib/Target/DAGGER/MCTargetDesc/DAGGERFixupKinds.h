//===-- DAGGERFixupKinds.h - DAGGER Fixup Kinds -----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGERFIXUPKINDS_H
#define LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGERFIXUPKINDS_H

#include "llvm/MC/MCFixup.h"

namespace llvm {
namespace DAGGER {

enum Fixups {
  // PC-relative parcel offset fields (target = PC + field*2).
  fixup_dagger_br8 = FirstTargetFixupKind,
  fixup_dagger_br14,
  fixup_dagger_br15,
  fixup_dagger_call26,
  // Absolute immediate fields (LI48 imm26 / LI64 imm42, sign-extended).
  fixup_dagger_li26,
  fixup_dagger_li42,
  // Byte-offset fields added to a source operand (JMP48 / CALL.X).
  fixup_dagger_jmp24,
  fixup_dagger_callx32,
  // Experimental 128-bit fields: branch/call byte offset at bit 96
  // (PC-relative), LI imm64 at bit 64, jump byte offset at bit 96.
  fixup_dagger_x_br32,
  fixup_dagger_x_li64,
  fixup_dagger_x_jmp32,

  LastTargetFixupKind,
  NumTargetFixupKinds = LastTargetFixupKind - FirstTargetFixupKind
};

} // namespace DAGGER
} // namespace llvm

#endif
