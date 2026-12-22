//===-- DAGGERMCAsmInfo.cpp - DAGGER asm properties -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERMCAsmInfo.h"
using namespace llvm;

void DAGGERMCAsmInfo::anchor() {}

DAGGERMCAsmInfo::DAGGERMCAsmInfo(const Triple &TT,
                                 const MCTargetOptions &Options)
    : MCAsmInfoELF(Options) {
  CodePointerSize = 8;
  CalleeSaveStackSlotSize = 8;
  CommentString = "#";
  AlignmentIsInBytes = true;
  UsesELFSectionDirectiveForBSS = true;
  SupportsDebugInformation = true;
  ExceptionsType = ExceptionHandling::DwarfCFI;
  // Instructions are 2-byte parcels; the minimum instruction length is 2.
  MinInstAlignment = 2;
}
