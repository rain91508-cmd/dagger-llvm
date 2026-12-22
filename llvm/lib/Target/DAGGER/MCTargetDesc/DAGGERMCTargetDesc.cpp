//===-- DAGGERMCTargetDesc.cpp - DAGGER Target Descriptions ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERMCTargetDesc.h"
#include "DAGGERInstPrinter.h"
#include "DAGGERMCAsmInfo.h"
#include "TargetInfo/DAGGERTargetInfo.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"

using namespace llvm;

#define GET_INSTRINFO_MC_DESC
#include "DAGGERGenInstrInfo.inc"

#define GET_SUBTARGETINFO_MC_DESC
#include "DAGGERGenSubtargetInfo.inc"

#define GET_REGINFO_MC_DESC
#include "DAGGERGenRegisterInfo.inc"

int llvm::daggerLaneLimit(const MCSubtargetInfo &STI) {
  if (STI.hasFeature(DAGGER::FeatureLanes1)) return 1;
  if (STI.hasFeature(DAGGER::FeatureLanes2)) return 2;
  if (STI.hasFeature(DAGGER::FeatureLanes3)) return 3;
  if (STI.hasFeature(DAGGER::FeatureLanes4)) return 4;
  if (STI.hasFeature(DAGGER::FeatureLanes5)) return 5;
  if (STI.hasFeature(DAGGER::FeatureLanes6)) return 6;
  if (STI.hasFeature(DAGGER::FeatureLanes7)) return 7;
  return 8;
}

static MCInstrInfo *createDAGGERMCInstrInfo() {
  MCInstrInfo *X = new MCInstrInfo();
  InitDAGGERMCInstrInfo(X);
  return X;
}

static MCRegisterInfo *createDAGGERMCRegisterInfo(const Triple &TT) {
  MCRegisterInfo *X = new MCRegisterInfo();
  InitDAGGERMCRegisterInfo(X, DAGGER::DUMMY);
  return X;
}

static MCAsmInfo *createDAGGERMCAsmInfo(const MCRegisterInfo &MRI,
                                        const Triple &TT,
                                        const MCTargetOptions &Options) {
  return new DAGGERMCAsmInfo(TT, Options);
}

static MCSubtargetInfo *
createDAGGERMCSubtargetInfo(const Triple &TT, StringRef CPU, StringRef FS) {
  return createDAGGERMCSubtargetInfoImpl(TT, CPU, /*TuneCPU*/ CPU, FS);
}

static MCInstPrinter *createDAGGERMCInstPrinter(const Triple &T,
                                                unsigned SyntaxVariant,
                                                const MCAsmInfo &MAI,
                                                const MCInstrInfo &MII,
                                                const MCRegisterInfo &MRI) {
  if (SyntaxVariant == 0)
    return new DAGGERInstPrinter(MAI, MII, MRI);
  return nullptr;
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeDAGGERTargetMC() {
  Target &T = getTheDAGGERTarget();

  TargetRegistry::RegisterMCAsmInfo(T, createDAGGERMCAsmInfo);
  TargetRegistry::RegisterMCInstrInfo(T, createDAGGERMCInstrInfo);
  TargetRegistry::RegisterMCRegInfo(T, createDAGGERMCRegisterInfo);
  TargetRegistry::RegisterMCSubtargetInfo(T, createDAGGERMCSubtargetInfo);
  TargetRegistry::RegisterMCInstPrinter(T, createDAGGERMCInstPrinter);
  TargetRegistry::RegisterMCCodeEmitter(T, createDAGGERMCCodeEmitter);
  TargetRegistry::RegisterMCAsmBackend(T, createDAGGERMCAsmBackend);
}
