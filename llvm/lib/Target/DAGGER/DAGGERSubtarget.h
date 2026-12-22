//===-- DAGGERSubtarget.h - DAGGER Subtarget ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERSUBTARGET_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERSUBTARGET_H

#include "DAGGERFrameLowering.h"
#include "DAGGERISelLowering.h"
#include "DAGGERInstrInfo.h"
#include "llvm/CodeGen/GlobalISel/CallLowering.h"
#include "llvm/CodeGen/GlobalISel/InstructionSelector.h"
#include "llvm/CodeGen/GlobalISel/LegalizerInfo.h"
#include "llvm/CodeGen/RegisterBankInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/MC/MCInstrItineraries.h"

#define GET_SUBTARGETINFO_HEADER
#include "DAGGERGenSubtargetInfo.inc"

namespace llvm {

class DAGGERTargetMachine;

class DAGGERSubtarget : public DAGGERGenSubtargetInfo {
  virtual void anchor();

  InstrItineraryData InstrItins;
  const DAGGERTargetMachine &TM;
  DAGGERRegisterInfo RegisterInfo;
  DAGGERInstrInfo InstrInfo;
  DAGGERFrameLowering FrameLowering;
  DAGGERTargetLowering TLInfo;
  Triple TargetTriple;

  std::unique_ptr<CallLowering> CallLoweringInfo;
  std::unique_ptr<InstructionSelector> InstSelector;
  std::unique_ptr<LegalizerInfo> Legalizer;
  std::unique_ptr<RegisterBankInfo> RegBankInfo;

public:
  // Implemented lane count assumed by MC validation; +lanesN narrows
  // it. SubtargetFeature values max-combine into this field, so the
  // default is 0 = encoding maximum 8 (allocator interprets), as
  // with FiberBudget below; an initial 8 would make +lanesN a no-op
  // in codegen (stage 4d).
  // Fiber registers per lane the allocator may use (ruling D3).
  // SubtargetFeature values max-combine into this field, so the
  // default is 0 = encoding maximum 32 (allocator interprets).
  unsigned LaneLimit = 0;
  unsigned FiberBudget = 0;

  DAGGERSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                  const DAGGERTargetMachine &TM);
  ~DAGGERSubtarget() override;

  void ParseSubtargetFeatures(StringRef CPU, StringRef TuneCPU, StringRef FS);

  const Triple &getTargetTriple() const { return TargetTriple; }

  const DAGGERInstrInfo *getInstrInfo() const override { return &InstrInfo; }
  const DAGGERFrameLowering *getFrameLowering() const override {
    return &FrameLowering;
  }
  const DAGGERRegisterInfo *getRegisterInfo() const override {
    return &RegisterInfo;
  }
  const DAGGERTargetLowering *getTargetLowering() const override {
    return &TLInfo;
  }
  const InstrItineraryData *getInstrItineraryData() const override {
    return &InstrItins;
  }

  const CallLowering *getCallLowering() const override;
  InstructionSelector *getInstructionSelector() const override;
  const LegalizerInfo *getLegalizerInfo() const override;
  const RegisterBankInfo *getRegBankInfo() const override;

  void initLibcallLoweringInfo(LibcallLoweringInfo &Info) const override;
};

} // namespace llvm

#endif
