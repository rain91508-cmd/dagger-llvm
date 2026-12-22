//===-- DAGGERTargetMachine.h - DAGGER Target Machine -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERTARGETMACHINE_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERTARGETMACHINE_H

#include "DAGGERSubtarget.h"
#include "llvm/CodeGen/CodeGenTargetMachineImpl.h"
#include "llvm/Target/TargetMachine.h"

#include <optional>

namespace llvm {

class DAGGERTargetMachine : public CodeGenTargetMachineImpl {
  std::unique_ptr<TargetLoweringObjectFile> TLOF;
  DAGGERSubtarget Subtarget;
  mutable StringMap<std::unique_ptr<DAGGERSubtarget>> SubtargetMap;

public:
  DAGGERTargetMachine(const Target &T, const Triple &TT, StringRef CPU,
                      StringRef FS, const TargetOptions &Options,
                      std::optional<Reloc::Model> RM,
                      std::optional<CodeModel::Model> CM,
                      CodeGenOptLevel OL, bool JIT);
  ~DAGGERTargetMachine() override;

  const DAGGERSubtarget *getSubtargetImpl() const { return &Subtarget; }
  const DAGGERSubtarget *getSubtargetImpl(const Function &F) const override;

  MachineFunctionInfo *
  createMachineFunctionInfo(BumpPtrAllocator &Allocator, const Function &F,
                            const TargetSubtargetInfo *STI) const override;

  TargetPassConfig *createPassConfig(PassManagerBase &PM) override;

  // No physical registers carry values: hands/fibers are encoded fields
  // and every vreg lives in a frame slot (ruling 35). This also keeps PEI
  // out of callee-saved spill machinery.
  bool usesPhysRegsForValues() const override { return false; }

  TargetLoweringObjectFile *getObjFileLowering() const override {
    return TLOF.get();
  }
};

} // namespace llvm

#endif
