//===-- DAGGERMCTargetDesc.h - DAGGER Target Descriptions -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGERMCTARGETDESC_H
#define LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGERMCTARGETDESC_H

#include "llvm/Support/DataTypes.h"
#include <memory>

namespace llvm {
class Target;
class MCAsmBackend;
class MCCodeEmitter;
class MCInstrInfo;
class MCSubtargetInfo;
class MCRegisterInfo;
class MCContext;
class MCTargetOptions;
class MCObjectTargetWriter;

MCCodeEmitter *createDAGGERMCCodeEmitter(const MCInstrInfo &MCII,
                                         MCContext &Ctx);

MCAsmBackend *createDAGGERMCAsmBackend(const Target &T,
                                       const MCSubtargetInfo &STI,
                                       const MCRegisterInfo &MRI,
                                       const MCTargetOptions &Options);

std::unique_ptr<MCObjectTargetWriter>
createDAGGERELFObjectWriter(uint8_t OSABI);

// Implemented lane count assumed by MC validation: 8 (encoding maximum)
// unless a +lanesN feature narrows it.
int daggerLaneLimit(const MCSubtargetInfo &STI);

} // namespace llvm

#define GET_REGINFO_ENUM
#include "DAGGERGenRegisterInfo.inc"

#define GET_INSTRINFO_ENUM
#define GET_INSTRINFO_MC_HELPER_DECLS
#include "DAGGERGenInstrInfo.inc"

#define GET_SUBTARGETINFO_ENUM
#include "DAGGERGenSubtargetInfo.inc"

#endif
