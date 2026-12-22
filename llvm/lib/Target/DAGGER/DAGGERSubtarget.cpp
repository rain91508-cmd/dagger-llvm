//===-- DAGGERSubtarget.cpp - DAGGER Subtarget --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERSubtarget.h"
#include "DAGGERTargetMachine.h"
#include "GISel/DAGGERCallLowering.h"
#include "GISel/DAGGERInstructionSelector.h"
#include "GISel/DAGGERLegalizerInfo.h"
#include "GISel/DAGGERRegisterBankInfo.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/LibcallLoweringInfo.h"
#include "llvm/IR/RuntimeLibcalls.h"

#define DEBUG_TYPE "dagger-subtarget"

using namespace llvm;

#define GET_SUBTARGETINFO_TARGET_DESC
#define GET_SUBTARGETINFO_CTOR
#include "DAGGERGenSubtargetInfo.inc"

void DAGGERSubtarget::anchor() {}

DAGGERSubtarget::DAGGERSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                                 const DAGGERTargetMachine &TM)
    : DAGGERGenSubtargetInfo(TT, CPU, /*TuneCPU*/ CPU, FS), TM(TM),
      InstrInfo(*this), FrameLowering(*this), TLInfo(TM, *this), TargetTriple(TT) {
  ParseSubtargetFeatures(CPU, CPU, FS);
}

DAGGERSubtarget::~DAGGERSubtarget() = default;

const CallLowering *DAGGERSubtarget::getCallLowering() const {
  if (!CallLoweringInfo)
    const_cast<DAGGERSubtarget *>(this)->CallLoweringInfo =
        std::make_unique<DAGGERCallLowering>(TLInfo);
  return CallLoweringInfo.get();
}

InstructionSelector *DAGGERSubtarget::getInstructionSelector() const {
  if (!InstSelector)
    const_cast<DAGGERSubtarget *>(this)->InstSelector =
        std::make_unique<DAGGERInstructionSelector>(*this);
  return InstSelector.get();
}

const LegalizerInfo *DAGGERSubtarget::getLegalizerInfo() const {
  if (!Legalizer)
    const_cast<DAGGERSubtarget *>(this)->Legalizer =
        std::make_unique<DAGGERLegalizerInfo>(*this);
  return Legalizer.get();
}

const RegisterBankInfo *DAGGERSubtarget::getRegBankInfo() const {
  if (!RegBankInfo)
    const_cast<DAGGERSubtarget *>(this)->RegBankInfo =
        std::make_unique<DAGGERRegisterBankInfo>();
  return RegBankInfo.get();
}

// The dagger64-unknown-elf triple has no libc personality, so the
// default libcall availability predicates mark the standard names
// unavailable. The skeleton legalizes FP arithmetic, i128 div/rem,
// bit-count intrinsics, and the memory intrinsics to compiler-rt/libc
// names; register those implementations explicitly.
void DAGGERSubtarget::initLibcallLoweringInfo(
    LibcallLoweringInfo &Info) const {
  static const struct {
    RTLIB::Libcall Op;
    RTLIB::LibcallImpl Impl;
  } LibraryCalls[] = {
      {RTLIB::MEMCPY, RTLIB::impl_memcpy},
      {RTLIB::MEMMOVE, RTLIB::impl_memmove},
      {RTLIB::MEMSET, RTLIB::impl_memset},
      {RTLIB::BZERO, RTLIB::impl_bzero},
      {RTLIB::ADD_F32, RTLIB::impl___addsf3},
      {RTLIB::ADD_F64, RTLIB::impl___adddf3},
      {RTLIB::SUB_F32, RTLIB::impl___subsf3},
      {RTLIB::SUB_F64, RTLIB::impl___subdf3},
      {RTLIB::MUL_F32, RTLIB::impl___mulsf3},
      {RTLIB::MUL_F64, RTLIB::impl___muldf3},
      {RTLIB::DIV_F32, RTLIB::impl___divsf3},
      {RTLIB::DIV_F64, RTLIB::impl___divdf3},
      {RTLIB::REM_F32, RTLIB::impl_fmodf},
      {RTLIB::REM_F64, RTLIB::impl_fmod},
      {RTLIB::OEQ_F32, RTLIB::impl___eqsf2},
      {RTLIB::OEQ_F64, RTLIB::impl___eqdf2},
      {RTLIB::UNE_F32, RTLIB::impl___nesf2},
      {RTLIB::UNE_F64, RTLIB::impl___nedf2},
      {RTLIB::OLT_F32, RTLIB::impl___ltsf2},
      {RTLIB::OLT_F64, RTLIB::impl___ltdf2},
      {RTLIB::OLE_F32, RTLIB::impl___lesf2},
      {RTLIB::OLE_F64, RTLIB::impl___ledf2},
      {RTLIB::OGT_F32, RTLIB::impl___gtsf2},
      {RTLIB::OGT_F64, RTLIB::impl___gtdf2},
      {RTLIB::OGE_F32, RTLIB::impl___gesf2},
      {RTLIB::OGE_F64, RTLIB::impl___gedf2},
      {RTLIB::UO_F32, RTLIB::impl___unordsf2},
      {RTLIB::UO_F64, RTLIB::impl___unorddf2},
      {RTLIB::FPEXT_F32_F64, RTLIB::impl___extendsfdf2},
      {RTLIB::FPROUND_F64_F32, RTLIB::impl___truncdfsf2},
      {RTLIB::SINTTOFP_I32_F32, RTLIB::impl___floatsisf},
      {RTLIB::SINTTOFP_I32_F64, RTLIB::impl___floatsidf},
      {RTLIB::SINTTOFP_I64_F32, RTLIB::impl___floatdisf},
      {RTLIB::SINTTOFP_I64_F64, RTLIB::impl___floatdidf},
      {RTLIB::UINTTOFP_I32_F32, RTLIB::impl___floatunsisf},
      {RTLIB::UINTTOFP_I32_F64, RTLIB::impl___floatunsidf},
      {RTLIB::UINTTOFP_I64_F32, RTLIB::impl___floatundisf},
      {RTLIB::UINTTOFP_I64_F64, RTLIB::impl___floatundidf},
      {RTLIB::FPTOSINT_F32_I32, RTLIB::impl___fixsfsi},
      {RTLIB::FPTOSINT_F64_I32, RTLIB::impl___fixdfsi},
      {RTLIB::FPTOSINT_F32_I64, RTLIB::impl___fixsfdi},
      {RTLIB::FPTOSINT_F64_I64, RTLIB::impl___fixdfdi},
      {RTLIB::FPTOUINT_F32_I32, RTLIB::impl___fixunssfsi},
      {RTLIB::FPTOUINT_F64_I32, RTLIB::impl___fixunsdfsi},
      {RTLIB::FPTOUINT_F32_I64, RTLIB::impl___fixunssfdi},
      {RTLIB::FPTOUINT_F64_I64, RTLIB::impl___fixunsdfdi},
      {RTLIB::SDIV_I128, RTLIB::impl___divti3},
      {RTLIB::UDIV_I128, RTLIB::impl___udivti3},
      {RTLIB::SREM_I128, RTLIB::impl___modti3},
      {RTLIB::UREM_I128, RTLIB::impl___umodti3},
      {RTLIB::CTPOP_I32, RTLIB::impl___popcountsi2},
      {RTLIB::CTPOP_I64, RTLIB::impl___popcountdi2},
      {RTLIB::CTLZ_I32, RTLIB::impl___clzsi2},
      {RTLIB::CTLZ_I64, RTLIB::impl___clzdi2},
  };
  for (const auto &LC : LibraryCalls)
    Info.setLibcallImpl(LC.Op, LC.Impl);
}
