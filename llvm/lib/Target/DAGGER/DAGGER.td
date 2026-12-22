//===-- DAGGER.td - Describe the DAGGER Target Machine -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// DAGGER: DAG-Guided Execution without Renaming. MC layer only for now
// (assembler/disassembler/object emission); codegen is a later phase.
// Encoding spec: docs/design/isa-encoding.md in the dagger repo.
//===----------------------------------------------------------------------===//

include "llvm/Target/Target.td"

// Implemented lane count assumed by MC validation (isa-encoding.md section 0:
// lane fields naming a lane >= implemented count trap). Default is the
// encoding maximum, 8; +lanesN narrows decoder/assembler validation.
def FeatureLanes1 : SubtargetFeature<"lanes1", "LaneLimit", "1",
                                     "Assume 1 implemented lane">;
def FeatureLanes2 : SubtargetFeature<"lanes2", "LaneLimit", "2",
                                     "Assume 2 implemented lanes">;
def FeatureLanes3 : SubtargetFeature<"lanes3", "LaneLimit", "3",
                                     "Assume 3 implemented lanes">;
def FeatureLanes4 : SubtargetFeature<"lanes4", "LaneLimit", "4",
                                     "Assume 4 implemented lanes">;
def FeatureLanes5 : SubtargetFeature<"lanes5", "LaneLimit", "5",
                                     "Assume 5 implemented lanes">;
def FeatureLanes6 : SubtargetFeature<"lanes6", "LaneLimit", "6",
                                     "Assume 6 implemented lanes">;
def FeatureLanes7 : SubtargetFeature<"lanes7", "LaneLimit", "7",
                                     "Assume 7 implemented lanes">;

class Proc<string Name, list<SubtargetFeature> Features>
 : Processor<Name, NoItineraries, Features>;

def : Proc<"generic", []>;

include "DAGGERInstrInfo.td"

defm : RemapAllTargetPseudoPointerOperands<DummyRegs>;

def DAGGERInstrInfo : InstrInfo;

def DAGGER : Target {
  let InstructionSet = DAGGERInstrInfo;
}
