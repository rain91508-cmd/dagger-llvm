//===-- DAGGER.td - Describe the DAGGER Target Machine -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// DAGGER: DAG-Guided Execution without Renaming. MC layer (Phase 2) plus
// GlobalISel codegen skeleton (Phase 3): memory-home allocation on lane 0
// fiber 0, ABI v1 mailbox. Encoding spec: docs/design/isa-encoding.md in
// the dagger repo; codegen design: docs/design/llvm-backend.md there.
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

// Fiber budget (ruling D3): -mattr=+fibersN parameterises how many
// fiber registers per lane the allocator may colour onto; default 32
// (the encoding maximum). Sizing experiments are recompiles.
def FeatureFibers1 : SubtargetFeature<"fibers1", "FiberBudget", "1",
                                     "Assume 1 fiber registers per lane">;
def FeatureFibers2 : SubtargetFeature<"fibers2", "FiberBudget", "2",
                                     "Assume 2 fiber registers per lane">;
def FeatureFibers3 : SubtargetFeature<"fibers3", "FiberBudget", "3",
                                     "Assume 3 fiber registers per lane">;
def FeatureFibers4 : SubtargetFeature<"fibers4", "FiberBudget", "4",
                                     "Assume 4 fiber registers per lane">;
def FeatureFibers5 : SubtargetFeature<"fibers5", "FiberBudget", "5",
                                     "Assume 5 fiber registers per lane">;
def FeatureFibers6 : SubtargetFeature<"fibers6", "FiberBudget", "6",
                                     "Assume 6 fiber registers per lane">;
def FeatureFibers7 : SubtargetFeature<"fibers7", "FiberBudget", "7",
                                     "Assume 7 fiber registers per lane">;
def FeatureFibers8 : SubtargetFeature<"fibers8", "FiberBudget", "8",
                                     "Assume 8 fiber registers per lane">;
def FeatureFibers9 : SubtargetFeature<"fibers9", "FiberBudget", "9",
                                     "Assume 9 fiber registers per lane">;
def FeatureFibers10 : SubtargetFeature<"fibers10", "FiberBudget", "10",
                                     "Assume 10 fiber registers per lane">;
def FeatureFibers11 : SubtargetFeature<"fibers11", "FiberBudget", "11",
                                     "Assume 11 fiber registers per lane">;
def FeatureFibers12 : SubtargetFeature<"fibers12", "FiberBudget", "12",
                                     "Assume 12 fiber registers per lane">;
def FeatureFibers13 : SubtargetFeature<"fibers13", "FiberBudget", "13",
                                     "Assume 13 fiber registers per lane">;
def FeatureFibers14 : SubtargetFeature<"fibers14", "FiberBudget", "14",
                                     "Assume 14 fiber registers per lane">;
def FeatureFibers15 : SubtargetFeature<"fibers15", "FiberBudget", "15",
                                     "Assume 15 fiber registers per lane">;
def FeatureFibers16 : SubtargetFeature<"fibers16", "FiberBudget", "16",
                                     "Assume 16 fiber registers per lane">;
def FeatureFibers17 : SubtargetFeature<"fibers17", "FiberBudget", "17",
                                     "Assume 17 fiber registers per lane">;
def FeatureFibers18 : SubtargetFeature<"fibers18", "FiberBudget", "18",
                                     "Assume 18 fiber registers per lane">;
def FeatureFibers19 : SubtargetFeature<"fibers19", "FiberBudget", "19",
                                     "Assume 19 fiber registers per lane">;
def FeatureFibers20 : SubtargetFeature<"fibers20", "FiberBudget", "20",
                                     "Assume 20 fiber registers per lane">;
def FeatureFibers21 : SubtargetFeature<"fibers21", "FiberBudget", "21",
                                     "Assume 21 fiber registers per lane">;
def FeatureFibers22 : SubtargetFeature<"fibers22", "FiberBudget", "22",
                                     "Assume 22 fiber registers per lane">;
def FeatureFibers23 : SubtargetFeature<"fibers23", "FiberBudget", "23",
                                     "Assume 23 fiber registers per lane">;
def FeatureFibers24 : SubtargetFeature<"fibers24", "FiberBudget", "24",
                                     "Assume 24 fiber registers per lane">;
def FeatureFibers25 : SubtargetFeature<"fibers25", "FiberBudget", "25",
                                     "Assume 25 fiber registers per lane">;
def FeatureFibers26 : SubtargetFeature<"fibers26", "FiberBudget", "26",
                                     "Assume 26 fiber registers per lane">;
def FeatureFibers27 : SubtargetFeature<"fibers27", "FiberBudget", "27",
                                     "Assume 27 fiber registers per lane">;
def FeatureFibers28 : SubtargetFeature<"fibers28", "FiberBudget", "28",
                                     "Assume 28 fiber registers per lane">;
def FeatureFibers29 : SubtargetFeature<"fibers29", "FiberBudget", "29",
                                     "Assume 29 fiber registers per lane">;
def FeatureFibers30 : SubtargetFeature<"fibers30", "FiberBudget", "30",
                                     "Assume 30 fiber registers per lane">;
def FeatureFibers31 : SubtargetFeature<"fibers31", "FiberBudget", "31",
                                     "Assume 31 fiber registers per lane">;

class Proc<string Name, list<SubtargetFeature> Features>
 : Processor<Name, NoItineraries, Features>;

def : Proc<"generic", []>;

include "DAGGERInstrInfo.td"
include "DAGGERPseudos.td"
include "GISel/DAGGERRegisterBanks.td"

defm : RemapAllTargetPseudoPointerOperands<GPR64>;

def DAGGERInstrInfo : InstrInfo;

def DAGGER : Target {
  let InstructionSet = DAGGERInstrInfo;
}
