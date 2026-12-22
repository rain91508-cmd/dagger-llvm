add_llvm_component_group(DAGGER)

set(LLVM_TARGET_DEFINITIONS DAGGER.td)

tablegen(LLVM DAGGERGenInstrInfo.inc -gen-instr-info)
tablegen(LLVM DAGGERGenRegisterInfo.inc -gen-register-info)
tablegen(LLVM DAGGERGenRegisterBank.inc -gen-register-bank)
tablegen(LLVM DAGGERGenSubtargetInfo.inc -gen-subtarget)

add_public_tablegen_target(DAGGERCommonTableGen)

include_directories(${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

add_llvm_component_library(LLVMDAGGERCodeGen
  DAGGERAllocPass.cpp
  DAGGERAsmPrinter.cpp
  DAGGERFrameLowering.cpp
  DAGGERInstrInfo.cpp
  DAGGERISelLowering.cpp
  DAGGERMCInstLower.cpp
  DAGGERRegisterInfo.cpp
  DAGGERSubtarget.cpp
  DAGGERTargetMachine.cpp
  GISel/DAGGERCallLowering.cpp
  GISel/DAGGERInstructionSelector.cpp
  GISel/DAGGERLegalizerInfo.cpp
  GISel/DAGGERRegisterBankInfo.cpp

  LINK_COMPONENTS
  Analysis
  AsmPrinter
  CodeGen
  CodeGenTypes
  Core
  DAGGERDesc
  DAGGERInfo
  GlobalISel
  MC
  SelectionDAG
  Support
  Target
  TargetParser

  ADD_TO_COMPONENT
  DAGGER
  )

add_subdirectory(MCTargetDesc)
add_subdirectory(TargetInfo)
add_subdirectory(AsmParser)
add_subdirectory(Disassembler)
